#!/usr/bin/env python3
"""Live CPG (capacitive plethysmography) demo on the OnePlus Pad touchscreen.

Put a finger on the screen and hold still. At ``DETECT_DELAY_S`` (10 s) the finger
region is auto-detected from the capacitance delta map, and the live views start:

  A. Full-frame delta heatmap with the detected finger region boxed (the DC press).
  B. (optional, ``--ac-heatmap``) A focused finger-region *AC* heatmap: each pixel's
     band-passed pulsatile component drives its brightness so the region visibly
     BREATHES with the heartbeat instead of showing the flat DC contact.
  C. The CPG waveform: band-passed mean of each detected finger, plotted from
     detection to now (the whole history), with a live HR. An optional reference
     PPG (MAX30101 green over serial, same 0xAA protocol as oneplus_ppg_monitor.py)
     is overlaid on a twin y-axis.
  D. A live FFT / PSD overlay of the CPG waveform(s) and the PPG — their spectral
     peaks should line up at the true heart rate.

By default panels A, C and D are shown; pass ``--ac-heatmap`` to enable panel B,
and ``--no-ppg`` to drop the reference PPG overlay.

This is the capacitive analogue of oneplus_ppg_monitor.py, but with no PPG: the
"plethysmogram" is recovered purely from the screen's mutual-capacitance pixels.

Root adb is required (delta source is ~8 Hz stream). Nothing is logged; this is a
pure live demo. Close the window (or Ctrl+C) to stop.

Run:
    python3 oneplus_cpg_demo.py
    python3 oneplus_cpg_demo.py --ac-heatmap
    python3 oneplus_cpg_demo.py --detect-delay 6 --patch-size 6
"""

from __future__ import annotations

import argparse
import glob
import os
import select
import struct
import subprocess
import sys
import termios
import threading
import time
from collections import deque

import numpy as np

from oneplus_capacitance import (
    COLS,
    DEFAULT_MATRIX_SOURCE,
    ROWS,
    Adb,
    find_adb,
)
from oneplus_monitor import (
    MatrixStream,
    adb_device_ready,
    build_rwgb_colormap,
    symmetric_limits,
)
from finger_live_view import FingerPatch, detect_finger_patches
from scipy import interpolate, signal

from maxtouch_caplog_strategies import (
    HR_HIGH,
    HR_LOW,
    RESAMPLE_HZ,
    butter_bandpass,
    estimate_hr,
)

# ---- Edit these defaults before running. ------------------------------------
SOURCE = DEFAULT_MATRIX_SOURCE  # "delta" (~8 Hz), "raw", or "baseline"
INVERT_DELTA = True             # show a finger press as positive (red)
BASELINE_FRAMES = 1             # no-touch frames averaged for the baseline (like
                                # oneplus_ppg_monitor): capture at startup, before
                                # the finger lands, then hold it fixed
DETECT_DELAY_S = 10.0           # auto-detect the finger region at this elapsed time
PATCH_SIZE = 6                  # focused crop is PATCH_SIZE × PATCH_SIZE pixels
AC_WINDOW_S = 12.0              # trailing window for CPG y-axis scaling
AC_HEATMAP_WINDOW_S = 6.0       # shorter window → lower display lag for panel B
MIN_SPAN_S = 3.0                # need at least this much data before AC is shown
AC_HEATMAP_MIN_SPAN_S = 2.0     # panel B can appear slightly sooner than the trace
AC_BAND = (0.7, 2.5)            # band-pass band for the pulsatile AC (tighter than
                                # 0.5–3 Hz → less noise in the flashing heatmap)
HR_SEARCH_BAND = (0.5, 2.5)    # HR search range in Hz → 30, 150 bpm (resting range)
AC_SCALE_EMA = 0.65             # heatmap brightness scale smoothing (lower = snappier)
REFRESH_MS = 50                 # viewer redraw period (20 fps UI; stream is ~8 Hz)
BUFFER_SECONDS = 40.0           # rolling per-frame history kept for the AC heatmap
PPG_BAUD = 115_200              # MAX30101 reference PPG over serial (0xAA sync)
PPG_SYNC = 0xAA
PPG_AUTO_KILL_PORT_OWNER = True  # kill a stale port owner (e.g. Serial Monitor)
FFT_DISPLAY_BAND_BPM = (0.0, 200.0)  # x-range of the live FFT / PSD panel
FFT_WINDOW_S = 40.0             # trailing PSD window (like oneplus_view --psd-window-s)
FFT_UPDATE_S = 0.5              # throttle PSD recompute/redraw (welch is heavier)
HR_LO_BPM = 30.0                # dominant-peak search band (oneplus_view.py)
HR_HI_BPM = 180.0

# Live trace panel (shared with oneplus_ppg_monitor.py, which imports these):
# CPG waveforms and the reference PPG are drawn in vertically stacked "lanes" so
# they never overlap. Each lane is a band of half-height ``TRACE_LANE_HALF_H``
# around its centre, with ``TRACE_LANE_GAP`` blank space between neighbouring
# lanes. ``trace_lane_step`` is the centre-to-centre spacing.
SIGNAL_WINDOW_S = 30.0          # trailing history shown in the trace panel
TRACE_SCALE_WINDOW_S = 10.0     # recent history used for live amplitude scaling
PPG_HP_CUTOFF_HZ = 0.5          # high-pass cutoff for the reference PPG (drops DC/drift)
PPG_COLOR = "black"             # reference PPG line/overlay colour
TRACE_LANE_HALF_H = 1.0         # half-height of one stacked lane (axis units)
TRACE_LANE_GAP = 0.5            # blank space between adjacent lanes (axis units)

_AC_SOS_CACHE: dict[tuple[tuple[float, float], float], np.ndarray] = {}


def _ac_bandpass_sos(band: tuple[float, float] = AC_BAND, fs: float = RESAMPLE_HZ) -> np.ndarray:
    key = (band, fs)
    cached = _AC_SOS_CACHE.get(key)
    if cached is not None:
        return cached
    hi = min(band[1], fs * 0.45)
    lo = band[0]
    if hi <= lo:
        hi = lo + 0.1
    sos = signal.butter(2, [lo, hi], btype="band", fs=fs, output="sos")
    _AC_SOS_CACHE[key] = sos
    return sos


def compute_psd(sig: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD in bpm, max-normalised — same recipe as oneplus_view.py."""
    nperseg = min(1024, len(sig) // 2)
    if nperseg < 16:
        return np.array([]), np.array([])
    f, pxx = signal.welch(sig, fs=fs, nperseg=nperseg)
    return f * 60.0, pxx / (pxx.max() + 1e-30)


def dominant_hr(bpm: np.ndarray, norm: np.ndarray) -> float:
    """Dominant spectral peak in the HR band — same recipe as oneplus_view.py."""
    mask = (bpm >= HR_LO_BPM) & (bpm <= HR_HI_BPM)
    if mask.sum() == 0:
        return float("nan")
    return float(bpm[mask][np.argmax(norm[mask])])


def trailing_fft_segment(
    t: np.ndarray,
    ac: np.ndarray,
    *,
    window_s: float = FFT_WINDOW_S,
) -> np.ndarray:
    """Band-passed samples from the trailing ``window_s`` seconds (for live PSD)."""
    if ac.size < 16:
        return ac
    t_end = float(t[-1])
    t_start = max(float(t[0]), t_end - window_s)
    mask = (t >= t_start) & (t <= t_end)
    seg = ac[mask]
    return seg if seg.size >= 16 else ac


class MatrixReader:
    """Background thread: stream capacitance frames into a rolling buffer.

    Stores ``(elapsed_s, display_grid)`` tuples where ``display_grid`` is the
    (optionally inverted) delta versus the captured baseline. Each grid is a fresh
    array, so the viewer can share references without locking per-pixel access.
    """

    def __init__(
        self,
        adb: Adb,
        source: str,
        *,
        invert: bool,
        baseline_frames: int,
        session_t0: float | None = None,
    ) -> None:
        self.adb = adb
        self.source = source
        self.invert = invert
        self.baseline_frames = max(1, baseline_frames)
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        maxlen = int(BUFFER_SECONDS * 12) + 32
        self._buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=maxlen)
        self._t0 = session_t0 if session_t0 is not None else time.monotonic()
        self.baseline_ready = False
        self.stream_hz = 0.0
        self.error = ""
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def snapshot(self) -> tuple[np.ndarray, list[np.ndarray]]:
        with self._lock:
            if not self._buffer:
                return np.empty(0), []
            times = np.fromiter((t for t, _ in self._buffer), dtype=np.float64)
            grids = [grid for _, grid in self._buffer]
        return times, grids

    def _open_stream(self) -> MatrixStream:
        return MatrixStream(self.adb, self.source)

    def _run(self) -> None:
        baseline_buf: list[np.ndarray] = []
        baseline: np.ndarray | None = None
        recent: deque[float] = deque(maxlen=40)
        try:
            stream = self._open_stream()
        except RuntimeError as exc:
            self.error = str(exc)
            return
        try:
            while not self.stop_event.is_set():
                try:
                    matrix = stream.read(timeout=8.0)
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    self.error = str(exc)
                    if adb_device_ready(self.adb):
                        time.sleep(0.5)
                        try:
                            stream.close()
                            stream = self._open_stream()
                            continue
                        except RuntimeError:
                            pass
                    break
                if matrix.shape != (ROWS, COLS):
                    continue

                if baseline is None:
                    baseline_buf.append(matrix.copy())
                    if len(baseline_buf) < self.baseline_frames:
                        continue
                    baseline = np.mean(np.stack(baseline_buf, axis=0), axis=0)
                    self.baseline_ready = True
                    continue

                # Fixed baseline captured once at startup, exactly like
                # oneplus_ppg_monitor.record_capacitance — no per-frame adaptation.
                delta = matrix - baseline
                display = -delta if self.invert else delta
                now = time.monotonic()
                elapsed = now - self._t0
                recent.append(now)
                if len(recent) >= 2 and recent[-1] > recent[0]:
                    self.stream_hz = (len(recent) - 1) / (recent[-1] - recent[0])
                with self._lock:
                    self._buffer.append((elapsed, display.astype(np.float32)))
        finally:
            stream.close()


def find_ppg_port(requested: str = "") -> str:
    if requested:
        return requested
    for pattern in ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.SLAB_USBtoUART*"):
        for port in sorted(glob.glob(pattern)):
            if port:
                return port
    raise FileNotFoundError("No PPG serial port found")


def _configure_serial(fd: int, baud: int) -> None:
    baud_attr = getattr(termios, f"B{baud}", None)
    if baud_attr is None:
        raise ValueError(f"Unsupported baud rate for termios: {baud}")
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = baud_attr | termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = baud_attr
    attrs[5] = baud_attr
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 1
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)


def _kill_port_owners(port: str) -> None:
    result = subprocess.run(
        ["lsof", "-t", port], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, check=False,
    )
    for line in result.stdout.splitlines():
        try:
            pid = int(line.strip())
        except ValueError:
            continue
        if pid != os.getpid():
            try:
                os.kill(pid, 15)
            except OSError:
                pass


def _open_serial_port(port: str, *, auto_kill: bool) -> int:
    try:
        return os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == 16 and auto_kill:  # EBUSY → stale owner (e.g. Serial Monitor)
            _kill_port_owners(port)
            time.sleep(0.3)
            return os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        raise


class PpgReader:
    """Background thread reading MAX30101 green samples over serial.

    Same binary protocol as oneplus_ppg_monitor.record_ppg_green: 0xAA sync byte
    followed by red/ir/green uint32 (little-endian); only green is kept. Samples are
    timestamped against the shared ``session_t0`` so PPG time aligns with the CPG.
    """

    def __init__(
        self,
        *,
        port: str,
        baud: int,
        sync: int,
        auto_kill: bool,
        session_t0: float,
    ) -> None:
        self.port = port
        self.baud = baud
        self.sync = sync
        self.auto_kill = auto_kill
        self._t0 = session_t0
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._times: list[float] = []
        self._values: list[float] = []
        self.error = ""
        self.sample_hz = 0.0
        self.resolved_port = ""
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def snapshot(self) -> tuple[list[float], list[float]]:
        with self._lock:
            return list(self._times), list(self._values)

    def _run(self) -> None:
        recent: deque[float] = deque(maxlen=200)
        try:
            port = find_ppg_port(self.port)
            self.resolved_port = port
            fd = _open_serial_port(port, auto_kill=self.auto_kill)
            _configure_serial(fd, self.baud)
            termios.tcflush(fd, termios.TCIFLUSH)
        except (OSError, ValueError, FileNotFoundError) as exc:
            self.error = str(exc)
            return
        try:
            with os.fdopen(fd, "rb", buffering=0) as serial_handle:
                buffer = bytearray()
                while not self.stop_event.is_set():
                    readable, _, _ = select.select([serial_handle], [], [], 0.05)
                    if not readable:
                        continue
                    chunk = os.read(serial_handle.fileno(), 4096)
                    if not chunk:
                        continue
                    buffer.extend(chunk)
                    while buffer:
                        sync_idx = buffer.find(bytes([self.sync]))
                        if sync_idx < 0:
                            buffer.clear()
                            break
                        if sync_idx > 0:
                            del buffer[:sync_idx]
                        if len(buffer) < 13:
                            break
                        packet = bytes(buffer[1:13])
                        del buffer[:13]
                        _, _, green = struct.unpack("<III", packet)
                        now = time.monotonic()
                        recent.append(now)
                        if len(recent) >= 2 and recent[-1] > recent[0]:
                            self.sample_hz = (len(recent) - 1) / (recent[-1] - recent[0])
                        with self._lock:
                            self._times.append(now - self._t0)
                            self._values.append(float(green))
        except OSError as exc:
            self.error = str(exc)


def _bandpass_1d(series: np.ndarray, lo: float, hi: float, fs: float) -> np.ndarray:
    """Band-pass a 1-D signal; fall back to mean-removal if it is too short."""
    try:
        return butter_bandpass(series, lo, hi, fs)
    except ValueError:
        return series - series.mean()


def _highpass_1d(series: np.ndarray, cutoff_hz: float, fs: float) -> np.ndarray:
    """High-pass a 1-D signal (drops DC/drift); mean-remove if it is too short."""
    try:
        nyquist = 0.5 * fs
        wn = min(max(cutoff_hz / nyquist, 1e-4), 0.99)
        b, a = signal.butter(2, wn, btype="highpass")
        return signal.filtfilt(b, a, series)
    except ValueError:
        return series - series.mean()


def trace_lane_step() -> float:
    """Centre-to-centre vertical spacing of stacked trace lanes (axis units)."""
    return 2.0 * TRACE_LANE_HALF_H + TRACE_LANE_GAP


def stacked_lane_y(
    ac: np.ndarray,
    half_h: float,
    lane_center: float | None = None,
) -> np.ndarray:
    """Map an AC waveform into a lane band, self-normalised to ±``half_h``.

    The waveform is scaled by its own peak magnitude so it fills the lane, then
    offset to ``lane_center`` (defaults to ``half_h``, i.e. the bottom lane).
    """
    ac = np.asarray(ac, dtype=float)
    if lane_center is None:
        lane_center = half_h
    finite = ac[np.isfinite(ac)]
    scale = max(float(np.max(np.abs(finite))), 1e-9) if finite.size else 1e-9
    return lane_center + (ac / scale) * half_h


def ac_heatmap_crop(
    patch: FingerPatch,
    times: np.ndarray,
    grids: list[np.ndarray],
    *,
    window_s: float = AC_HEATMAP_WINDOW_S,
    band: tuple[float, float] = AC_BAND,
    min_span_s: float = AC_HEATMAP_MIN_SPAN_S,
) -> np.ndarray | None:
    """Latest per-pixel band-passed AC over the trailing window → (h, w).

    Vectorized across all patch pixels; uses a causal IIR filter so the latest
    sample responds immediately when a new capacitance frame arrives.
    """
    if times.size < 4:
        return None
    t_end = float(times[-1])
    start_idx = int(np.searchsorted(times, t_end - window_s))
    t_use = times[start_idx:]
    if t_use.size < 4 or (t_use[-1] - t_use[0]) < min_span_s:
        return None

    crops = np.stack([patch.crop(grids[i]) for i in range(start_idx, len(grids))], axis=0)
    patch_h, patch_w = crops.shape[1], crops.shape[2]
    flat = crops.reshape(crops.shape[0], patch_h * patch_w).astype(np.float64)

    t_uniform = np.arange(t_use[0], t_use[-1], 1.0 / RESAMPLE_HZ)
    if t_uniform.size < max(8, int(min_span_s * RESAMPLE_HZ * 0.5)):
        return None

    fn = interpolate.interp1d(
        t_use,
        flat,
        kind="linear",
        axis=0,
        bounds_error=False,
        fill_value=(flat[0], flat[-1]),
    )
    uniform = fn(t_uniform)
    sos = _ac_bandpass_sos(band, RESAMPLE_HZ)
    # Zero-phase band-pass (forward-backward): removes DC + high-freq noise and
    # keeps the pulse aligned, so the map breathes smoothly instead of speckling.
    if uniform.shape[0] > 18:
        ac = signal.sosfiltfilt(sos, uniform, axis=0)
    else:
        ac = signal.sosfilt(sos, uniform, axis=0)
    return ac[-1].reshape(patch_h, patch_w)


def process_cpg_history(
    cpg_times: list[float],
    cpg_raw: list[float],
    *,
    band: tuple[float, float] | None = AC_BAND,
    hp_cutoff_hz: float | None = None,
    window_s: float | None = None,
    end_t: float | None = None,
    t_min: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Resample a mean-signal history, filter it, and estimate HR.

    By default the whole history is band-passed with ``band`` (the demo's own
    use). ``oneplus_ppg_monitor`` also passes a trailing window and uses
    ``band=None`` with ``hp_cutoff_hz`` for its live CPG and reference PPG:

      * ``window_s`` / ``end_t`` / ``t_min`` restrict to the trailing window
        ``[max(end_t - window_s, t_min), end_t]`` before resampling.
      * ``band`` is a band-pass tuple, or ``None`` to fall back to a high-pass at
        ``hp_cutoff_hz`` (or plain mean-removal if that is also ``None``).
    """
    if len(cpg_times) < 8 or len(cpg_raw) != len(cpg_times):
        return None
    t = np.asarray(cpg_times, dtype=np.float64)
    x = np.asarray(cpg_raw, dtype=np.float64)

    hi_t = float(end_t) if end_t is not None else float(t[-1])
    lo_t = -np.inf
    if window_s is not None:
        lo_t = hi_t - float(window_s)
    if t_min is not None:
        lo_t = max(lo_t, float(t_min))
    if np.isfinite(lo_t) or end_t is not None:
        sel = (t >= lo_t) & (t <= hi_t)
        t = t[sel]
        x = x[sel]

    if t.size < 8 or (t[-1] - t[0]) < MIN_SPAN_S:
        return None
    t_uniform = np.arange(t[0], t[-1], 1.0 / RESAMPLE_HZ)
    if t_uniform.size < 8:
        return None
    x_uniform = np.interp(t_uniform, t, x)

    if band is not None:
        ac = _bandpass_1d(x_uniform, band[0], band[1], RESAMPLE_HZ)
    elif hp_cutoff_hz is not None:
        ac = _highpass_1d(x_uniform, hp_cutoff_hz, RESAMPLE_HZ)
    else:
        ac = x_uniform - x_uniform.mean()

    try:
        hr_bpm = estimate_hr(ac, RESAMPLE_HZ, HR_SEARCH_BAND[0], HR_SEARCH_BAND[1])
    except (ValueError, IndexError):
        hr_bpm = float("nan")
    return t_uniform, ac, hr_bpm


class CpgDemoViewer:
    def __init__(
        self,
        reader: MatrixReader,
        *,
        detect_delay_s: float,
        patch_size: int,
        show_ac_heatmap: bool = False,
        ppg_reader: "PpgReader | None" = None,
    ) -> None:
        self.reader = reader
        self.ppg_reader = ppg_reader
        self.detect_delay_s = detect_delay_s
        self.patch_size = patch_size
        self.show_ac_heatmap = show_ac_heatmap
        self.patches: list[FingerPatch] = []
        self.focus: FingerPatch | None = None
        self.detect_attempted = False
        # Full mean-signal history per finger for the CPG waveforms (detection → now).
        # Times are shared (all fingers sampled on the same frames); values are keyed
        # by finger name.
        self.cpg_times: list[float] = []
        self.cpg_raw: dict[str, list[float]] = {}
        self.patch_colors: dict[str, str] = {}
        self._last_consumed_t = -1.0
        self._ac_scale = 0.0
        self._cached_ac_last: np.ndarray | None = None
        self._last_ac_t = -1.0
        self._last_fft_mono = -1e9

    def _choose_focus(self, patches: list[FingerPatch], grid: np.ndarray) -> FingerPatch:
        return max(patches, key=lambda p: float(np.mean(np.abs(p.crop(grid)))))

    def show(self) -> None:
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.gridspec import GridSpec
        from matplotlib.patches import Rectangle

        full_cmap = build_rwgb_colormap()

        if self.show_ac_heatmap:
            # Diverging blue → green → yellow. Resting pixels (AC ≈ 0) sit at green;
            # a pulsing pixel swings toward blue (trough) and yellow (peak).
            ac_cmap = LinearSegmentedColormap.from_list(
                "ac_bgy",
                [(0.10, 0.25, 0.95), (0.00, 0.65, 0.25), (1.00, 0.92, 0.10)],
            )
            fig = plt.figure(figsize=(13, 10.5))
            spec = GridSpec(
                3,
                2,
                height_ratios=[3.0, 1.7, 1.5],
                width_ratios=[1.35, 1.0],
                hspace=0.34,
                wspace=0.22,
                left=0.07,
                right=0.95,
                top=0.93,
                bottom=0.08,
            )
            ax_full = fig.add_subplot(spec[0, 0])
            ax_focus = fig.add_subplot(spec[0, 1])
            ax_trace = fig.add_subplot(spec[1, :])
            ax_fft = fig.add_subplot(spec[2, :])
            full_cax = None
            full_aspect = "equal"
        else:
            ac_cmap = None
            fig = plt.figure(figsize=(12, 10.5))
            # Shared main column so the DC map and time series have identical width;
            # colorbar sits in a thin side column on the top row only.
            spec = GridSpec(
                3,
                2,
                height_ratios=[3.0, 1.7, 1.5],
                width_ratios=[1.0, 0.035],
                hspace=0.34,
                wspace=0.05,
                left=0.08,
                right=0.95,
                top=0.93,
                bottom=0.08,
            )
            ax_full = fig.add_subplot(spec[0, 0])
            full_cax = fig.add_subplot(spec[0, 1])
            ax_focus = None
            ax_trace = fig.add_subplot(spec[1, 0])
            ax_fft = fig.add_subplot(spec[2, 0])
            full_aspect = "equal"

        # --- Panel A: full-frame delta (the DC contact map) -----------------
        full_grid = np.zeros((ROWS, COLS), dtype=np.float32)
        vmin, vmax = symmetric_limits(full_grid, None)
        full_im = ax_full.imshow(
            full_grid,
            norm=mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax),
            cmap=full_cmap,
            aspect=full_aspect,
            origin="upper",
            interpolation="nearest",
        )
        ax_full.set_title("A · Full-frame Δ (DC contact) — waiting for baseline…")
        ax_full.set_xlabel(f"X channel ({COLS})")
        ax_full.set_ylabel(f"Y channel ({ROWS})")
        if full_cax is not None:
            fig.colorbar(full_im, cax=full_cax, label="Δ")
        else:
            fig.colorbar(full_im, ax=ax_full, fraction=0.046, pad=0.04, label="Δ")
        patch_overlay: list[object] = []

        # --- Panel B: focused AC heatmap (optional; breathes with the pulse) -
        focus_im = None
        if self.show_ac_heatmap and ax_focus is not None and ac_cmap is not None:
            blank = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
            focus_im = ax_focus.imshow(
                blank,
                norm=mcolors.Normalize(vmin=-1, vmax=1),
                cmap=ac_cmap,
                aspect="equal",
                origin="upper",
                interpolation="nearest",
            )
            ax_focus.set_title("B · Finger-region AC (breathes at HR)")
            ax_focus.set_xlabel("patch x")
            ax_focus.set_ylabel("patch y")
            fig.colorbar(focus_im, ax=ax_focus, fraction=0.046, pad=0.04, label="AC Δ")

        # --- Panel C: CPG waveform (band-passed mean, full history) ----------
        trace_label = "C" if self.show_ac_heatmap else "B"
        ax_trace.set_title(
            f"{trace_label} · CPG waveform — band-passed mean of the finger region"
        )
        ax_trace.set_xlabel("Elapsed time (s)")
        ax_trace.set_ylabel("AC (band-passed)")
        ax_trace.grid(True, alpha=0.3)
        ax_trace.set_xlim(self.detect_delay_s, self.detect_delay_s + 10.0)
        ax_trace.set_ylim(-1.0, 1.0)
        cpg_lines: dict[str, object] = {}  # one waveform line per detected finger

        # Optional reference PPG on a twin y-axis, overlaying the CPG waveforms.
        ax_ppg = None
        ppg_line = None
        if self.ppg_reader is not None:
            ax_ppg = ax_trace.twinx()
            ax_ppg.set_ylabel("PPG green (band-passed)", fontsize=9, color="#222222")
            ax_ppg.tick_params(axis="y", labelsize=8)
            (ppg_line,) = ax_ppg.plot(
                [], [], lw=1.3, color="black", alpha=0.7, label="PPG (green)"
            )

        # --- Panel D: live FFT / PSD — CPG vs PPG (peaks should align at HR) --
        fft_label = "D" if self.show_ac_heatmap else "C"
        ax_fft.set_xlabel("Frequency (bpm)")
        ax_fft.set_ylabel("Normalised PSD")
        ax_fft.set_xlim(*FFT_DISPLAY_BAND_BPM)
        ax_fft.set_ylim(0.0, 1.08)
        ax_fft.grid(True, alpha=0.3)
        ax_fft.set_title(
            f"{fft_label} · Live FFT — CPG vs PPG (peaks align at the true HR)",
            fontsize=10,
        )
        # Trailing band-passed segments for the FFT panel (recomputed each trace update).
        last_cpg_fft: dict[str, np.ndarray] = {}
        last_ppg_fft: list[np.ndarray | None] = [None]

        status = fig.text(
            0.07,
            0.015,
            "Place a finger on the screen and hold still…",
            ha="left",
            va="bottom",
            fontsize=10,
            color="#444444",
        )

        def redraw_patch_overlay() -> None:
            for artist in patch_overlay:
                try:
                    artist.remove()
                except ValueError:
                    pass
            patch_overlay.clear()
            for patch in self.patches:
                color = self.patch_colors.get(patch.name, "yellow")
                rect = Rectangle(
                    (patch.x_min - 0.5, patch.y_min - 0.5),
                    patch.x_max - patch.x_min,
                    patch.y_max - patch.y_min,
                    linewidth=1.8,
                    edgecolor=color,
                    facecolor="none",
                    linestyle="-",
                    zorder=11,
                )
                ax_full.add_patch(rect)
                patch_overlay.append(rect)
                label = ax_full.text(
                    (patch.x_min + patch.x_max) / 2,
                    patch.y_min - 0.8,
                    patch.name,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=color,
                    fontweight="bold",
                    zorder=12,
                )
                patch_overlay.append(label)

        def maybe_detect(times: np.ndarray, grids: list[np.ndarray]) -> None:
            if self.detect_attempted or times.size == 0:
                return
            if float(times[-1]) < self.detect_delay_s:
                return
            self.detect_attempted = True
            # Detect on the averaged hand footprint over the buffered frames
            # (the full, stable picture of the hand) rather than one noisy frame.
            grid = np.abs(np.stack(list(grids))).mean(axis=0) if len(grids) > 1 else grids[-1]
            # detect_finger_patches names fingers anatomically (thumb→little
            # along the finger axis, thumb at the widest-web end) and palms as
            # palms, so the detected names are used as-is.
            self.patches = detect_finger_patches(grid, self.patch_size)
            if not self.patches:
                status.set_text(
                    f"t={times[-1]:.1f}s · no touch region detected — "
                    "press harder / hold still, then restart"
                )
                print(f"t={times[-1]:.1f}s: no touch region detected")
                return
            self.focus = self._choose_focus(self.patches, grid)
            for index, patch in enumerate(self.patches):
                self.patch_colors[patch.name] = f"C{index % 10}"
                self.cpg_raw.setdefault(patch.name, [])
                (line,) = ax_trace.plot(
                    [],
                    [],
                    lw=1.4,
                    color=self.patch_colors[patch.name],
                    label=patch.name,
                )
                cpg_lines[patch.name] = line
            handles = [cpg_lines[p.name] for p in self.patches]
            labels = [p.name for p in self.patches]
            if ppg_line is not None:
                handles.append(ppg_line)
                labels.append("PPG (green)")
            ax_trace.legend(handles, labels, loc="upper right", fontsize="small", ncol=2)
            redraw_patch_overlay()
            names = ", ".join(p.name for p in self.patches)
            print(
                f"t={times[-1]:.1f}s: detected {len(self.patches)} region(s) "
                f"({names}); focus = {self.focus.name}"
            )
            if focus_im is not None and ax_focus is not None:
                fh = self.focus.y_max - self.focus.y_min
                fw = self.focus.x_max - self.focus.x_min
                focus_im.set_data(np.zeros((fh, fw), dtype=np.float32))
                ax_focus.set_xticks(np.arange(fw))
                ax_focus.set_yticks(np.arange(fh))
                ax_focus.set_xticklabels(
                    [str(self.focus.x_min + c) for c in range(fw)], fontsize=7
                )
                ax_focus.set_yticklabels(
                    [str(self.focus.y_min + r) for r in range(fh)], fontsize=7
                )

        def accumulate_cpg(times: np.ndarray, grids: list[np.ndarray]) -> None:
            """Append each finger's whole-region mean for every new frame (grows forever)."""
            if not self.patches:
                return
            for idx in range(times.size):
                t = float(times[idx])
                if t <= self._last_consumed_t:
                    continue
                self._last_consumed_t = t
                self.cpg_times.append(t)
                for patch in self.patches:
                    # patch.mean is mask-aware: palms average only their contact
                    # pixels, fingers the full square crop.
                    self.cpg_raw[patch.name].append(float(patch.mean(grids[idx])))

        def update_focus_heatmap(times: np.ndarray, grids: list[np.ndarray]) -> str:
            if not self.show_ac_heatmap or focus_im is None or self.focus is None:
                return ""
            last_t = float(times[-1])
            if last_t != self._last_ac_t:
                self._last_ac_t = last_t
                self._cached_ac_last = ac_heatmap_crop(self.focus, times, grids)
            ac_last = self._cached_ac_last
            if ac_last is None:
                return "collecting pulse data…"
            # Smooth the brightness scale so the pulse reads as breathing, not flicker.
            _, bound = symmetric_limits(ac_last, None)
            if self._ac_scale <= 0.0:
                self._ac_scale = bound
            else:
                self._ac_scale = AC_SCALE_EMA * self._ac_scale + (1 - AC_SCALE_EMA) * bound
            scale = max(self._ac_scale, 1e-6)
            focus_im.set_data(ac_last)
            focus_im.set_norm(mcolors.Normalize(vmin=-scale, vmax=scale))
            return f"AC ±{scale:.1f}"

        def autoscale_cpg_y(
            t: np.ndarray,
            y: np.ndarray,
            *,
            x_lo: float,
            x_hi: float,
        ) -> None:
            """Symmetric y limits from the trailing visible window (reliable live scaling)."""
            if y.size == 0:
                return
            y_start = max(x_lo, x_hi - AC_WINDOW_S)
            mask = (t >= y_start) & (t <= x_hi)
            vis = y[mask] if np.any(mask) else y
            finite = vis[np.isfinite(vis)]
            if finite.size == 0:
                return
            bound = max(
                float(np.max(np.abs(finite))),
                float(np.std(finite)) * 2.0,
                1e-9,
            )
            pad = bound * 0.12
            ax_trace.set_ylim(-bound - pad, bound + pad)

        def update_cpg_trace() -> dict[str, float]:
            """Update every finger's waveform line; return {finger: HR bpm}."""
            hrs: dict[str, float] = {}
            if not self.patches:
                ax_trace.set_xlim(self.detect_delay_s, self.detect_delay_s + 1.0)
                return hrs
            x_lo = self.detect_delay_s
            x_hi = x_lo + 1.0
            vis_t: list[np.ndarray] = []
            vis_y: list[np.ndarray] = []
            for patch in self.patches:
                result = process_cpg_history(self.cpg_times, self.cpg_raw.get(patch.name, []))
                if result is None:
                    continue
                t_uniform, ac, hr_bpm = result
                line = cpg_lines.get(patch.name)
                if line is not None:
                    line.set_data(t_uniform, ac)
                last_cpg_fft[patch.name] = trailing_fft_segment(t_uniform, ac)
                hrs[patch.name] = hr_bpm
                x_hi = max(x_hi, float(t_uniform[-1]))
                vis_t.append(t_uniform)
                vis_y.append(ac)
            ax_trace.set_xlim(x_lo, x_hi)
            if vis_y:
                autoscale_cpg_y(
                    np.concatenate(vis_t), np.concatenate(vis_y), x_lo=x_lo, x_hi=x_hi
                )
            return hrs

        def update_ppg_trace() -> float:
            """Overlay the band-passed reference PPG on the twin axis; return HR bpm."""
            if self.ppg_reader is None or ppg_line is None or ax_ppg is None:
                return float("nan")
            ppg_t, ppg_v = self.ppg_reader.snapshot()
            result = process_cpg_history(ppg_t, ppg_v)
            if result is None:
                return float("nan")
            t_uniform, ac, hr_bpm = result
            ppg_line.set_data(t_uniform, ac)
            last_ppg_fft[0] = trailing_fft_segment(t_uniform, ac)
            x_hi = max(float(t_uniform[-1]), self.detect_delay_s + 1.0)
            y_start = max(self.detect_delay_s, x_hi - AC_WINDOW_S)
            vis = ac[(t_uniform >= y_start) & (t_uniform <= x_hi)]
            finite = vis[np.isfinite(vis)] if vis.size else ac[np.isfinite(ac)]
            if finite.size:
                bound = max(float(np.max(np.abs(finite))), 1e-9)
                ax_ppg.set_ylim(-bound * 1.15, bound * 1.15)
            return hr_bpm

        def update_fft() -> None:
            if not self.patches and last_ppg_fft[0] is None:
                return
            now = time.monotonic()
            if now - self._last_fft_mono < FFT_UPDATE_S:
                return
            self._last_fft_mono = now

            ax_fft.cla()
            ax_fft.set_xlabel("Frequency (bpm)")
            ax_fft.set_ylabel("Normalised PSD")
            ax_fft.set_xlim(*FFT_DISPLAY_BAND_BPM)
            ax_fft.set_ylim(0.0, 1.05)
            ax_fft.grid(True, alpha=0.3)
            ax_fft.axvspan(HR_LO_BPM, HR_HI_BPM, color="#e8f5e9", zorder=0)

            drew = False
            hr_bits: list[str] = []
            for patch in self.patches:
                seg = last_cpg_fft.get(patch.name)
                if seg is None:
                    continue
                bpm, norm = compute_psd(seg, RESAMPLE_HZ)
                if bpm.size == 0:
                    continue
                color = self.patch_colors.get(patch.name, "C0")
                ax_fft.plot(bpm, norm, color=color, lw=1.4, label=patch.name)
                hr = dominant_hr(bpm, norm)
                if np.isfinite(hr):
                    ax_fft.axvline(hr, color=color, ls="--", lw=1.0, alpha=0.7)
                    hr_bits.append(f"{patch.name} {hr:.0f}")
                drew = True

            ppg_seg = last_ppg_fft[0]
            if ppg_seg is not None:
                bpm, norm = compute_psd(ppg_seg, RESAMPLE_HZ)
                if bpm.size:
                    ax_fft.plot(bpm, norm, color="black", lw=2.0, alpha=0.85, label="PPG")
                    hr_ppg = dominant_hr(bpm, norm)
                    if np.isfinite(hr_ppg):
                        ax_fft.axvline(hr_ppg, color="black", ls="--", lw=1.4, alpha=0.9)
                        hr_bits.append(f"PPG {hr_ppg:.0f}")
                    drew = True

            title = f"{fft_label} · Live PSD — CPG vs PPG"
            if hr_bits:
                title += f"  ({' · '.join(hr_bits)} bpm)"
            ax_fft.set_title(title, fontsize=10)
            if drew:
                ax_fft.legend(loc="upper right", fontsize="x-small", ncol=3)

        def update() -> None:
            times, grids = self.reader.snapshot()
            if times.size == 0:
                if self.reader.error:
                    status.set_text(f"stream error: {self.reader.error}")
                return

            latest = grids[-1]
            full_im.set_data(latest)
            fvmin, fvmax = symmetric_limits(latest, None)
            full_im.set_norm(mcolors.TwoSlopeNorm(vmin=fvmin, vcenter=0, vmax=fvmax))
            if not self.detect_attempted:
                remaining = max(0.0, self.detect_delay_s - float(times[-1]))
                ax_full.set_title(
                    f"A · Full-frame Δ (DC contact) — detecting finger in {remaining:.0f}s"
                )
            else:
                ax_full.set_title("A · Full-frame Δ (DC contact)")

            maybe_detect(times, grids)
            accumulate_cpg(times, grids)
            ac_text = update_focus_heatmap(times, grids)
            hrs = update_cpg_trace()
            ppg_hr = update_ppg_trace()
            update_fft()

            ppg_note = ""
            if self.ppg_reader is not None:
                if self.ppg_reader.error:
                    ppg_note = " · PPG: n/a"
                elif np.isfinite(ppg_hr):
                    ppg_note = f" · PPG {ppg_hr:.0f} bpm"

            if self.patches:
                def hr_label(name: str) -> str:
                    hr = hrs.get(name)
                    return f"{name} {hr:.0f}" if hr is not None and np.isfinite(hr) else f"{name} —"

                hr_summary = " · ".join(hr_label(p.name) for p in self.patches) + " bpm"
                if ax_focus is not None and self.focus is not None:
                    focus_hr = hrs.get(self.focus.name)
                    focus_text = (
                        f"{focus_hr:.0f} bpm"
                        if focus_hr is not None and np.isfinite(focus_hr)
                        else "—"
                    )
                    ax_focus.set_title(
                        f"B · {self.focus.name} AC — breathing @ HR ≈ {focus_text}"
                    )
                noun = "waveform" if len(self.patches) == 1 else "waveforms per finger"
                ax_trace.set_title(f"{trace_label} · CPG {noun} — {hr_summary}")
                extras = f" · {ac_text}" if ac_text else ""
                status.set_text(
                    f"t={times[-1]:.1f}s · {self.reader.stream_hz:.1f} Hz · "
                    f"{len(self.patches)} finger(s) · {hr_summary}{ppg_note}{extras}"
                )
            fig.canvas.draw()
            fig.canvas.flush_events()

        fig.suptitle("OnePlus Pad — live capacitive plethysmography (CPG) demo", fontsize=13)
        fig.show()
        try:
            while plt.fignum_exists(fig.number):
                if self.reader.stop_event.is_set():
                    plt.close(fig)
                    break
                update()
                plt.pause(REFRESH_MS / 1000.0)
        finally:
            self.reader.stop()
            if self.ppg_reader is not None:
                self.ppg_reader.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="", help="Path to adb (default: system adb)")
    parser.add_argument("--serial", default="", help="adb device serial")
    parser.add_argument(
        "--detect-delay",
        type=float,
        default=DETECT_DELAY_S,
        help=f"Seconds before auto-detecting the finger region (default: {DETECT_DELAY_S:.0f})",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=PATCH_SIZE,
        help=f"Focused crop size in pixels (default: {PATCH_SIZE})",
    )
    parser.add_argument(
        "--ac-heatmap",
        action="store_true",
        help="Show the finger-region AC heatmap panel (disabled by default)",
    )
    parser.add_argument(
        "--no-ppg",
        action="store_true",
        help="Disable the reference PPG overlay (MAX30101 green over serial)",
    )
    parser.add_argument(
        "--ppg-port",
        default="",
        help="Serial port for the PPG MAX30101 (default: auto-detect)",
    )
    return parser


def main() -> int:
    parsed = build_parser().parse_args()
    adb = Adb(find_adb(parsed.adb or None), parsed.serial or None)
    if not adb_device_ready(adb):
        print("No adb device ready. Connect the OnePlus Pad and enable USB debugging.")
        return 1

    session_t0 = time.monotonic()
    reader = MatrixReader(
        adb,
        SOURCE,
        invert=INVERT_DELTA,
        baseline_frames=BASELINE_FRAMES,
        session_t0=session_t0,
    )
    ppg_reader = None
    if not parsed.no_ppg:
        ppg_reader = PpgReader(
            port=parsed.ppg_port,
            baud=PPG_BAUD,
            sync=PPG_SYNC,
            auto_kill=PPG_AUTO_KILL_PORT_OWNER,
            session_t0=session_t0,
        )
    ac_note = "AC heatmap ON" if parsed.ac_heatmap else "AC heatmap off (pass --ac-heatmap to enable)"
    ppg_note = "PPG overlay ON" if ppg_reader is not None else "PPG overlay off (--no-ppg)"
    print(
        "Starting CPG demo. Keep your finger OFF the screen for ~1 s (baseline),\n"
        "then place a finger and HOLD STILL. The finger region auto-detects at "
        f"t={parsed.detect_delay:.0f}s. {ac_note}. {ppg_note}.\nClose the window to stop."
    )
    reader.start()
    if ppg_reader is not None:
        ppg_reader.start()
    viewer = CpgDemoViewer(
        reader,
        detect_delay_s=parsed.detect_delay,
        patch_size=parsed.patch_size,
        show_ac_heatmap=parsed.ac_heatmap,
        ppg_reader=ppg_reader,
    )
    try:
        viewer.show()
    except KeyboardInterrupt:
        reader.stop()
        if ppg_reader is not None:
            ppg_reader.stop()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
