#!/usr/bin/env python3
"""Real-time whole-hand CPG monitor (OnePlus Pad capacitance + MAX30101 + camera PPG).

Same recording pipeline as ``oneplus_camera_ppg_monitor.py`` -- every byte of
data reading and writing is reused unchanged (capacitance.csv, ppg_green.csv,
camera_ppg.csv, serial_ppg.csv, metadata.json, activity labels, regions.npz).
Only the live UI is different. CPG maps and quality scores use the MAX30101
as the pulse reference whenever that stream is present.

The live maps are now produced by ``oneplus_perfusion_map.compute_cpg_score``
itself -- the *same function* the offline analysis calls -- run over a rolling
window instead of a whole session. Nothing about the score is reimplemented
here, so it cannot drift out of date: a lag-aligned correlation against the
reference PPG, calibrated against that pixel's own circular-shift surrogate
null, a broadband-motion veto, a spatial-coherence rule, and amplitude stated
as the peak-to-peak of the equivalent sinusoid. What this file adds is
everything that makes it work *live*.

Recording works the same way as ``oneplus_camera_ppg_monitor``: **Start
Streaming** opens a throwaway preview so the hand can be placed and the camera
exposure calibrated (**Calibrate AE** — do this once with a fingertip on the
lens, it is what makes the reference PPG readable) while watching the real maps
and the live quality score, and **Start Recording** keeps everything from that
click on. Nothing before it is saved.

Three maps and a signal panel:

  1. **Raw Δ** -- the newest capacitance frame, for placing the hand.
  2. **Signed CPG** -- ``score["cpg_map"]`` on a diverging scale. Sign is real
     and worth seeing: finger cores invert (contact-area modulation) while the
     rim is in phase, so an all-positive map would hide half the structure.
  3. **AC map** -- a growing beat-triggered average of the whole field
     (same fold as the offline Kamshilin BTA movies). Every pixel can show;
     background noise cancels as more beats are folded in, and the finger
     pulse gets stronger. Drawn as ``0 ± A`` on the current phase bin.
  4. **Signal lanes** -- the same streamed traces as ``oneplus_camera_ppg_monitor``:
     MAX30101 and camera PPG (when both are present), plus one CPG lane per
     named finger. Each lane is resampled and high-passed with
     ``process_cpg_history`` (0.5 Hz), not plotted raw. Finger CPG is the
     top-4 PPG-correlated patch mean. Above them sits ``recording_quality``'s
     0-100 score for the trailing window -- the same number the end-of-session
     card reports.

Finger overlays are the same square patches and anatomical names
(thumb→little, plus palm boxes) that the camera monitor draws, not smooth
contact contours.

Motion is handled in real time, in four separate places, because a hand that
shifts once can otherwise poison a whole window:

  * **Common-mode subtraction.** The median of the *far field* (pixels well away
    from any contact) is subtracted from every pixel of the AC map each frame.
    Background pixels carry no pulse but do carry panel-wide drift and
    interference, so this removes the shared component without touching the
    pulse. This is the "subtraction" half of the problem.
  * **Rejection.** ``recording_quality.detect_motion_mask`` itself, unchanged,
    run every score refresh over this window's contact pixels (plus a stale-frame
    mask taken from the raw frames, which resampling would otherwise hide).
    Flagged samples never enter the score: the window is cut into clean runs,
    each edge-trimmed for filter ringing, exactly like ``analysis_runs``. See
    ``_score_job`` for why no baseline is carried between windows.
  * **Veto.** The broadband veto inside ``compute_cpg_score`` still zeroes any
    pixel carrying gross off-peak band power, which is what a slid finger looks
    like even when it survives the mask.
  * **Warning + hold.** A fast frame-diff index dims the AC map and raises a
    banner while the hand is actually moving, and the score maps are *held* at
    their last good values (labelled with their age) rather than redrawn from
    data that cannot support them.

Speed. The score runs on a background thread at ``--refresh-ms``; the UI
animates at ``--ui-refresh-ms`` and only ever does O(pixels) work per tick (a
causal IIR band-pass carried forward frame by frame, a median, a 3x3 blur), so
the AC map beats smoothly while the statistics catch up behind it.

Run (identical recording flags to the camera monitor, plus live-analysis knobs):
    python3 oneplus_perfusion_monitor.py
    python3 oneplus_perfusion_monitor.py --window-s 40 --gate none
    python3 oneplus_perfusion_monitor.py --ui-refresh-ms 50

    python3 oneplus_perfusion_monitor.py --path benchmarks --auto
    python3 oneplus_perfusion_monitor.py --path benchmarks --name siqi-wholehand-7 --auto
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

import oneplus_camera_ppg_monitor as cam
import oneplus_ppg_monitor as opm
from finger_live_view import (
    FINGER_PATCH_SIZE,
    FingerPatch,
    STRATEGY_SELECTION_REFRESH_S,
    detect_finger_patches,
    rebuild_top4_history,
    refresh_top4_ppg_corr_selection,
    top4_ppg_corr_sample,
)
from oneplus_capacitance import COLS, ROWS, Adb, find_adb, resolve_adb_serial
from oneplus_cpg_demo import (
    PPG_COLOR,
    PPG_HP_CUTOFF_HZ,
    SIGNAL_WINDOW_S,
    TRACE_LANE_GAP,
    TRACE_LANE_HALF_H,
    TRACE_SCALE_WINDOW_S,
    process_cpg_history,
    trace_lane_step,
)
from oneplus_monitor import build_rwgb_colormap, symmetric_limits
from ppg_sources import live_scoring_ppg_source, ppg_value_column
from oneplus_perfusion_map import (
    BROADBAND_VETO_X,
    CARDIAC_HI_HZ,
    CARDIAC_LO_HZ,
    MIN_ABS_Z,
    SOFT_Z_HI,
    SOFT_Z_LO,
    _pooled_z,
    bandpass_runs,
    compute_cpg_score,
    estimate_global_lag,
    fold_beat_cycle,
    symmetric_color_limits,
)
from recording_quality import (
    LIVE_MIN_SPAN_S,
    LIVE_WINDOW_S,
    analyze_recording,
    format_quality_summary,
    overall_quality,
    show_quality_summary,
    SCORE_COLORS,
    clean_slices,
    detect_motion_mask,
    score_window,
    stale_frame_mask,
)

# --- recording (unchanged) -------------------------------------------------- #
PPG_LEGACY_CHANNEL = "green"  # camera channel mirrored into ppg_green.csv

# --- rolling analysis window ------------------------------------------------ #
# The same trailing window ``recording_quality`` scores live everywhere else
# (and therefore the same one ``oneplus_camera_ppg_monitor`` streams), taken
# from that module rather than restated, so the CPG map and the 0-100 quality
# number can never end up describing different spans of time. It is also the
# right length on its own terms: ~55 beats at 70 bpm, where the surrogate null's
# sd has settled enough that the map stops reshuffling between refreshes, and
# long enough that a few seconds of motion still leaves a scorable clean run.
WINDOW_S = LIVE_WINDOW_S
MIN_WINDOW_S = LIVE_MIN_SPAN_S   # ...and the same floor, so both start together
FS_ANALYSIS = 10.0       # uniform resample rate for the analysis
# Live edge trim / minimum run. Offline uses 5 s and 12 s, which needs 22 s of
# *contiguous* clean data -- one blink of motion in a 30 s window would then
# leave nothing at all. 2.5 s still covers most of the 0.7-3 Hz sosfiltfilt
# transient, and 8 s is ~9 beats, enough to carry a correlation.
EDGE_TRIM_S = 2.5
MIN_RUN_S = 8.0
N_SURROGATES = 200       # same as offline; ~30 ms of BLAS at this window size
# Same default as the offline analysis: the raw projection, nothing suppressed.
# 'soft' is available and is the better *picture*, but over a 25 s window it
# leaves almost every pixel below |z| = 2 and the map reads as blank, which is
# a worse lie than showing the noise floor honestly.
SCORE_GATE = "none"
# The cap->PPG lag is a rig constant (~50-100 ms), but a single 25 s window is
# thin enough that the estimator sometimes lands on the edge of its own
# sub-beat search window -- and a wrong lag flips the SIGN of the whole map.
# Carrying the median of the recent estimates costs nothing and makes a single
# bad window a no-op instead of a polarity inversion.
LAG_HISTORY = 9
LAG_MIN_ESTIMATES = 3
# Same treatment for the heart rate, for the same reason: see _window_hr.
HR_HISTORY = 9
HR_MIN_ESTIMATES = 3
HR_MIN_SPAN_S = 12.0     # clean seconds a window needs before its HR estimate counts

# --- UI cadence ------------------------------------------------------------- #
SCORE_REFRESH_MS = 900   # how often the heavy score is recomputed (worker thread)
# How often the AC map / traces redraw. The floor here is matplotlib, not the
# analysis: _update itself costs ~5 ms, while rendering this figure costs ~75 ms
# (a single bare imshow of the same size already costs 25). 120 ms is therefore
# the honest number -- ~8 frames per beat at 85 bpm, which reads as a pulse.
UI_REFRESH_MS = 120
FINGER_DETECT_PERIOD_S = 0.5  # same dynamic re-detect cadence as the camera monitor

# --- colour scales ---------------------------------------------------------- #
VMAX_EMA = 0.3           # EMA weight on each refresh's new robust colour bound
# The AC pedestal, as a multiple of the map's own robust AC amplitude. 2.0 is
# the "1000 ± 5 becomes 10 ± 5" the display is for: the pulse swings through the
# middle half of the colour ramp and never reaches either end, so a pixel reads
# as brightening and dimming rather than as crossing a sign.
AC_PEDESTAL_RATIO = 2.0
AC_SMOOTH_SIGMA = 0.7    # Gaussian blur (px) on the AC map
AC_DC_TAU_S = 2.0        # time constant of the live DC estimate behind --ac-dc-min
# 0 = show every pixel, including the untouched background (the offline
# beat-triggered movies do the same). >0 fades the AC out below that live |Δ|.
AC_DC_MIN = 0.0
# How often the live PPG drive sample for the AC movie is refreshed.
AC_DRIVE_CACHE_S = 0.12
# Growing beat-triggered average over the same trailing window as the CPG score.
AC_ACCUM_S = WINDOW_S
AC_BTA_BINS = 24
AC_BTA_MIN_BEATS = 5
AC_BTA_MIN_WINDOW_S = 8.0
AC_BTA_EDGE_S = 0.6
AC_BTA_RECOMPUTE_S = 0.6

# --- artifact rejection ----------------------------------------------------- #
# A glitchy sense line lights a whole column/row. It is a *spatial* outlier
# (hot at nearly every cell of the line), so detect and zero it. A real finger
# touches only a few cells of a column, so its fill fraction stays low.
BADLINE_FILL = 0.6       # a bad line is "hot" at >=60% of its cells
BADLINE_Z = 5.0          # ...and its mean is >=5 robust-sigma above other lines
MOTION_RATIO = 2.5       # fast frame-diff ratio that raises the live motion banner
FAR_FIELD_DILATIONS = 3  # contact dilations that define "far field" for common mode
RATE_WINDOW = 60         # samples used for the rolling achieved-rate estimate
STALE_WARN_STREAK = 2    # warn after this many consecutive identical cap frames
SCORE_STALE_WARN_S = 6.0 # a held score older than this is called out in the title


# --------------------------------------------------------------------------- #
# Rolling achieved sample rate (same idea as oneplus_multimodal_monitor)
# --------------------------------------------------------------------------- #
def _estimate_rate_hz(times, *, min_samples: int = 3) -> float | None:
    if len(times) < min_samples:
        return None
    window = list(times)[-RATE_WINDOW:]
    span = window[-1] - window[0]
    if span <= 0:
        return None
    return (len(window) - 1) / span


def _format_rate_hz(times) -> str:
    rate = _estimate_rate_hz(times)
    return f"{rate:.2f} Hz" if rate is not None else "— Hz"


# --------------------------------------------------------------------------- #
# Rolling-window resample (live analogue of oneplus_perfusion_map.resample_uniform)
# --------------------------------------------------------------------------- #
def _dedup_increasing(x, y):
    """interp1d needs strictly increasing x; drop repeated timestamps."""
    x = np.asarray(x, float)
    keep = np.concatenate(([True], np.diff(x) > 0))
    return x[keep], np.asarray(y)[keep]


def _patch_full_mask(patch: FingerPatch, shape: tuple[int, int]) -> np.ndarray:
    """Boolean grid mask for a camera-monitor square / palm box."""
    mask = np.zeros(shape, dtype=bool)
    y0 = max(0, int(patch.y_min))
    y1 = min(shape[0], int(patch.y_max))
    x0 = max(0, int(patch.x_min))
    x1 = min(shape[1], int(patch.x_max))
    if y1 <= y0 or x1 <= x0:
        return mask
    if patch.mask is not None:
        local = np.asarray(patch.mask, dtype=bool)
        ly0 = y0 - int(patch.y_min)
        lx0 = x0 - int(patch.x_min)
        local_h, local_w = y1 - y0, x1 - x0
        if local.shape[0] >= ly0 + local_h and local.shape[1] >= lx0 + local_w:
            mask[y0:y1, x0:x1] = local[ly0 : ly0 + local_h, lx0 : lx0 + local_w]
            return mask
    mask[y0:y1, x0:x1] = True
    return mask


class _ScoredRegion:
    """Minimal region record so ``_score_regions`` can key on finger names."""

    __slots__ = ("index", "name", "mask", "kind")

    def __init__(self, index: int, name: str, mask: np.ndarray, kind: str):
        self.index = index
        self.name = name
        self.mask = mask
        self.kind = kind


def _nearest_index(src_t: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    """For each ``dst_t``, the index of the closest sample in sorted ``src_t``."""
    idx = np.clip(np.searchsorted(src_t, dst_t), 1, len(src_t) - 1)
    left = dst_t - src_t[idx - 1]
    right = src_t[idx] - dst_t
    return np.where(left <= right, idx - 1, idx)


def resample_window(cap_t, cap_stack, ppg_x, ppg_y, fs, min_window_s):
    """Interpolate the recent cap frames and PPG onto one uniform axis.

    Returns ``(t_uniform, cap_u, ppg_u, stale_u)`` or ``None`` when the overlap
    is too short to resolve the heart-rate band yet. ``stale_u`` marks uniform
    samples whose nearest raw frame was bit-identical to its predecessor: a
    frozen proc cache is a hardware fact, not a judgement call, and it must not
    reach the correlation as if it were quiet data.
    """
    from scipy import interpolate

    if len(cap_t) < 8 or len(ppg_x) < 8:
        return None
    cap_t = np.asarray(cap_t, float)
    cap_stack = np.asarray(cap_stack, float)
    ppg_x = np.asarray(ppg_x, float)
    ppg_y = np.asarray(ppg_y, float)

    t_lo = max(float(cap_t[0]), float(ppg_x[0]))
    t_hi = min(float(cap_t[-1]), float(ppg_x[-1]))
    if t_hi - t_lo < min_window_s:
        return None

    tu = np.arange(t_lo, t_hi, 1.0 / fs)
    if len(tu) < 16:
        return None

    ct, cg = _dedup_increasing(cap_t, cap_stack)
    cap_fn = interpolate.interp1d(
        ct, cg, axis=0, kind="linear", bounds_error=False, fill_value=(cg[0], cg[-1])
    )
    cap_u = cap_fn(tu)

    px, py = _dedup_increasing(ppg_x, ppg_y)
    if px.size < 8:
        return None
    ppg_fn = interpolate.interp1d(
        px, py, kind="linear", bounds_error=False, fill_value=(py[0], py[-1])
    )
    ppg_u = ppg_fn(tu)

    stale_raw = stale_frame_mask(cap_stack.reshape(len(cap_stack), -1))
    stale_u = stale_raw[_nearest_index(cap_t, tu)]
    return tu, cap_u, ppg_u, stale_u


def live_runs(motion_mask, fs: float, edge_s: float, min_run_s: float):
    """Motion-free stretches, edge-trimmed. Live twin of ``analysis_runs``.

    Same three reasons a sample cannot be used as offline, minus the save-period
    clipping (a live window is one period by construction): it is inside a
    motion interval, or it is within ``edge_s`` of a run boundary where
    ``sosfiltfilt`` rings hard enough to dominate a correlation.
    """
    edge = int(round(edge_s * fs))
    need = int(round(min_run_s * fs))
    runs = []
    for lo, hi in clean_slices(np.asarray(motion_mask, dtype=bool), min_samples=1):
        a, b = lo + edge, hi - edge
        if b - a >= need:
            runs.append((a, b))
    return runs


# --------------------------------------------------------------------------- #
# Live AC: a causal band-pass carried forward frame by frame
# --------------------------------------------------------------------------- #
class LiveCardiacBandpass:
    """Causal 0.7-3 Hz band-pass with persistent filter state, any trailing shape.

    The offline score uses ``sosfiltfilt``, which is non-causal: its output is
    worst exactly at the newest sample, so it cannot draw a live frame. A causal
    ``sosfilt`` whose delay state is carried across polls can, at the cost of a
    fixed group delay of ~0.2 s -- invisible on a map only ever compared with
    itself, and constant, so the AC map and the PPG strip stay in step with each
    other once the strip is annotated with it.

    The state is initialised at the *current* DC (``sosfilt_zi``), so a 1000-count
    baseline does not ring through the first seconds of the display.
    """

    def __init__(self, order: int = 2):
        self.order = order
        self._fs = None
        self._sos = None
        self._zi = None

    def _design(self, fs: float, x0) -> None:
        hi = min(CARDIAC_HI_HZ, 0.45 * fs)
        lo = min(CARDIAC_LO_HZ, 0.5 * hi)
        self._sos = signal.butter(self.order, [lo, hi], btype="band", fs=fs, output="sos")
        zi = signal.sosfilt_zi(self._sos)  # (n_sections, 2)
        x0 = np.asarray(x0, dtype=float)
        # Trailing shape is whatever the caller filters: () for the reference
        # PPG, (ROWS, COLS) for the capacitance frames.
        self._zi = zi.reshape(zi.shape + (1,) * x0.ndim) * x0
        self._fs = fs

    def push(self, frames: np.ndarray, fs: float) -> np.ndarray | None:
        """Filter a chunk of new samples ``(k, *trailing)``; returns the chunk."""
        frames = np.asarray(frames, dtype=float)
        if frames.size == 0 or not np.isfinite(fs) or fs < 2.0:
            return None
        # Redesign only on a real rate change: the cap stream is jittery, and
        # rebuilding the filter every poll would restart its transient forever.
        if self._sos is None or abs(fs - self._fs) > 0.15 * self._fs:
            self._design(fs, frames[0])
        out, self._zi = signal.sosfilt(self._sos, frames, axis=0, zi=self._zi)
        return out


# --------------------------------------------------------------------------- #
# Background score worker
# --------------------------------------------------------------------------- #
class _ScoreWorker(threading.Thread):
    """Run one job at a time off the UI thread; newer jobs replace older ones.

    Dropping the queued job rather than queueing is the point: a stale window is
    worthless the moment a fresher one exists, and a backlog would make the maps
    lag further behind the hand the busier the machine got.
    """

    def __init__(self, compute):
        super().__init__(daemon=True)
        self._compute = compute
        self._cv = threading.Condition()
        self._job = None
        self._result = None
        self._running = False
        self._stop = False

    @property
    def busy(self) -> bool:
        with self._cv:
            return self._running or self._job is not None

    def submit(self, job) -> None:
        with self._cv:
            self._job = job
            self._cv.notify()

    def take(self):
        with self._cv:
            result, self._result = self._result, None
            return result

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()

    def run(self) -> None:
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                job, self._job = self._job, None
                self._running = True
            try:
                out = self._compute(job)
            except Exception as error:  # one bad window must not kill the thread
                out = {"error": f"{type(error).__name__}: {error}"}
            with self._cv:
                self._result = out
                self._running = False


# --------------------------------------------------------------------------- #
# Live viewer
# --------------------------------------------------------------------------- #
class PerfusionLiveViewer:
    """Rolling signed CPG score, a live AC map, and streamed signal lanes."""

    def __init__(
        self,
        *,
        run_dir,
        cap_tailer,
        ppg_tailer,
        stop_event,
        label_panel,
        window_s=WINDOW_S,
        min_window_s=MIN_WINDOW_S,
        fs=FS_ANALYSIS,
        refresh_ms=SCORE_REFRESH_MS,
        ui_refresh_ms=UI_REFRESH_MS,
        edge_trim_s=EDGE_TRIM_S,
        min_run_s=MIN_RUN_S,
        surrogates=N_SURROGATES,
        gate=SCORE_GATE,
        z_gate=MIN_ABS_Z,
        keep_isolated=False,
        broadband_veto=BROADBAND_VETO_X,
        lag_s=None,
        signed_color_max=None,
        raw_color_max=None,
        ac_pedestal=AC_PEDESTAL_RATIO,
        ac_smooth=AC_SMOOTH_SIGMA,
        ac_dc_min=AC_DC_MIN,
        common_mode=True,
        mask_cols=(),
        mask_rows=(),
        detect_bad_lines=True,
        motion_detect=True,
        motion_ratio=MOTION_RATIO,
        motion_threshold_scale=1.0,
        calibrate_ae_callback=None,
        start_streaming_callback=None,
        start_recording_callback=None,
        stop_streaming_callback=None,
        stop_recording_callback=None,
        auto_calibrate_s=None,
        auto_record_s=None,
        serial_ppg_tailer=None,
        z_threshold=opm.CONTACT_Z_THRESHOLD,
        min_size=opm.CONTACT_MIN_BLOB_SIZE,
        delta_threshold=opm.CONTACT_DELTA_THRESHOLD,
        finger_patch_size=FINGER_PATCH_SIZE,
        ppg_label="cam PPG",
        serial_ppg_label="MAX30101",
    ):
        self.run_dir = run_dir
        self.cap_tailer = cap_tailer
        self.ppg_tailer = ppg_tailer
        self.serial_ppg_tailer = serial_ppg_tailer
        self.ppg_label = ppg_label
        self.serial_ppg_label = serial_ppg_label
        self.stop_event = stop_event
        self.label_panel = label_panel
        self.window_s = window_s
        self.min_window_s = min_window_s
        self.fs = fs
        self.refresh_ms = refresh_ms
        self.ui_refresh_ms = ui_refresh_ms
        self.edge_trim_s = edge_trim_s
        self.min_run_s = min_run_s
        self.surrogates = surrogates
        self.gate = gate
        self.z_gate = z_gate
        self.keep_isolated = keep_isolated
        self.broadband_veto = broadband_veto
        self.lag_s = lag_s
        self.signed_color_max = signed_color_max
        self.raw_color_max = raw_color_max
        self.ac_pedestal = ac_pedestal
        self.ac_smooth = ac_smooth
        self.ac_dc_min = ac_dc_min
        self.common_mode = common_mode
        self.mask_cols = list(mask_cols)
        self.mask_rows = list(mask_rows)
        self.detect_bad_lines = detect_bad_lines
        self.motion_detect = motion_detect
        self.motion_ratio = motion_ratio
        self.calibrate_ae_callback = calibrate_ae_callback
        self.start_streaming_callback = start_streaming_callback
        self.start_recording_callback = start_recording_callback
        self.stop_streaming_callback = stop_streaming_callback
        self.stop_recording_callback = stop_recording_callback
        self.auto_calibrate_s = auto_calibrate_s
        self.auto_record_s = auto_record_s
        # With no callbacks this is the old always-on recorder, so both are true.
        self.streaming = start_streaming_callback is None
        self.recording = start_recording_callback is None
        self._stream_button = None
        self._record_button = None
        self.z_threshold = z_threshold
        self.min_size = min_size
        self.delta_threshold = delta_threshold
        self.finger_patch_size = finger_patch_size

        # Rolling cap buffer (kept trimmed to window_s).
        self._cap_t: list[float] = []
        self._cap_frames: list[np.ndarray] = []
        self._diff_hist: list[float] = []   # mean |Δ| between consecutive frames

        # Live DC estimate (optional --ac-dc-min fade) and growing BTA state.
        self._dc_frame = None
        self._phase_cache = None
        self._bta_t: list[float] = []
        self._bta_frames: list[np.ndarray] = []
        self._bta_cycle = None
        self._bta_n = 0
        self._bta_recompute_t = 0.0
        self._ac_bound = None
        # Same raw CPG histories the camera monitor streams (then process_cpg_history).
        self.finger_patches: list[FingerPatch] | None = None
        self.finger_detection_locked = False
        self.patch_colors: dict[str, str] = {}
        self._cpg_times: list[float] = []
        self._cpg_raw: dict[str, list[float]] = {}
        self._cpg_pixel_raw: dict[str, dict[str, list[float]]] = {}
        self._cpg_pixel_cols: dict[str, list[str]] = {}
        self._cpg_selection: dict[str, dict] = {}
        self._last_selection_t: dict[str, float] = {}
        self._last_consumed_t = -1.0
        self._last_dynamic_detection_s = -1e9
        self._quality = None
        self._quality_regions: dict = {}

        # Score state, produced on the worker thread.
        self._motion_scale = motion_threshold_scale
        self._worker = _ScoreWorker(self._score_job)
        self._lag_history: list[int] = []
        self._hr_history: list[float] = []
        self._score = None          # last SUCCESSFUL score result (held)
        self._score_note = ""       # why the score is being held, if it is
        self._last_submit = 0.0
        self._regions: list = []
        self._contact_mask = None
        self._far_field = None
        self._signed_bound = None
        self._ac_bound = None
        self._raw_bound = None
        self._overlay_artists: list = []
        self._overlay_signature: tuple = ()
        self._bad_cols: list[int] = []
        self._bad_rows: list[int] = []
        self._lane_signature: tuple = ()
        self._lane_artists: list = []
        self._lane_lines: dict = {}
        self._lane_scale_text: dict = {}
        self._lane_centers: dict = {}
        self._hr_bpm = float("nan")
        self._cap_stale_streak = 0
        self._ppg_ok = True
        self._ppg_msg = ""

    # --- rolling buffer maintenance ---------------------------------------- #
    def _ingest(self):
        """Poll both streams into the rolling buffers."""
        fresh = self.cap_tailer.poll_completed_frames()
        for grid, _frame, elapsed in fresh:
            frame = grid.astype(np.float64)
            # Accumulate the frame-to-frame change as it arrives. Re-deriving it
            # from the whole buffer on every UI tick would re-stack ~200 frames
            # 12 times a second for one scalar.
            if self._cap_frames:
                self._diff_hist.append(float(np.abs(frame - self._cap_frames[-1]).mean()))
                dt = max(float(elapsed) - self._cap_t[-1], 1e-3)
                alpha = min(dt / AC_DC_TAU_S, 1.0)
                self._dc_frame = (1.0 - alpha) * self._dc_frame + alpha * frame
            else:
                self._dc_frame = frame.copy()
            self._cap_t.append(float(elapsed))
            self._cap_frames.append(frame)
            self._bta_t.append(float(elapsed))
            self._bta_frames.append(frame)
        self.ppg_tailer.poll()
        if self.serial_ppg_tailer is not None:
            self.serial_ppg_tailer.poll()

        # Trim to the rolling window (keep a little slack for the resample edges).
        if self._cap_t:
            cutoff = self._cap_t[-1] - (self.window_s + 1.0)
            drop = 0
            for t in self._cap_t:
                if t < cutoff:
                    drop += 1
                else:
                    break
            if drop:
                del self._cap_t[:drop]
                del self._cap_frames[:drop]
                del self._diff_hist[:drop]
            self._trim_history(cutoff)
        if self._bta_t:
            bta_cut = self._bta_t[-1] - AC_ACCUM_S
            drop = 0
            for t in self._bta_t:
                if t < bta_cut:
                    drop += 1
                else:
                    break
            if drop:
                del self._bta_t[:drop]
                del self._bta_frames[:drop]
        self._trim_ppg()

    def _clear_cpg_histories(self) -> None:
        self._cpg_times.clear()
        self._cpg_raw.clear()
        self._cpg_pixel_raw.clear()
        self._cpg_pixel_cols.clear()
        self._cpg_selection.clear()
        self._last_selection_t.clear()
        self._last_consumed_t = -1.0

    def _reset_patch_histories(self, patches: list[FingerPatch]) -> None:
        """Allocate per-finger raw buffers the same way the camera monitor does."""
        self._clear_cpg_histories()
        for patch in patches:
            self._cpg_raw.setdefault(patch.name, [])
            if not patch.is_palm:
                self._cpg_pixel_cols[patch.name] = [
                    label for _y, _x, label in patch.pixel_coords()
                ]
                self._cpg_pixel_raw.setdefault(patch.name, {})

    def _maybe_detect_fingers(self, display_grid: np.ndarray) -> None:
        """Same square-blob detector and anatomical names as the camera monitor."""
        if not self.streaming or self.finger_detection_locked:
            return
        elapsed_s = float(self.cap_tailer.elapsed_s)
        if elapsed_s - self._last_dynamic_detection_s < FINGER_DETECT_PERIOD_S:
            return
        self._last_dynamic_detection_s = elapsed_s
        detected = detect_finger_patches(
            np.abs(display_grid).astype(np.float64),
            self.finger_patch_size,
        )
        previous = tuple(
            (p.name, p.kind, p.y_min, p.y_max, p.x_min, p.x_max)
            for p in (self.finger_patches or [])
        )
        current = tuple(
            (p.name, p.kind, p.y_min, p.y_max, p.x_min, p.x_max)
            for p in detected
        )
        if current == previous:
            return
        prev_names = tuple(p.name for p in (self.finger_patches or []))
        if not detected:
            self.finger_patches = None
            self._clear_cpg_histories()
            self._phase_cache = None
            self._contact_mask = None
            self._far_field = None
            return
        self.finger_patches = detected
        self._reset_patch_histories(detected)
        if tuple(p.name for p in detected) != prev_names:
            self._phase_cache = None
        for index, patch in enumerate(detected):
            self.patch_colors.setdefault(patch.name, f"C{index % 10}")
        contact = np.zeros((ROWS, COLS), dtype=bool)
        for patch in detected:
            contact |= _patch_full_mask(patch, (ROWS, COLS))
        self._contact_mask = contact if contact.any() else None
        if self._contact_mask is not None:
            far = ~ndimage.binary_dilation(contact, iterations=FAR_FIELD_DILATIONS)
            self._far_field = far if far.sum() >= 50 else None
        else:
            self._far_field = None

    def _reference_ppg_xy(self):
        """PPG used for top-4 pixel selection: MAX30101 when configured, else camera."""
        tailer = (
            self.serial_ppg_tailer
            if self.serial_ppg_tailer is not None
            else self.ppg_tailer
        )
        if tailer is None:
            return [], []
        green = tailer.traces.get("green")
        if green is not None and green.x:
            return list(green.x), list(green.y)
        return [], []

    def _catch_up_cpg(self) -> None:
        """Append any new cap frames into the same raw CPG histories the camera streams."""
        if not self.finger_patches:
            return
        for elapsed, frame in zip(self._cap_t, self._cap_frames):
            if elapsed <= self._last_consumed_t:
                continue
            self._accumulate_cpg(frame, float(elapsed))

    def _accumulate_cpg(self, display_grid: np.ndarray, elapsed_s: float) -> None:
        """Copy of ``LiveCsvViewer.accumulate_cpg``: patch mean / top-4 vs PPG."""
        if not self.finger_patches or elapsed_s <= self._last_consumed_t:
            return
        self._last_consumed_t = elapsed_s
        self._cpg_times.append(elapsed_s)
        ppg_t, ppg_v = self._reference_ppg_xy()
        for patch in self.finger_patches:
            if patch.is_palm:
                self._cpg_raw.setdefault(patch.name, []).append(
                    float(patch.mean(display_grid))
                )
                continue
            pixel_cols = self._cpg_pixel_cols.setdefault(
                patch.name,
                [label for _y, _x, label in patch.pixel_coords()],
            )
            pixel_raw = self._cpg_pixel_raw.setdefault(patch.name, {})
            for y, x, label in patch.pixel_coords():
                pixel_raw.setdefault(label, []).append(float(display_grid[y, x]))
            last_pick = self._last_selection_t.get(patch.name, -1e9)
            reselected = False
            if (
                ppg_t
                and (elapsed_s - last_pick) >= STRATEGY_SELECTION_REFRESH_S
                and len(self._cpg_times) >= 4
            ):
                selection = refresh_top4_ppg_corr_selection(
                    self._cpg_times,
                    pixel_raw,
                    pixel_cols,
                    ppg_times=ppg_t,
                    ppg_values=ppg_v,
                )
                if selection is not None:
                    self._cpg_selection[patch.name] = selection
                    self._last_selection_t[patch.name] = elapsed_s
                    reselected = True
            if reselected:
                self._cpg_raw[patch.name] = rebuild_top4_history(
                    pixel_raw,
                    pixel_cols,
                    self._cpg_selection.get(patch.name),
                    bipolar_contact=patch.bipolar_contact,
                )
            else:
                self._cpg_raw.setdefault(patch.name, []).append(
                    top4_ppg_corr_sample(
                        patch,
                        display_grid,
                        self._cpg_selection.get(patch.name),
                        pixel_cols,
                    )
                )

    def _refresh_ppg_lock(self):
        """Cache scoring-PPG peaks and a ±1 drive sample for the AC movie."""
        now = time.monotonic()
        cache = self._phase_cache
        if cache is not None and (now - cache[0]) < AC_DRIVE_CACHE_S:
            return cache
        ppg_x, ppg_y = self._ppg_tail()
        if ppg_x is None:
            return cache
        result = process_cpg_history(
            list(ppg_x),
            list(ppg_y),
            band=None,
            hp_cutoff_hz=PPG_HP_CUTOFF_HZ,
            window_s=SIGNAL_WINDOW_S,
            end_t=float(ppg_x[-1]),
        )
        if result is None:
            return cache
        tu, ac, hr = result
        if not np.isfinite(hr) or hr < 35.0 or tu.size < 16:
            return cache
        span = float(tu[-1] - tu[0])
        if span <= 0:
            return cache
        fs = (len(tu) - 1) / span
        # Scale to the last beat's own peak so systole hits ±1. The 0.65
        # divisor keeps most of the cycle near the ends of the colour ramp
        # instead of lingering near white.
        n_beat = max(int(round(fs * 60.0 / max(hr, 40.0))), 8)
        peak = max(float(np.max(np.abs(ac[-n_beat:]))), 1e-9)
        drive = float(np.clip(ac[-1] / (0.65 * peak), -1.0, 1.0))
        min_dist = max(int(round(0.45 * fs * 60.0 / hr)), 2)
        peaks, _ = signal.find_peaks(ac, distance=min_dist)
        peak_t = tu[peaks] if peaks.size else tu[:0]
        ibi = float(np.median(np.diff(peak_t))) if peaks.size >= 2 else float("nan")
        self._phase_cache = (now, peak_t, ibi, drive)
        return self._phase_cache

    def _ppg_drive(self) -> float:
        """Latest scoring-PPG AC, scaled so a typical beat is ±1."""
        lock = self._refresh_ppg_lock()
        if lock is not None:
            return float(lock[3])
        hr = self._hr_bpm
        if np.isfinite(hr) and hr > 35.0 and self._cap_t:
            return float(np.cos(2.0 * np.pi * (hr / 60.0) * self._cap_t[-1]))
        return 0.0

    def _ppg_beats(self) -> int:
        lock = self._refresh_ppg_lock()
        if lock is None:
            return 0
        return int(len(lock[1]))

    def _ppg_phase(self, t: float | None = None) -> float | None:
        """Beat phase in [0, 1) from the scoring PPG."""
        lock = self._refresh_ppg_lock()
        if lock is None:
            return None
        peak_t, ibi = lock[1], lock[2]
        if t is None:
            if not self._cap_t:
                return None
            t = float(self._cap_t[-1])
        if peak_t is not None and len(peak_t) >= 1 and np.isfinite(ibi) and ibi > 0:
            i = int(np.searchsorted(peak_t, t))
            if i == 0:
                return float(((t - peak_t[0]) / ibi) % 1.0)
            if i >= len(peak_t):
                return float(((t - peak_t[-1]) / ibi) % 1.0)
            width = float(peak_t[i] - peak_t[i - 1])
            if width <= 0:
                return float(((t - peak_t[i - 1]) / ibi) % 1.0)
            return float((t - peak_t[i - 1]) / width)
        hr = self._hr_bpm
        if np.isfinite(hr) and hr > 35.0:
            return float(((hr / 60.0) * t) % 1.0)
        return None

    def _reset_bta(self) -> None:
        self._bta_t.clear()
        self._bta_frames.clear()
        self._bta_cycle = None
        self._bta_n = 0
        self._bta_recompute_t = 0.0
        self._ac_bound = None

    def _maybe_recompute_bta(self) -> None:
        """Refold every stored beat into a growing cycle (ungated, whole field)."""
        now = time.monotonic()
        if (now - self._bta_recompute_t) < AC_BTA_RECOMPUTE_S:
            return
        if len(self._bta_t) < 16:
            return
        ppg_x, ppg_y = self._ppg_tail()
        if ppg_x is None:
            return
        packed = resample_window(
            self._bta_t, np.asarray(self._bta_frames), ppg_x, ppg_y,
            self.fs, AC_BTA_MIN_WINDOW_S,
        )
        if packed is None:
            return
        self._bta_recompute_t = now
        _tu, cap_u, ppg_u, _stale = packed
        fs = float(self.fs)
        n = len(cap_u)
        edge = int(round(AC_BTA_EDGE_S * fs))
        if n < 2 * edge + 16:
            return
        try:
            cap_bp = bandpass_runs(
                cap_u, [(edge, n - edge)], fs, edge_s=AC_BTA_EDGE_S,
            )
            ppg_bp = bandpass_runs(
                ppg_u, [(edge, n - edge)], fs, edge_s=AC_BTA_EDGE_S,
            )
        except ValueError:
            return
        if not cap_bp or not ppg_bp:
            return
        hr = self._hr_bpm
        if not np.isfinite(hr) or hr < 35.0:
            lock = self._refresh_ppg_lock()
            if lock is None or not np.isfinite(lock[2]) or lock[2] <= 0:
                return
            hr = 60.0 / float(lock[2])
        f_hr = hr / 60.0
        cycle, n_beats = fold_beat_cycle(
            cap_bp, ppg_bp, fs, f_hr, n_phase=AC_BTA_BINS,
        )
        if cycle is None or n_beats < AC_BTA_MIN_BEATS:
            self._bta_n = int(n_beats)
            return
        self._bta_cycle = np.asarray(cycle, float)
        self._bta_n = int(n_beats)

    def _trim_history(self, cutoff: float) -> None:
        drop = 0
        for t in self._cpg_times:
            if t < cutoff:
                drop += 1
            else:
                break
        if drop:
            del self._cpg_times[:drop]
            for name, values in self._cpg_raw.items():
                del values[:drop]
            for pixels in self._cpg_pixel_raw.values():
                for samples in pixels.values():
                    del samples[:drop]

    def _trim_one_ppg(self, tailer) -> None:
        if tailer is None:
            return
        trace = tailer.traces.get("green")
        if trace is None or not trace.x:
            return
        cutoff = trace.x[-1] - (AC_ACCUM_S + 5.0)
        drop = 0
        for t in trace.x:
            if t < cutoff:
                drop += 1
            else:
                break
        if drop:
            del trace.x[:drop]
            del trace.y[:drop]

    def _trim_ppg(self) -> None:
        """Keep both PPG traces bounded: they are only ever read over the window."""
        self._trim_one_ppg(self.ppg_tailer)
        self._trim_one_ppg(self.serial_ppg_tailer)

    def _tailer_xy(self, tailer):
        if tailer is None:
            return None, None
        trace = tailer.traces.get("green")
        if trace is None or len(trace.x) < 8:
            return None, None
        return trace.x, trace.y

    def _ppg_tail(self):
        """Scoring / maps: MAX30101 whenever that stream is configured."""
        if self.serial_ppg_tailer is not None:
            return self._tailer_xy(self.serial_ppg_tailer)
        return self._tailer_xy(self.ppg_tailer)

    def _measure_cap_stale_streak(self) -> int:
        """Consecutive bit-identical cap frames at the tail of the rolling buffer."""
        streak = 0
        for i in range(len(self._cap_frames) - 1, 0, -1):
            if np.array_equal(self._cap_frames[i], self._cap_frames[i - 1]):
                streak += 1
            else:
                break
        return streak

    def _estimate_live_hr(self) -> float:
        """PPG-only HR estimate before the first full score exists."""
        ppg_x, ppg_y = self._ppg_tail()
        if ppg_x is None:
            return float("nan")
        result = process_cpg_history(
            list(ppg_x),
            list(ppg_y),
            band=None,
            hp_cutoff_hz=PPG_HP_CUTOFF_HZ,
            window_s=SIGNAL_WINDOW_S,
            end_t=float(ppg_x[-1]),
        )
        if result is None:
            return float("nan")
        return result[2]

    def _bad_lines(self, amp):
        """Columns/rows to suppress: manual masks + auto-detected hot sense lines."""
        cols = set(self.mask_cols)
        rows = set(self.mask_rows)
        if self.detect_bad_lines:
            hi = np.percentile(amp, 75)
            for axis, store in ((0, cols), (1, rows)):
                frac = (amp > hi).mean(axis=axis)
                line_mean = amp.mean(axis=axis)
                med = np.median(line_mean)
                mad = np.median(np.abs(line_mean - med)) + 1e-9
                z = (line_mean - med) / (1.4826 * mad)
                for i in np.where((frac > BADLINE_FILL) & (z > BADLINE_Z))[0]:
                    store.add(int(i))
        return sorted(cols), sorted(rows)

    def _ppg_health(self):
        """Assess the reference PPG over the visible window.

        A dead/saturated reference makes the heart rate and every map that leans
        on it meaningless, so a flat strip must be surfaced loudly rather than
        left looking merely "stuck". Camera ROI means are 8-bit (0..255);
        MAX30101 is a much larger ADC and is not clipped against those bounds.
        """
        serial_x, serial_y = self._tailer_xy(self.serial_ppg_tailer)
        cam_x, cam_y = self._tailer_xy(self.ppg_tailer)

        def _window(x, y):
            arr_x = np.asarray(x, float)
            arr_y = np.asarray(y, float)
            return arr_y[arr_x >= arr_x[-1] - self.window_s]

        if self.serial_ppg_tailer is not None:
            if serial_x is None:
                return False, "no MAX30101 data — is the sensor plugged in?"
            ys = _window(serial_x, serial_y)
            if ys.size < 8:
                return False, "no MAX30101 data yet"
            if float(ys.std()) < 0.15:
                return False, "MAX30101 flat — no pulse detected"
            return True, ""
        if cam_x is None:
            return False, "no camera data — is a fingertip on the front camera?"
        ys = _window(cam_x, cam_y)
        if ys.size < 8:
            return False, "no camera data yet"
        clip_hi = float(np.mean(ys >= 254.0))
        clip_lo = float(np.mean(ys <= 1.0))
        if clip_hi > 0.3:
            return False, f"camera saturated ({clip_hi * 100:.0f}% at 255) — cover camera / lower exposure"
        if clip_lo > 0.3:
            return False, f"camera too dark ({clip_lo * 100:.0f}% at 0)"
        if float(ys.std()) < 0.15:
            return False, "camera flat — no pulse detected"
        return True, ""

    def _motion_index(self):
        """Fast frame-to-frame motion: recent change vs the window baseline.

        This is the *instantaneous* detector -- it exists to dim the AC map and
        raise the banner within one frame, which the windowed
        ``detect_motion_mask`` cannot: that one runs at score cadence, a second
        or more behind. Returns ~1 when steady; spikes well above 1 when the hand lifts or a
        finger slides. Ratio form makes it unit- and person-independent.
        """
        if len(self._diff_hist) < 6:
            return 0.0
        d = np.asarray(self._diff_hist, float)
        base = float(np.median(d)) + 1e-6
        recent = float(np.mean(d[-3:]))
        return recent / base

    # --- the heavy score, on the worker thread ----------------------------- #
    def _score_job(self, job):
        """Everything ``oneplus_perfusion_map`` does offline, on one window."""
        started = time.perf_counter()
        tu, cap_u, ppg_u, stale_u, patches = job
        fs = self.fs
        n = len(tu)

        window_mean = cap_u.mean(axis=0)
        if not patches:
            patches = detect_finger_patches(
                np.abs(window_mean).astype(np.float64),
                self.finger_patch_size,
            )
        regions = []
        contact = None
        if patches:
            contact = np.zeros(window_mean.shape, dtype=bool)
            for index, patch in enumerate(patches):
                mask = _patch_full_mask(patch, window_mean.shape)
                contact |= mask
                regions.append(_ScoredRegion(index, patch.name, mask, patch.kind))
        far_field = None
        if contact is not None and contact.any():
            far_field = ~ndimage.binary_dilation(contact, iterations=FAR_FIELD_DILATIONS)
            if far_field.sum() < 50:
                far_field = None

        out = dict(
            regions=regions, contact=contact, far_field=far_field,
            window_mean=window_mean, t_end=float(tu[-1]),
        )

        # --- motion: flag it, then cut it out of the analysis --------------- #
        # ``detect_motion_mask`` unchanged, on this window's contact pixels. Two
        # things are supplied that it cannot derive here. The pixel subset: it
        # expects one region's pixels, and over the whole 38x54 matrix the
        # untouched majority would drown any contact channel. And the stale
        # mask, which must come from the RAW frames -- resampling interpolates,
        # so a repeated frame is no longer bit-identical by the time it reaches
        # this window and the function's own stale test cannot see it.
        #
        # What is deliberately NOT done is carrying a baseline across windows.
        # It looks like the obvious fix for a window that is mostly disturbed
        # (its own median is then disturbance-sized, so little is flagged), but
        # it trades a bounded problem for an unbounded one: the reference PPG
        # steps permanently when a fingertip re-seats on the camera -- measured
        # at ~10x on siqi-wholehand-3 at t = 85 s -- and any carried baseline
        # then reads that new level as motion for as long as it takes to forget
        # the old one. Measured on a 95 s live replay: the ppg_burst channel
        # pinned at 100% and the map was held for 70 s after the hand had
        # settled. The window's own median recovers within one window.
        if self.motion_detect:
            flat = cap_u.reshape(n, -1)
            if contact is not None and int(contact.sum()) >= 8:
                pixels = cap_u[:, contact]
            else:
                # Nothing detected as contact yet: watch the loudest pixels, so
                # the detector still follows whatever is actually on the glass.
                keep = np.argsort(np.abs(flat).mean(axis=0))[-64:]
                pixels = flat[:, keep]
            motion_mask, _index = detect_motion_mask(
                pixels, ppg_u, fs=fs, threshold_scale=self._motion_scale
            )
            motion_mask = motion_mask | np.asarray(stale_u, dtype=bool)
        else:
            motion_mask = np.asarray(stale_u, dtype=bool).copy()
        out["motion_frac"] = float(motion_mask.mean())

        runs = live_runs(motion_mask, fs, self.edge_trim_s, self.min_run_s)
        out["clean_s"] = float(sum(b - a for a, b in runs) / fs)
        if not runs:
            out["error"] = (
                f"no motion-free run ≥ {self.min_run_s:.0f}s "
                f"({out['motion_frac'] * 100:.0f}% of the window rejected)"
            )
            return out

        f_hr = self._window_hr(ppg_u, runs)
        if f_hr is None:
            out["error"] = (
                "settling — heart rate not established yet"
                if self._hr_history else "no cardiac band at this sample rate"
            )
            return out

        score = compute_cpg_score(
            cap_u, ppg_u, fs, runs, f_hr,
            contact_mask=contact,
            n_surrogates=self.surrogates,
            z_gate=self.z_gate,
            gate=self.gate,
            require_neighbour=not self.keep_isolated,
            lag_samples=self._window_lag(cap_u, ppg_u, runs, f_hr, contact),
            broadband_veto_x=self.broadband_veto if self.broadband_veto > 0 else np.inf,
            edge_s=self.edge_trim_s,
        )

        signed = np.asarray(score["cpg_map"], float).copy()
        bad_cols, bad_rows = self._bad_lines(np.abs(np.asarray(score["cpg_amp_ungated"])))
        if bad_cols:
            signed[:, bad_cols] = 0.0
        if bad_rows:
            signed[bad_rows, :] = 0.0

        # The same 0-100 number the end-of-session score card reports, scored
        # the way the camera monitor scores it: one region at a time, then
        # combined by ``overall_quality`` (which drops palms, since a palm
        # rarely carries a readable pulse and would mark down a hand whose
        # fingers are all good). Scoring every contact together instead was
        # tried and is wrong -- the palm runs anti-phase to the fingers, so the
        # pooled trace cancels and the CPG peak came out at 34 bpm against an
        # 85 bpm reference.
        out["quality_regions"] = self._score_regions(tu, cap_u, ppg_u, regions)
        out["quality"] = (
            overall_quality(list(out["quality_regions"].values()))
            if out["quality_regions"] else None
        )

        out.update(
            signed=signed,
            hr_bpm=f_hr * 60.0,
            lag_s=float(score["lag_s"]),
            n_runs=int(score["n_runs"]),
            analysed_s=float(score["analysed_s"]),
            n_moving=int(np.asarray(score["moving_map"]).sum()),
            n_sig=int(np.asarray(score["sig_map"]).sum()),
            bad_cols=bad_cols, bad_rows=bad_rows,
            compute_ms=(time.perf_counter() - started) * 1000.0,
        )
        return out

    def _score_regions(self, tu, cap_u, ppg_u, regions) -> dict:
        """``recording_quality.score_window`` per contact, keyed by region name."""
        if not regions:
            return {}
        areas = np.array([int(r.mask.sum()) for r in regions])
        palm_index = (
            int(np.argmax(areas))
            if areas.size and areas.max() >= 4 * np.median(areas) else -1
        )
        scores = {}
        for i, region in enumerate(regions):
            mask = region.mask
            if int(mask.sum()) < 4:
                continue
            try:
                row = score_window(tu, cap_u[:, mask], tu, ppg_u, end_s=float(tu[-1]))
            except (ValueError, IndexError):
                continue
            if row is None:
                continue
            name = region.name or f"region {region.index}"
            kind = getattr(region, "kind", None) or (
                "palm" if i == palm_index else "finger"
            )
            scores[name] = {
                "region_name": name,
                "region_kind": kind,
                **row,
            }
        return scores

    def _window_hr(self, ppg_u, runs) -> float | None:
        """Reference heart rate for this window, in Hz.

        Over the same motion-free runs the score uses, as offline -- measuring
        it over the whole window instead was tried and is worse (a placement
        transient dominates the spectrum: 4.9% of windows landed more than
        15 bpm off, against 0.0% here). One long Welch segment rather than the
        offline ``len // 4``: a live window cannot afford to spend resolution on
        averaging, and four segments of a 9 s run put df near 0.3 Hz (~18 bpm).
        The band still starts at 0.7 Hz, not HR_LOW = 0.5 Hz, so contact
        settling drift cannot be elected as a heart rate.

        The returned value is the median of the recent estimates, not this
        window's. A heart rate moves by a few bpm per second, so a window that
        jumps is the estimator slipping, not the heart -- on a short clean run
        the peak can slide to the edge of the band, and one measured live replay
        put an 85 bpm pulse at 48 bpm, which makes every map downstream
        meaningless. A median over nine windows absorbs that while still
        following a real change within about five seconds.
        """
        fs = self.fs
        segments = bandpass_runs(ppg_u, runs, fs, edge_s=self.edge_trim_s)
        if not segments:
            return None
        ppg_cat = np.concatenate(segments)
        if len(ppg_cat) < HR_MIN_SPAN_S * fs:
            # Too short to resolve the band (df ~ 0.12 Hz at 8 s), so it does not
            # get a vote -- otherwise a run of barely-scorable windows walks the
            # median down and the displayed rate halves.
            history = self._hr_history
            return float(np.median(history)) if len(history) >= HR_MIN_ESTIMATES else None
        nper = min(len(ppg_cat), int(round(32 * fs)))
        f_w, p_w = signal.welch(ppg_cat, fs=fs, nperseg=max(nper, 16))
        in_band = (f_w >= CARDIAC_LO_HZ) & (f_w <= min(CARDIAC_HI_HZ, 0.45 * fs))
        if not in_band.any():
            return None
        self._hr_history.append(float(f_w[in_band][np.argmax(p_w[in_band])]))
        del self._hr_history[:-HR_HISTORY]
        if len(self._hr_history) < HR_MIN_ESTIMATES:
            # Refuse to score rather than score at a guess. The first windows
            # carry the least clean data and give the worst estimate -- measured
            # 163, 162 and 122 bpm on a pulse that was 85 -- and a map built at
            # the wrong f_hr looks exactly as confident as a right one.
            return None
        return float(np.median(self._hr_history))

    def _window_lag(self, cap_u, ppg_u, runs, f_hr, contact) -> int:
        """The cap->PPG lag to score this window with, in samples.

        ``compute_cpg_score`` would estimate this itself, but only from the
        window in front of it. The lag is a property of the rig, not of the
        window, so it is estimated here and then carried: the median of the
        recent estimates. A window whose seeds are too weak to place the pulse
        lands on the edge of the sub-beat search and returns a lag half a beat
        out, which inverts the sign of every pixel -- one such window must not
        be allowed to flip the map.
        """
        if self.lag_s is not None:
            return int(round(self.lag_s * self.fs))
        fs = self.fs
        cap_zs, _sd = _pooled_z(bandpass_runs(cap_u, runs, fs, edge_s=self.edge_trim_s))
        ppg_zs, _ = _pooled_z(bandpass_runs(ppg_u, runs, fs, edge_s=self.edge_trim_s))
        lag, _peak = estimate_global_lag(cap_zs, ppg_zs, fs, f_hr, contact)
        self._lag_history.append(int(lag))
        del self._lag_history[:-LAG_HISTORY]
        if len(self._lag_history) < LAG_MIN_ESTIMATES:
            return int(lag)
        return int(round(float(np.median(self._lag_history))))

    # --- one UI tick ------------------------------------------------------- #
    def _update(self, _frame):
        import matplotlib.colors as mcolors

        self._ingest()
        self._maybe_recompute_bta()
        latest = self._cap_frames[-1] if self._cap_frames else None
        if latest is not None:
            self._maybe_detect_fingers(latest)
            self._catch_up_cpg()
        self._collect_score()
        self._maybe_submit()

        self._cap_stale_streak = self._measure_cap_stale_streak()
        cap_stale = self._cap_stale_streak >= STALE_WARN_STREAK
        self._ppg_ok, self._ppg_msg = self._ppg_health()
        motion_idx = self._motion_index() if self.motion_detect else 0.0
        moving = motion_idx > self.motion_ratio

        # Left panel: the live newest raw frame (instantaneous).
        if latest is not None:
            _lo, hi = symmetric_limits(latest, self.raw_color_max)
            if self.raw_color_max:
                self._raw_bound = hi
            elif self._raw_bound is None:
                self._raw_bound = hi
            else:
                self._raw_bound = 0.7 * self._raw_bound + 0.3 * hi
            bound = max(self._raw_bound, 1e-6)
            self._raw_im.set_data(latest)
            self._raw_im.set_norm(mcolors.TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound))

        self._draw_score()
        self._draw_ac(moving)
        self._draw_regions()
        self._update_strip()
        self._update_titles(cap_stale, motion_idx, moving)
        return []

    def _collect_score(self):
        result = self._worker.take()
        if result is None:
            return
        self._score_note = result.get("error", "")
        if "regions" in result:
            self._regions = result["regions"]
            if not self.finger_patches:
                self._contact_mask = result["contact"]
                self._far_field = result["far_field"]
        if "quality" in result:
            self._quality = result["quality"]
            self._quality_regions = result.get("quality_regions") or {}
        if "signed" in result:
            self._score = result
            self._bad_cols, self._bad_rows = result["bad_cols"], result["bad_rows"]
            self._hr_bpm = result["hr_bpm"]

    def _maybe_submit(self):
        """Hand the worker a fresh window, at most one job in flight."""
        now = time.monotonic()
        if self._worker.busy or (now - self._last_submit) * 1000.0 < self.refresh_ms:
            return
        ppg_x, ppg_y = self._ppg_tail()
        if ppg_x is None or not self._cap_frames:
            return
        packed = resample_window(
            self._cap_t, np.asarray(self._cap_frames), ppg_x, ppg_y,
            self.fs, self.min_window_s,
        )
        if packed is None:
            return
        self._last_submit = now
        self._worker.submit((*packed, list(self.finger_patches or [])))

    def _ac_wait_text(self) -> str:
        if not self.streaming:
            return "Waiting for data\nStart Streaming to fill this map"
        if not self._ppg_ok:
            return f"Waiting to lock onto PPG beats\n{self._ppg_msg}"
        have = self._bta_n
        need = AC_BTA_MIN_BEATS
        return f"Averaging beats\n{have}/{need} folded — pulse builds as more arrive"

    def _draw_ac(self, moving):
        """Current phase of the growing beat-triggered average (``0 ± A``).

        Ungated whole field. Each recompute folds every beat since stream start
        (up to ``AC_ACCUM_S``). Uncorrelated background cancels; the finger
        pulse stays and reads stronger as N grows.
        """
        ready = self._bta_cycle is not None and self._bta_n >= AC_BTA_MIN_BEATS
        self._ac_wait.set_visible(not ready)
        if not ready:
            self._ac_wait.set_text(self._ac_wait_text())
            self._ac_im.set_data(np.zeros((ROWS, COLS)))
            self._ac_im.set_clim(-1.0, 1.0)
            self._motion_banner.set_visible(False)
            return
        phase = self._ppg_phase()
        n_bins = self._bta_cycle.shape[0]
        index = 0 if phase is None else int(np.floor(phase * n_bins)) % n_bins
        ac = np.asarray(self._bta_cycle[index], float)
        if self._dc_frame is not None and self.ac_dc_min > 0:
            lo, hi = 0.5 * self.ac_dc_min, self.ac_dc_min
            ac = ac * np.clip((np.abs(self._dc_frame) - lo) / (hi - lo), 0.0, 1.0)
        if self._bad_cols:
            ac[:, self._bad_cols] = 0.0
        if self._bad_rows:
            ac[self._bad_rows, :] = 0.0
        if self.ac_smooth > 0:
            ac = ndimage.gaussian_filter(ac, self.ac_smooth, mode="nearest")
        # Scale from the cycle's own amplitude (max |A| over phase), so the
        # clim stays put through a beat. As background averages out, the 80th
        # percentile drops toward the fingers and they fill more of the ramp.
        amp = np.max(np.abs(self._bta_cycle), axis=0)
        pool = amp[np.isfinite(amp) & (amp > 0)]
        if pool.size:
            hi = float(np.percentile(pool, 80))
        else:
            _lo, hi = symmetric_color_limits(ac)
        if not moving and hi > 0:
            self._ac_bound = hi if self._ac_bound is None else (
                (1.0 - VMAX_EMA) * self._ac_bound + VMAX_EMA * hi
            )
        bound = max(float(self._ac_bound or hi), 1e-6)
        self._ac_im.set_data(ac)
        self._ac_im.set_clim(-bound, bound)
        self._ac_im.set_alpha(0.3 if moving else 1.0)
        self._motion_banner.set_visible(moving)

    def _score_wait_text(self) -> str:
        have = 0.0
        if self._cap_t:
            have = min(self._cap_t[-1] - self._cap_t[0], self.window_s)
        need = self.window_s
        if self._score_note:
            return f"Waiting for CPG score\n{self._score_note}"
        if not self.streaming:
            return "Waiting for data\nStart Streaming to fill this map"
        if not self._ppg_ok:
            return f"Waiting for CPG score\n{self._ppg_msg}"
        return (
            f"Waiting for data\n"
            f"buffering cap+PPG  {have:.0f}/{need:.0f}s"
        )

    def _draw_score(self):
        waiting = self._score is None
        self._signed_wait.set_visible(waiting)
        if waiting:
            self._signed_wait.set_text(self._score_wait_text())
            return
        signed = self._score["signed"]

        if self.signed_color_max and self.signed_color_max > 0:
            self._signed_bound = self.signed_color_max
        else:
            _lo, hi = symmetric_color_limits(signed)
            self._signed_bound = hi if self._signed_bound is None else (
                (1.0 - VMAX_EMA) * self._signed_bound + VMAX_EMA * hi
            )
        bound = max(self._signed_bound, 1e-6)
        self._signed_im.set_data(signed)
        self._signed_im.set_clim(-bound, bound)


    def _score_age(self) -> float:
        if self._score is None or not self._cap_t:
            return float("nan")
        return max(self._cap_t[-1] - self._score["t_end"], 0.0)

    def _update_titles(self, cap_stale, motion_idx, moving):
        cap_rate = _format_rate_hz(self._cap_t)
        self._raw_title.set_text(f"Raw capacitance Δ (latest) — {cap_rate}")

        # "HELD" must mean the map is frozen because the newest window could not
        # be scored -- not merely that the streams are a second behind, which is
        # always true and would leave the label on permanently.
        held = ""
        age = self._score_age()
        if self._score_note and self._score is not None:
            held = f"  ·  HELD {age:.0f}s"
        elif np.isfinite(age) and age > SCORE_STALE_WARN_S:
            held = f"  ·  {age:.0f}s behind"
        gate_bit = {"none": "ungated", "soft": f"soft |z| {SOFT_Z_LO:.1f}–{SOFT_Z_HI:.1f}",
                    "hard": f"hard |z| ≥ {self.z_gate:.1f}"}[self.gate]
        ref_name = "MAX30101" if self.serial_ppg_tailer is not None else "cam PPG"
        if self._score is None:
            self._signed_title.set_text(f"Signed CPG vs {ref_name} — waiting for data")
        else:
            self._signed_title.set_text(f"Signed CPG vs {ref_name} ({gate_bit}){held}")
        beats = self._bta_n
        if self._bta_cycle is None or beats < AC_BTA_MIN_BEATS:
            self._ac_title.set_text(
                f"AC map — averaging vs {ref_name}  ·  {beats}/{AC_BTA_MIN_BEATS} beats"
            )
        else:
            self._ac_title.set_text(
                f"AC map — beat average vs {ref_name}  ·  {beats} beat(s)  ·  0 ± A"
            )

        stale_flag = ""
        if cap_stale:
            n_stale = self._cap_stale_streak + 1
            stale_flag = f"⚠ CAP STALE — {n_stale} identical frames (proc cache not refreshing?)"
            self._cap_stale_banner.set_text(f"⚠ CAP STALE ×{n_stale}")
        self._cap_stale_banner.set_visible(cap_stale)
        self._ppg_banner.set_visible(not self._ppg_ok)
        if not self._ppg_ok:
            self._ppg_banner.set_text(f"⚠ PPG {self._ppg_msg}")
        ppg_flag = "" if self._ppg_ok else f"⚠ PPG {self._ppg_msg}"

        if not self.streaming:
            self._suptitle.set_text(
                "Idle — click Start Streaming to preview, then Start Recording to keep it"
            )
            return
        motion_str = f"x{motion_idx:.1f}" if motion_idx < 100 else "x99+"
        warnings = [w for w in (stale_flag, ppg_flag) if w]
        if self._score_note:
            warnings.insert(0, f"⚠ {self._score_note}")
        # Warnings go on their own line. Inlined, five of them overflow the
        # figure and the first characters of the actual state scroll off.
        warn_line = ("\n" + "  |  ".join(warnings)) if warnings else ""
        if self._score is None:
            fill = 0.0
            if self._cap_t:
                fill = min(1.0, (self._cap_t[-1] - self._cap_t[0]) / self.window_s)
            self._suptitle.set_text(
                f"Warming up… buffering cap+PPG "
                f"({fill * self.window_s:.0f}/{self.window_s:.0f}s, "
                f"{len(self._cap_t)} frames)  |  motion {motion_str}"
                f"  |  {self.run_dir.name}{warn_line}"
            )
            return

        score = self._score
        suppressed = ""
        if score["bad_cols"] or score["bad_rows"]:
            suppressed = f"  |  suppressed c{score['bad_cols']} r{score['bad_rows']}"
        self._suptitle.set_text(
            f"Live CPG monitor — HR {score['hr_bpm']:.0f} bpm  |  "
            f"lag {score['lag_s'] * 1000:+.0f} ms  |  "
            f"{score['analysed_s']:.0f}s clean in {score['n_runs']} run(s) "
            f"({score['motion_frac'] * 100:.0f}% rejected)  |  "
            f"{score['n_sig']} sig px, {score['n_moving']} vetoed  |  "
            f"motion {motion_str}  |  score {score['compute_ms']:.0f} ms"
            f"{suppressed}  |  {self.run_dir.name}{warn_line}"
        )

    def _draw_regions(self):
        """Square finger/palm boxes with the same names as the camera monitor."""
        from matplotlib.patches import Rectangle

        patches = self.finger_patches or []
        signature = tuple(
            (p.name, p.kind, p.y_min, p.y_max, p.x_min, p.x_max) for p in patches
        )
        if signature == self._overlay_signature:
            return
        self._overlay_signature = signature
        for artist in self._overlay_artists:
            _safe_remove(artist)
        self._overlay_artists = []
        for patch in patches:
            color = self.patch_colors.get(patch.name, "C0")
            width = patch.x_max - patch.x_min
            height = patch.y_max - patch.y_min
            for ax in self._map_axes:
                rect = Rectangle(
                    (patch.x_min - 0.5, patch.y_min - 0.5),
                    width,
                    height,
                    linewidth=1.8,
                    edgecolor=color,
                    facecolor="none",
                    linestyle="-",
                    zorder=11,
                )
                ax.add_patch(rect)
                self._overlay_artists.append(rect)
                label = ax.text(
                    (patch.x_min + patch.x_max) / 2,
                    patch.y_min - 0.8,
                    patch.name,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=color,
                    fontweight="bold",
                    zorder=12,
                    clip_on=False,
                )
                self._overlay_artists.append(label)

    def _processed_trace(self, times, values, latest_t):
        """Same resample + 0.5 Hz high-pass the camera monitor streams."""
        if not times or len(times) != len(values):
            return None
        return process_cpg_history(
            list(times),
            list(values),
            band=None,
            hp_cutoff_hz=PPG_HP_CUTOFF_HZ,
            window_s=SIGNAL_WINDOW_S,
            end_t=latest_t,
            t_min=0.0,
        )

    def _update_strip(self):
        """Stacked lanes matching ``oneplus_camera_ppg_monitor``: PPG refs + fingers."""
        hr = self._hr_bpm if np.isfinite(self._hr_bpm) else self._estimate_live_hr()
        hr_bit = f"{hr:.0f} bpm" if np.isfinite(hr) else "— bpm"
        cam_x, cam_y = self._tailer_xy(self.ppg_tailer)
        ser_x, ser_y = self._tailer_xy(self.serial_ppg_tailer)
        ref_name = "MAX30101" if self.serial_ppg_tailer is not None else "cam PPG"
        dc_bits = []
        if ser_y is not None and len(ser_y) >= 8:
            dc_bits.append(f"MAX30101 DC {float(np.mean(ser_y[-64:])):.0f}")
        if cam_y is not None and len(cam_y) >= 8:
            dc_bits.append(f"cam DC {float(np.mean(cam_y[-64:])):.0f}/255")
        title = (
            f"Live signals — last {SIGNAL_WINDOW_S:.0f}s  ·  {hr_bit}  ·  "
            f"CPG vs {ref_name}  ·  "
            f"MAX30101 {_format_rate_hz(ser_x or [])}  ·  "
            f"cam {_format_rate_hz(cam_x or [])}"
        )
        if dc_bits:
            title += "  ·  " + "  ·  ".join(dc_bits)
        if not self._ppg_ok:
            title += f"  ·  {self._ppg_msg}"
        self._ppg_title.set_color("black" if self._ppg_ok else "#d32f2f")
        self._ppg_title.set_text(title)
        self._update_quality_banner()

        latest_t = self._cap_t[-1] if self._cap_t else None
        for xs in (cam_x, ser_x):
            if xs is not None:
                latest_t = max(latest_t or 0.0, float(xs[-1]))
        if latest_t is None:
            return
        t_lo = max(0.0, latest_t - SIGNAL_WINDOW_S)

        finger_patches = [
            patch for patch in (self.finger_patches or []) if not patch.is_palm
        ]
        finger_data: list[tuple[FingerPatch, np.ndarray, np.ndarray]] = []
        for patch in finger_patches:
            result = self._processed_trace(
                self._cpg_times, self._cpg_raw.get(patch.name, []), latest_t
            )
            if result is None:
                continue
            t_uniform, ac, _hr = result
            finger_data.append((patch, t_uniform, ac))

        recent_finger = []
        for _patch, t_uniform, ac in finger_data:
            recent = ac[t_uniform >= latest_t - TRACE_SCALE_WINDOW_S]
            recent = recent[np.isfinite(recent)]
            if recent.size:
                recent_finger.append(recent)
        cpg_scale = (
            max(float(np.max(np.abs(np.concatenate(recent_finger)))), 1e-9)
            if recent_finger else 1e-9
        )

        ref_data: list[tuple[str, np.ndarray, np.ndarray, str]] = []
        if cam_x is not None:
            result = self._processed_trace(cam_x, cam_y, latest_t)
            if result is not None:
                ref_data.append((self.ppg_label, result[0], result[1], "#E65100"))
        if ser_x is not None:
            result = self._processed_trace(ser_x, ser_y, latest_t)
            if result is not None:
                ref_data.append((self.serial_ppg_label, result[0], result[1], PPG_COLOR))

        # Same stacking as the camera monitor: camera PPG at the bottom, MAX30101
        # above it, fingers above that in detection order (thumb at the top).
        step = trace_lane_step()
        plotted = []
        if self.ppg_tailer is not None:
            plotted.append((self.ppg_label, "#E65100"))
        if self.serial_ppg_tailer is not None:
            plotted.append((self.serial_ppg_label, PPG_COLOR))
        plotted.extend(
            (patch.name, self.patch_colors.get(patch.name, "C0"))
            for patch in reversed(finger_patches)
        )
        n_lanes = max(1, len(plotted))
        signature = tuple(name for name, _color in plotted)
        if signature != self._lane_signature:
            self._lane_signature = signature
            for artist in self._lane_artists:
                _safe_remove(artist)
            self._lane_artists = []
            self._lane_lines = {}
            self._lane_scale_text = {}
            self._lane_centers = {}
            for index, (name, color) in enumerate(plotted):
                center = TRACE_LANE_HALF_H + index * step
                self._lane_centers[name] = center
                (line,) = self._ax_ppg.plot([], [], color=color, lw=1.4)
                self._lane_lines[name] = line
                self._lane_artists.append(line)
                tag = self._ax_ppg.text(
                    0.988, center, "", transform=self._lane_transform,
                    ha="right", va="center", fontsize=10, fontweight="bold",
                    zorder=14, visible=False,
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "white",
                        "alpha": 0.85,
                    },
                )
                self._lane_artists.append(tag)
                self._lane_scale_text[name] = tag
            self._ax_ppg.set_ylim(0.0, n_lanes * step + TRACE_LANE_GAP * 0.5)
            centers = [self._lane_centers[name] for name, _color in plotted]
            self._ax_ppg.set_yticks(centers)
            self._ax_ppg.set_yticklabels([name for name, _color in plotted], fontsize=8)
            for tick, (_name, color) in zip(self._ax_ppg.get_yticklabels(), plotted):
                tick.set_color(color)
                tick.set_fontweight("bold")

        def _set_lane(name, t_uniform, ac, *, shared_scale=None):
            line = self._lane_lines.get(name)
            if line is None:
                return 0.0
            center = self._lane_centers.get(name, TRACE_LANE_HALF_H)
            recent = ac[t_uniform >= latest_t - TRACE_SCALE_WINDOW_S]
            finite = recent[np.isfinite(recent)]
            scale = (
                shared_scale
                if shared_scale is not None
                else (max(float(np.max(np.abs(finite))), 1e-9) if finite.size else 1e-9)
            )
            line.set_data(
                t_uniform,
                center + np.clip(ac / scale, -1.0, 1.0) * TRACE_LANE_HALF_H,
            )
            return scale

        for name, t_uniform, ac, _color in ref_data:
            _set_lane(name, t_uniform, ac)
            tag = self._lane_scale_text.get(name)
            if tag is not None:
                tag.set_visible(False)
        for patch, t_uniform, ac in finger_data:
            _set_lane(patch.name, t_uniform, ac, shared_scale=cpg_scale)
            tag = self._lane_scale_text.get(patch.name)
            if tag is None:
                continue
            row = self._quality_regions.get(patch.name)
            if row is None:
                tag.set_visible(False)
                continue
            color = SCORE_COLORS.get(str(row["quality_label"]), "#444444")
            tag.set_text(f"{float(row['quality_score']):.0f}")
            tag.set_color(color)
            bbox = tag.get_bbox_patch()
            if bbox is not None:
                bbox.set_edgecolor(color)
            tag.set_visible(True)
        self._ax_ppg.set_xlim(t_lo, max(latest_t, t_lo + 1.0))

    def _update_quality_banner(self):
        """Same large LIVE QUALITY chip as the camera monitor."""
        quality = self._quality
        if not quality:
            self._quality_banner.set_text(
                f"LIVE QUALITY — waiting for {LIVE_WINDOW_S:.0f} s of signal"
            )
            self._quality_banner.get_bbox_patch().set_facecolor("#607d8b")
            return
        label = str(quality["overall_label"])
        self._quality_banner.set_text(
            f"LIVE QUALITY {float(quality['overall_score']):.0f}  ·  "
            f"motion {float(quality['mean_motion_percent']):.0f}%"
        )
        self._quality_banner.get_bbox_patch().set_facecolor(
            SCORE_COLORS.get(label, "#607d8b")
        )

    # --- setup / run ------------------------------------------------------- #
    def build_figure(self):
        """Lay out the four maps, the reference strip and the label controls."""
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
        import matplotlib.transforms as mtransforms
        from matplotlib.gridspec import GridSpec

        fig = plt.figure(figsize=(17.0, 10.0))
        spec = GridSpec(
            3, 2, width_ratios=[1.0, 1.55], height_ratios=[1, 1, 1],
            hspace=0.32, wspace=0.16,
            left=0.045, right=0.97, top=0.90, bottom=0.12,
        )
        self._ax_raw = fig.add_subplot(spec[0, 0])
        self._ax_signed = fig.add_subplot(spec[1, 0])
        self._ax_ac = fig.add_subplot(spec[2, 0])
        self._ax_ppg = fig.add_subplot(spec[:, 1])
        self._map_axes = (self._ax_raw, self._ax_signed, self._ax_ac)
        self._suptitle = fig.suptitle(f"Live CPG monitor — {self.run_dir.name}",
                                      fontsize=10, linespacing=1.6)

        blank = np.zeros((ROWS, COLS))

        # 1. Raw capacitance Δ (project's red-white-green-blue diverging map).
        self._raw_im = self._ax_raw.imshow(
            blank, cmap=build_rwgb_colormap(), origin="upper", aspect="equal",
            interpolation="nearest",
            norm=mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1),
        )
        self._raw_title = self._ax_raw.set_title("Raw capacitance Δ (latest)", fontsize=10)
        self._cap_stale_banner = self._ax_raw.text(
            0.5, 0.5, "⚠ CAP STALE", transform=self._ax_raw.transAxes,
            ha="center", va="center", fontsize=11, color="white", fontweight="bold",
            zorder=20, visible=False,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#e65100", alpha=0.88, edgecolor="white"),
        )
        fig.colorbar(self._raw_im, ax=self._ax_raw, fraction=0.046, pad=0.03).set_label(
            "Δ vs baseline (controller units)", fontsize=8
        )

        # 2. Signed CPG score.
        self._signed_im = self._ax_signed.imshow(
            blank, cmap="RdBu_r", origin="upper", aspect="equal",
            interpolation="nearest", vmin=-1, vmax=1,
        )
        self._signed_title = self._ax_signed.set_title("Signed CPG", fontsize=10)
        fig.colorbar(self._signed_im, ax=self._ax_signed, fraction=0.046, pad=0.03).set_label(
            "CPG pulse amplitude (p-p units)", fontsize=8
        )
        self._signed_wait = self._ax_signed.text(
            0.5, 0.5, "Waiting for data", transform=self._ax_signed.transAxes,
            ha="center", va="center", fontsize=11, color="white", fontweight="bold",
            zorder=19, linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#546e7a", alpha=0.9, edgecolor="white"),
        )
        self._ppg_banner = self._ax_signed.text(
            0.5, 0.12, "⚠ PPG", transform=self._ax_signed.transAxes,
            ha="center", va="center", fontsize=10, color="white", fontweight="bold",
            zorder=20, visible=False,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#d32f2f", alpha=0.85, edgecolor="white"),
        )

        # 3. AC map: signed CPG × live PPG (0 ± A, same ramp as kamshilin_bta.gif).
        self._ac_im = self._ax_ac.imshow(
            blank, cmap="RdBu_r", origin="upper", aspect="equal",
            interpolation="nearest", vmin=-1, vmax=1,
        )
        self._ac_title = self._ax_ac.set_title("AC map — CPG average × PPG (0 ± A)", fontsize=10)
        fig.colorbar(self._ac_im, ax=self._ax_ac, fraction=0.046, pad=0.03).set_label(
            "CPG × PPG (0 ± A)", fontsize=8
        )
        self._ac_wait = self._ax_ac.text(
            0.5, 0.5, "Waiting for data", transform=self._ax_ac.transAxes,
            ha="center", va="center", fontsize=11, color="white", fontweight="bold",
            zorder=19, linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#546e7a", alpha=0.9, edgecolor="white"),
        )
        self._motion_banner = self._ax_ac.text(
            0.5, 0.5, "⚠ MOTION", transform=self._ax_ac.transAxes,
            ha="center", va="center", fontsize=14, color="white", fontweight="bold",
            zorder=20, visible=False,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#d32f2f", alpha=0.85, edgecolor="white"),
        )

        for ax in self._map_axes:
            ax.tick_params(labelsize=7)
            ax.set_ylabel(f"Y ({ROWS})", fontsize=7)
        self._ax_raw.set_xlabel("")
        self._ax_signed.set_xlabel("")
        self._ax_ac.set_xlabel(f"X channel ({COLS} cols)", fontsize=8)

        # Live signal panel: stacked AC lanes, filled in by _update_strip.
        self._ppg_title = self._ax_ppg.set_title(
            "Live signals", fontsize=9, loc="left", pad=14
        )
        self._ax_ppg.set_xlabel("Elapsed seconds (t_s)")
        self._ax_ppg.grid(alpha=0.25, axis="x")
        self._ax_ppg.tick_params(labelsize=7)
        # Lane labels sit in (axes-x, data-y): pinned to the left/right edges
        # whatever the time axis is showing, but riding with their own lane.
        self._lane_transform = mtransforms.blended_transform_factory(
            self._ax_ppg.transAxes, self._ax_ppg.transData
        )
        self._quality_banner = self._ax_ppg.text(
            0.01, 0.995, f"LIVE QUALITY — waiting for {LIVE_WINDOW_S:.0f} s of signal",
            transform=self._ax_ppg.transAxes, ha="left", va="top",
            fontsize=9, fontweight="bold", color="white", zorder=15,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "#607d8b",
                "edgecolor": "none",
                "alpha": 0.9,
            },
        )

        widgets = self._build_controls(fig)

        def on_close(_evt):
            self.stop_event.set()
            self._worker.stop()

        fig.canvas.mpl_connect("close_event", on_close)
        # Keep the widgets alive: matplotlib only holds weak references to them.
        self._widgets = widgets
        self._fig = fig
        return fig

    def _build_controls(self, fig):
        """Streaming / recording / calibrate buttons and the label box.

        Same two-stage flow as ``oneplus_camera_ppg_monitor``: stream first into
        a throwaway preview so the hand can be placed and the camera exposure
        calibrated while watching the real maps, and only then record. Nothing
        before Start Recording is kept, so a session does not open with 30 s of
        someone shuffling their hand into place.
        """
        from matplotlib.widgets import Button, TextBox

        widgets = []
        row_y, row_h = 0.035, 0.042

        def add_button(x, width, text, handler, *, active=True):
            ax = fig.add_axes([x, row_y, width, row_h])
            ax.set_navigate(False)
            button = Button(ax, text)
            button.label.set_fontsize(9)
            button.on_clicked(handler)
            button.set_active(active)
            widgets.append(button)
            return button

        if self.start_streaming_callback is not None:
            self._stream_button = add_button(0.045, 0.115, "Start Streaming",
                                             self._toggle_streaming)
            self._record_button = add_button(0.168, 0.115, "Start Recording",
                                             self._toggle_recording, active=False)
        if self.calibrate_ae_callback is not None:
            widgets.append(add_button(0.291, 0.105, "Calibrate AE",
                                      self._on_calibrate))

        box_ax = fig.add_axes([0.47, row_y, 0.33, row_h])
        box_ax.set_navigate(False)
        label_box = TextBox(box_ax, "Label: ", initial="")
        label_box.label.set_fontsize(9)

        def add_label(_evt=None):
            self.label_panel.add(self.cap_tailer.elapsed_s, label_box.text)
            label_box.set_val("")

        label_box.on_submit(add_label)
        widgets.append(label_box)
        widgets.append(add_button(0.815, 0.1, "Add Label", add_label))
        self._state_text = fig.text(
            0.045, row_y + row_h + 0.012, "", fontsize=9, fontweight="bold",
            color="#607d8b", va="bottom",
        )
        self._refresh_state_text()
        return widgets

    # --- streaming / recording state --------------------------------------- #
    def _refresh_state_text(self):
        if self.recording:
            self._state_text.set_text("● RECORDING")
            self._state_text.set_color("#c62828")
        elif self.streaming:
            self._state_text.set_text("○ streaming (preview — nothing saved yet)")
            self._state_text.set_color("#2e7d32")
        else:
            self._state_text.set_text("idle — click Start Streaming")
            self._state_text.set_color("#607d8b")

    def _toggle_streaming(self, _evt=None):
        import matplotlib.pyplot as plt

        if self.recording:
            return
        if self.streaming:
            if self.stop_streaming_callback is not None:
                self.stop_streaming_callback()
            self.streaming = False
            plt.close(self._fig)
            return
        if self._begin_streaming() is False:
            return

    def _begin_streaming(self) -> bool:
        if self.streaming:
            return True
        if self.start_streaming_callback is None:
            self.streaming = True
            return True
        if self.start_streaming_callback() is False:
            return False
        self.streaming = True
        self.finger_detection_locked = False
        self._reset_bta()
        if self._stream_button is not None:
            self._stream_button.label.set_text("Stop Streaming")
        if self._record_button is not None:
            self._record_button.set_active(True)
        self._refresh_state_text()
        return True

    def _toggle_recording(self, _evt=None):
        import matplotlib.pyplot as plt

        if not self.streaming:
            return
        if self.recording:
            if self.stop_recording_callback is not None:
                self.stop_recording_callback()
            self.recording = False
            self.streaming = False
            self._refresh_state_text()
            plt.close(self._fig)
            return
        self._begin_recording()

    def _begin_recording(self, *, require_patches: bool = False) -> bool:
        if not self.streaming or self.recording:
            return bool(self.recording)
        if require_patches and not self.finger_patches:
            return False
        self.finger_detection_locked = True
        if self.start_recording_callback is None:
            self.recording = True
            self._refresh_state_text()
            return True
        if self.start_recording_callback() is False:
            self.finger_detection_locked = False
            return False
        self.recording = True
        if self._stream_button is not None:
            self._stream_button.set_active(False)
            self._stream_button.label.set_text("Streaming")
        if self._record_button is not None:
            self._record_button.label.set_text("Stop Recording")
        self._refresh_state_text()
        return True

    def _on_calibrate(self, _evt=None):
        if self.calibrate_ae_callback is not None:
            self.calibrate_ae_callback()

    def show(self):
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        fig = self.build_figure()
        self._worker.start()
        self._anim = FuncAnimation(
            fig, self._update, interval=self.ui_refresh_ms, blit=False,
            cache_frame_data=False,
        )
        self._arm_auto(fig)
        print("Recording… close the viewer window to stop.")
        plt.show()
        self._worker.stop()

    def _arm_auto(self, fig) -> None:
        """Same --auto clock as the camera monitor: stream now, AE, then Record."""
        if self.auto_calibrate_s is None and self.auto_record_s is None:
            return
        auto_t0 = time.monotonic()
        if self._begin_streaming() is False:
            print("Auto: failed to start streaming.")
            return
        auto_calibrated = [self.auto_calibrate_s is None]
        auto_recorded = [self.auto_record_s is None]
        auto_calibrate_warned = [False]

        def auto_tick() -> None:
            if self.stop_event.is_set():
                timer.stop()
                return
            elapsed = time.monotonic() - auto_t0
            if (
                self.auto_calibrate_s is not None
                and not auto_calibrated[0]
                and elapsed + 1e-6 >= self.auto_calibrate_s
            ):
                if self.calibrate_ae_callback is None:
                    auto_calibrated[0] = True
                elif self.calibrate_ae_callback():
                    auto_calibrated[0] = True
                elif not auto_calibrate_warned[0]:
                    print("Auto: camera stream not ready — retrying AE calibration.")
                    auto_calibrate_warned[0] = True
            if (
                self.auto_record_s is not None
                and not auto_recorded[0]
                and elapsed + 1e-6 >= self.auto_record_s
            ):
                self._begin_recording(require_patches=False)
                auto_recorded[0] = True
            if auto_calibrated[0] and auto_recorded[0]:
                timer.stop()

        timer = fig.canvas.new_timer(interval=200)
        timer.add_callback(auto_tick)
        self._auto_timer = timer
        timer.start()


def _safe_remove(artist):
    try:
        artist.remove()
    except (ValueError, AttributeError):
        # Older matplotlib QuadContourSet: remove member collections.
        for coll in getattr(artist, "collections", []):
            try:
                coll.remove()
            except ValueError:
                pass


# --------------------------------------------------------------------------- #
# CLI / main — data path identical to oneplus_camera_ppg_monitor
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = cam.build_parser()
    parser.description = __doc__
    grp = parser.add_argument_group("live CPG score")
    grp.add_argument("--window-s", type=float, default=WINDOW_S,
                     help=f"rolling analysis window seconds (default {WINDOW_S})")
    grp.add_argument("--min-window-s", type=float, default=MIN_WINDOW_S,
                     help=f"minimum cap+PPG overlap before scoring (default {MIN_WINDOW_S})")
    grp.add_argument("--fs-analysis", type=float, default=FS_ANALYSIS,
                     help=f"uniform resample rate for the analysis (default {FS_ANALYSIS})")
    # NOT --edge-trim-s: the recording parser already owns that name for the
    # seconds dropped from each end of the saved file after Stop Recording.
    grp.add_argument("--run-edge-trim-s", type=float, default=EDGE_TRIM_S,
                     help=f"filter-transient trim at each end of a clean analysis run "
                          f"(default {EDGE_TRIM_S})")
    grp.add_argument("--min-run-s", type=float, default=MIN_RUN_S,
                     help=f"shortest post-trim clean run that can be scored "
                          f"(default {MIN_RUN_S})")
    grp.add_argument("--surrogates", type=int, default=N_SURROGATES,
                     help=f"circular-shift surrogates per pixel (default {N_SURROGATES})")
    grp.add_argument("--gate", choices=("none", "soft", "hard"), default=SCORE_GATE,
                     help=f"'none' (default, as offline) is the raw projection with "
                          f"nothing suppressed; 'soft' ramps amplitude in over |z| "
                          f"{SOFT_Z_LO:.1f}-{SOFT_Z_HI:.1f} so confidence reads as "
                          f"brightness, which is the cleaner picture but leaves a short "
                          f"window's map nearly empty; 'hard' zeroes every pixel below "
                          f"--z-gate")
    grp.add_argument("--z-gate", type=float, default=MIN_ABS_Z,
                     help=f"|z| against a pixel's own surrogate null (default {MIN_ABS_Z})")
    grp.add_argument("--keep-isolated", action="store_true",
                     help="keep significant pixels with no significant neighbour")
    grp.add_argument("--broadband-veto", type=float, default=BROADBAND_VETO_X,
                     help=f"veto a pixel whose off-peak band power exceeds this multiple "
                          f"of the quiet background (default {BROADBAND_VETO_X}; 0 disables)")
    grp.add_argument("--lag-s", type=float, default=None,
                     help="force the cap->PPG lag in seconds instead of estimating it")

    ui = parser.add_argument_group("live viewer")
    ui.add_argument("--refresh-ms", type=int, default=SCORE_REFRESH_MS,
                    help=f"score recompute cadence in ms (default {SCORE_REFRESH_MS})")
    ui.add_argument("--ui-refresh-ms", type=int, default=UI_REFRESH_MS,
                    help=f"AC map / trace redraw cadence in ms (default {UI_REFRESH_MS}; the "
                         f"achieved rate is bound by matplotlib's redraw, not by the analysis)")
    ui.add_argument("--ac-pedestal", type=float, default=AC_PEDESTAL_RATIO,
                    help="ignored: the AC map is drawn as 0 ± A (kept for old command lines)")
    ui.add_argument("--ac-smooth", type=float, default=AC_SMOOTH_SIGMA,
                    help=f"Gaussian blur (px) on the AC map (default {AC_SMOOTH_SIGMA}; "
                         f"0 disables)")
    ui.add_argument("--ac-dc-min", type=float, default=AC_DC_MIN,
                    help=f"fade the AC map out below this live |Δ|, hiding the untouched "
                         f"background (default {AC_DC_MIN} = show everything)")
    ui.add_argument("--no-common-mode", action="store_true",
                    help="do not subtract the far-field median from the AC map")
    ui.add_argument("--signed-color-max", type=float, default=None,
                    help="fix the signed-map colour bound (default: auto, EMA-smoothed)")
    ui.add_argument("--raw-color-max", type=float, default=None,
                    help="fix the raw Δ colour bound (default: auto)")
    ui.add_argument("--no-bad-line-detect", action="store_true",
                    help="disable auto-suppression of glitchy sense columns/rows")
    ui.add_argument("--mask-cols", default="",
                    help="comma-separated column indices to always blank")
    ui.add_argument("--mask-rows", default="",
                    help="comma-separated row indices to always blank")
    ui.add_argument("--no-motion-detect", action="store_true",
                    help="disable live motion rejection entirely (stale frames still go)")
    ui.add_argument("--motion-ratio", type=float, default=MOTION_RATIO,
                    help=f"fast frame-diff ratio that raises the banner "
                         f"(default {MOTION_RATIO})")
    ui.add_argument("--motion-scale", type=float, default=1.0,
                    help="multiply every windowed motion seed/grow threshold; >1 rejects "
                         "only stronger disturbances (default 1.0)")
    return parser


def _parse_int_list(text):
    return [int(x) for x in text.replace(" ", "").split(",") if x != ""]


def _build_viewer(*, run_dir, cap_tailer, ppg_tailer, stop_event, label_panel,
                  parsed, callbacks, serial_ppg_tailer=None, finger_patch_size=FINGER_PATCH_SIZE):
    return PerfusionLiveViewer(
        run_dir=run_dir,
        cap_tailer=cap_tailer,
        ppg_tailer=ppg_tailer,
        serial_ppg_tailer=serial_ppg_tailer,
        finger_patch_size=finger_patch_size,
        ppg_label="cam PPG",
        serial_ppg_label="MAX30101",
        stop_event=stop_event,
        label_panel=label_panel,
        window_s=parsed.window_s,
        min_window_s=parsed.min_window_s,
        fs=parsed.fs_analysis,
        refresh_ms=parsed.refresh_ms,
        ui_refresh_ms=parsed.ui_refresh_ms,
        edge_trim_s=parsed.run_edge_trim_s,
        min_run_s=parsed.min_run_s,
        surrogates=parsed.surrogates,
        gate=parsed.gate,
        z_gate=parsed.z_gate,
        keep_isolated=parsed.keep_isolated,
        broadband_veto=parsed.broadband_veto,
        lag_s=parsed.lag_s,
        signed_color_max=parsed.signed_color_max,
        raw_color_max=parsed.raw_color_max,
        ac_pedestal=parsed.ac_pedestal,
        ac_smooth=parsed.ac_smooth,
        ac_dc_min=parsed.ac_dc_min,
        common_mode=not parsed.no_common_mode,
        mask_cols=_parse_int_list(parsed.mask_cols),
        mask_rows=_parse_int_list(parsed.mask_rows),
        detect_bad_lines=not parsed.no_bad_line_detect,
        motion_detect=not parsed.no_motion_detect,
        motion_ratio=parsed.motion_ratio,
        motion_threshold_scale=parsed.motion_scale,
        auto_calibrate_s=cam.AUTO_CALIBRATE_S if parsed.auto else None,
        auto_record_s=cam.AUTO_RECORD_S if parsed.auto else None,
        **callbacks,
    )


def run_interactive(*, adb, args, parsed, host_port, roi, screen_off,
                    serial_ppg_port: str = "") -> int:
    """Preview into a throwaway directory; keep only what follows Record.

    Deliberately the same two-stage flow, and the same commit path, as
    ``oneplus_camera_ppg_monitor.run_interactive`` -- the preview is where the
    hand gets placed and the camera exposure calibrated, and this viewer is
    exactly the display you want for that, since the maps and the live score
    are what tell you the placement is good. ``commit_preview_recording`` is
    reused verbatim so a session recorded here is byte-for-byte the same shape
    as one recorded there.
    """
    preview = tempfile.TemporaryDirectory(prefix="oneplus_perfusion_preview_")
    preview_dir = Path(preview.name)
    stop_event = threading.Event()
    camera_control = cam.CameraStreamControl()
    label_panel = opm.ActivityLabelPanel(preview_dir)
    threads: list[threading.Thread] = []
    result: dict[str, int] = {}
    state: dict[str, object] = {
        "streaming": False, "recording": False, "session_t0": 0.0,
        "device_anchor": None, "offset_s": 0.0, "stop_s": None, "run_dir": None,
        "locked_patches": [],
    }

    def start_streaming() -> bool:
        if state["streaming"]:
            return True
        session_t0 = time.monotonic()
        device_anchor = cam.get_device_epoch_anchor(adb)
        state.update(session_t0=session_t0, device_anchor=device_anchor, streaming=True)

        camera_thread = threading.Thread(
            target=cam.record_ppg_camera,
            args=(preview_dir, stop_event, session_t0, adb),
            kwargs={
                "host_port": host_port, "device_port": host_port, "roi": roi,
                "device_epoch_anchor_ms": device_anchor, "screen_off": screen_off,
                "stream_control": camera_control,
            },
            daemon=True,
        )
        camera_thread.start()
        threads.append(camera_thread)

        if serial_ppg_port:
            serial_settings = opm.Settings(
                **{
                    **args.__dict__,
                    "ppg_enabled": True,
                    "ppg_port": serial_ppg_port,
                    "ppg_baud": cam.SERIAL_PPG_BAUD,
                    "ppg_auto_kill_port_owner": opm.PPG_AUTO_KILL_PORT_OWNER,
                }
            )
            serial_thread = threading.Thread(
                target=opm.record_ppg_green,
                args=(preview_dir, serial_settings, stop_event, session_t0),
                kwargs={
                    "csv_name": cam.SERIAL_PPG_CSV_NAME,
                    "summary_name": cam.SERIAL_PPG_SUMMARY_NAME,
                },
                daemon=True,
            )
            serial_thread.start()
            threads.append(serial_thread)

        def cap_worker() -> None:
            result["status"] = opm.record_capacitance(
                adb, preview_dir, args, stop_event, session_t0, device_anchor
            )

        cap_thread = threading.Thread(target=cap_worker, daemon=True)
        cap_thread.start()
        threads.append(cap_thread)
        print("Preview streaming — place the hand, then Calibrate AE, then Record.")
        return True

    def start_recording() -> bool:
        if state["recording"] or not state["streaming"]:
            return bool(state["recording"])
        offset_s = max(0.0, time.monotonic() - float(state["session_t0"]))
        run_dir = cam.make_run_dir(args.name, output_path=parsed.path,
                                   exact_name=parsed.name)
        cam.write_metadata(
            run_dir, args, adb, roi, screen_off=screen_off,
            serial_ppg_port=serial_ppg_port,
            serial_ppg_enabled=bool(serial_ppg_port),
        )
        metadata_path = run_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["continuous_preview_stream"] = True
        metadata["discarded_preview_duration_s"] = offset_s
        metadata["locked_finger_palm_regions"] = [
            {
                "name": patch.name,
                "kind": patch.kind,
                "y_min": patch.y_min,
                "y_max": patch.y_max,
                "x_min": patch.x_min,
                "x_max": patch.x_max,
                "patch_size": patch.patch_size,
            }
            for patch in (viewer.finger_patches or [])
        ]
        anchor = state["device_anchor"]
        metadata["device_epoch_anchor_ms"] = (
            None if not isinstance(anchor, int)
            else anchor + int(round(offset_s * 1000.0))
        )
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        state.update(
            offset_s=offset_s, stop_s=None, run_dir=run_dir, recording=True,
            locked_patches=list(viewer.finger_patches or []),
        )
        print(
            f"Recording started at preview t={offset_s:.2f}s → {run_dir}; "
            "finger/palm locations locked."
        )
        return True

    def stop_streaming() -> None:
        state["streaming"] = False
        stop_event.set()

    def stop_recording() -> None:
        state["stop_s"] = max(0.0, time.monotonic() - float(state["session_t0"]))
        state.update(recording=False, streaming=False)
        stop_event.set()

    def calibrate_ae() -> bool:
        if camera_control.request_calibration():
            print("Requested camera AE calibration (keep the fingertip on the camera).")
            return True
        print("Camera stream not ready — start streaming and wait for frames.")
        return False

    cap_tailer = opm.CapHeatmapTailer(preview_dir / opm.CAP_CSV_NAME,
                                      args.view_invert_delta)
    ppg_tailer = opm.PpgLogTailer(preview_dir / opm.PPG_CSV_NAME)
    serial_ppg_tailer = (
        opm.PpgLogTailer(preview_dir / cam.SERIAL_PPG_CSV_NAME)
        if serial_ppg_port else None
    )
    viewer = _build_viewer(
        run_dir=preview_dir, cap_tailer=cap_tailer, ppg_tailer=ppg_tailer,
        serial_ppg_tailer=serial_ppg_tailer,
        finger_patch_size=args.finger_patch_size,
        stop_event=stop_event, label_panel=label_panel, parsed=parsed,
        callbacks=dict(
            calibrate_ae_callback=calibrate_ae,
            start_streaming_callback=start_streaming,
            start_recording_callback=start_recording,
            stop_streaming_callback=stop_streaming,
            stop_recording_callback=stop_recording,
        ),
    )
    if parsed.auto:
        print(
            f"Auto mode: stream at t=0; camera AE at {cam.AUTO_CALIBRATE_S:g}s; "
            f"recording at {cam.AUTO_RECORD_S:g}s."
        )
    else:
        print("Viewer ready — click Start Streaming when you are ready.")
    viewer.show()
    stop_event.set()
    for thread in threads:
        thread.join(timeout=15.0)

    run_dir = state["run_dir"]
    if not isinstance(run_dir, Path):
        preview.cleanup()
        print("Preview stopped; no recording was saved.")
        return 0

    offset_s = float(state["offset_s"])
    raw_stop = state["stop_s"]
    stop_s = (
        float(raw_stop) if isinstance(raw_stop, (int, float))
        else max(offset_s, time.monotonic() - float(state["session_t0"]))
    )
    save_start_s, save_stop_s = cam.commit_preview_recording(
        preview_dir, run_dir, offset_s, stop_s, max(0.0, parsed.edge_trim_s)
    )
    label_panel.run_dir = run_dir
    label_panel.labels = [
        (elapsed - save_start_s, text) for elapsed, text in label_panel.labels
        if save_start_s - 1e-6 <= elapsed <= save_stop_s + 1e-6
    ]
    label_panel.save()
    opm.finalize_session_metadata(run_dir, label_panel.labels)
    locked_patches = state["locked_patches"]
    if not isinstance(locked_patches, list) or not cam.save_locked_regions_npz(
        run_dir, locked_patches
    ):
        opm.build_regions_npz(run_dir)

    print("Scoring recording quality…")
    quality_report = None
    quality_error = ""
    try:
        live_source = live_scoring_ppg_source(run_dir)
        quality_report = analyze_recording(
            run_dir,
            ppg_filename=(
                live_source[1]
                if live_source is not None
                else (cam.SERIAL_PPG_CSV_NAME if serial_ppg_port else opm.PPG_CSV_NAME)
            ),
            ppg_column=(
                ppg_value_column(live_source[0]) if live_source is not None else "green"
            ),
        )
        print(format_quality_summary(quality_report))
    except (FileNotFoundError, OSError, ValueError) as exc:
        quality_error = f"Automatic recording quality unavailable: {exc}"
        print(quality_error)
    preview.cleanup()
    print(f"Wrote {run_dir}")
    cam.launch_session_viewer(run_dir)
    show_quality_summary(quality_report, title=run_dir.name, error=quality_error)
    return result.get("status", 0)


def main() -> int:
    if opm.SOURCE not in opm.MATRIX_SOURCES:
        raise SystemExit(f"SOURCE must be one of {', '.join(opm.MATRIX_SOURCES)}")
    if opm.READ_MODE not in ("stream", "poll"):
        raise SystemExit('READ_MODE must be "stream" or "poll"')

    parsed = build_parser().parse_args()
    args = cam.settings_from_cli(parsed)
    host_port = parsed.port
    roi = parsed.roi
    screen_off = parsed.screen_off
    serial_ppg_wanted = cam.SERIAL_PPG_ENABLED and not parsed.no_serial_ppg
    serial_ppg_port = (
        cam.resolve_serial_ppg_port(parsed.serial_ppg_port or cam.SERIAL_PPG_PORT)
        if serial_ppg_wanted
        else ""
    )

    if not args.ppg_enabled:
        raise SystemExit("The CPG score needs the PPG heart-rate reference; do not use --no-ppg.")
    print(
        f"Mode: live CPG score (signed + |CPG|), AC map and signal lanes + "
        f"front-camera PPG (port {host_port}, ROI {roi:.2f}) — "
        "cover the front camera with a fingertip"
    )
    if serial_ppg_wanted and serial_ppg_port:
        print(
            f"Serial MAX30101 PPG ON ({serial_ppg_port} @ {cam.SERIAL_PPG_BAUD} baud) "
            "— CPG maps and quality scores use this as the pulse reference"
        )
    elif serial_ppg_wanted:
        print("Serial MAX30101 PPG: no port found — CPG maps fall back to camera PPG")

    adb_exe = find_adb(args.adb)
    serial = resolve_adb_serial(adb_exe, args.serial or None)
    adb = Adb(adb_exe, serial)

    # Clear any camera activity / port forward left over from a hard-killed
    # previous run; a stale instance holds the camera and the new stream reads
    # nothing (a "stuck" PPG). Best-effort — ignore if there was nothing to clean.
    cam.stop_camera_activity(adb)
    cam.adb_remove_forward(adb, host_port)
    cam.PPG_LEGACY_CHANNEL = PPG_LEGACY_CHANNEL

    return run_interactive(
        adb=adb, args=args, parsed=parsed, host_port=host_port,
        roi=roi, screen_off=screen_off, serial_ppg_port=serial_ppg_port,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
