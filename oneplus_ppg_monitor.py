#!/usr/bin/env python3
"""Log OnePlus Pad touch-controller capacitance and optional PPG green channel.

Capacitance is read from ``/proc/touchpanel/debug_info/`` (Novatek NT36532) via
adb. Root is required. Default source is ``delta`` (~8 Hz in stream mode).

PPG uses the same MAX30101 binary protocol as pixel4_ppg_monitor.py (0xAA sync).
The viewer starts idle: click Start Streaming to preview and detect finger/palm
regions, then Start Recording to lock those regions and retain the selected
interval. The camera signal and camera-dependent pressure coach are not used.
With ``RUN_VIEWER = False``, recording starts immediately and stops on Ctrl+C.
Activity labels are saved to capacitance_labels.csv in the session folder.

Run:
    python3 oneplus_ppg_monitor.py
    python3 oneplus_ppg_monitor.py --no-pixel-stream
    python3 oneplus_ppg_monitor.py --no-ppg

    python3 oneplus_ppg_monitor.py --path user-study --name siqi-1
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import termios
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from oneplus_capacitance import (
    CAP_LOG_DIR,
    COLS,
    DEFAULT_MATRIX_SOURCE,
    MATRIX_SOURCES,
    ROWS,
    Adb,
    CapWideWriter,
    find_adb,
    load_capacitance_session,
)
from finger_live_view import (
    CAP_TRACE_WINDOW_S,
    CPG_EXTRACTION_PATCH_MEAN,
    CPG_EXTRACTION_TOP4_PPG_CORR,
    FINGER_PATCH_SIZE,
    FINGER_PIXEL_STREAM_DELAY_AFTER_DETECT_S,
    FingerPatch,
    FingerPixelStreamWindows,
    STRATEGY_SELECTION_REFRESH_S,
    detect_finger_patches,
    rebuild_top4_history,
    refresh_top4_ppg_corr_selection,
    top4_ppg_corr_sample,
)
from oneplus_cpg_demo import (
    FFT_DISPLAY_BAND_BPM,
    FFT_UPDATE_S,
    FFT_WINDOW_S,
    HR_LO_BPM,
    HR_HI_BPM,
    PPG_COLOR,
    PPG_HP_CUTOFF_HZ,
    SIGNAL_WINDOW_S,
    TRACE_LANE_GAP,
    TRACE_LANE_HALF_H,
    TRACE_SCALE_WINDOW_S,
    compute_psd,
    dominant_hr,
    process_cpg_history,
    trace_lane_step,
    trailing_fft_segment,
)
from maxtouch_caplog_strategies import RESAMPLE_HZ
from activity_labels import (
    draw_label_markers,
    labels_path_for_session,
    load_activity_labels,
    save_activity_labels,
    sync_metadata_labels,
)
from oneplus_contact_metrics import (
    CONTACT_OVERLAY_COLORS,
    ContactMetricsLogger,
    ContactRegionTracker,
    detect_contact_regions,
    format_contact_summary,
)
from oneplus_pressure_guidance import (
    HOLD_QUALITY as HOLD_QUALITY_FRAC,
    PressureGuide,
    RegionPressureGuides,
    estimate_pressure,
    hr_band_amplitude,
    robust_amplitude,
)
from oneplus_monitor import (
    MatrixStream,
    adb_device_ready,
    build_rwgb_colormap,
    read_matrix,
    symmetric_limits,
)
from region_autosave import build_regions_npz
from recording_quality import (
    LIVE_UPDATE_S,
    LIVE_WINDOW_S,
    SCORE_COLORS,
    analyze_recording,
    format_quality_summary,
    overall_quality,
    score_window,
    show_quality_summary,
)

# Edit these defaults before running.
ADB = ""  # empty → system adb from PATH
RUN_NAME = "oneplus_test"
SAMPLE_RATE_HZ = 8.0  # target; delta stream is ~7–8 Hz over adb
SERIAL = ""
SOURCE = DEFAULT_MATRIX_SOURCE  # "delta", "raw", or "baseline"
READ_MODE = "stream"  # "stream" (fast) or "poll" (adb cat per frame)
TOUCH_SAFE_SLEEP_MS = 0
BASELINE_FRAMES = 1  # no-touch frames averaged before delta logging
RUN_VIEWER = True
VIEW_INVERT_DELTA = True
VIEW_COLOR_MAX = 0.0  # 0 = auto-scale symmetric limits from latest frame
VIEW_REFRESH_MS = 250
# Warn on the live heatmap after this many consecutive bit-identical Δ frames
# (streak of identical steps; n_frames_shown = streak + 1). Same threshold as
# oneplus_perfusion_monitor.STALE_WARN_STREAK.
STALE_WARN_STREAK = 2
PPG_ENABLED = True
PPG_PORT = ""  # empty → auto-detect /dev/cu.usbmodem* or /dev/cu.usbserial*
PPG_BAUD = 115_200
PPG_SYNC = 0xAA
PPG_SENSOR_HZ = 50.0  # must match sparkfun30101.ino SAMPLE_RATE_HZ (avg=1)
PPG_MIN_OK_HZ = 45.0  # warn in summary / console if achieved rate falls below this
PPG_CSV_FLUSH_EVERY = 25  # flush ~2×/s at 50 Hz; avoids per-sample fsync cost
PPG_CSV_NAME = "ppg_green.csv"
PPG_AUTO_KILL_PORT_OWNER = True
FINGER_DETECT_DELAY_S = 10.0
ENABLE_PIXEL_STREAM = False
FINGER_PATCH_AUTO_DETECT_ENABLED = True
CONTACT_DETECT_ENABLED = False
CONTACT_DELTA_THRESHOLD = 5.0
CONTACT_Z_THRESHOLD = 2.0
CONTACT_MIN_BLOB_SIZE = 3
CONTACT_LOG_METRICS = True

# Real-time pressure guidance (front-camera PPG + cap-map pressure proxy).
GUIDANCE_ENABLED = False            # default off here; the camera monitor turns it on
GUIDANCE_AMP_WINDOW_S = 4.0         # trailing window for the live PPG-amplitude estimate
GUIDANCE_AMP_BAND_HZ = (0.7, 3.7)   # pulse band used to isolate the PPG amplitude
GUIDANCE_DISPLAY_WINDOW_S = 45.0    # rolling span shown on the coach panel

# Two coach modes, switchable live from the viewer:
#   "ppg"    — one global coach driven by the camera-PPG pulsatile amplitude.
#   "hrband" — a per-finger/region coach driven by each region's own capacitance
#              HR-band amplitude (perfusion-map style), so each finger gets its
#              own press-harder / ease-off instruction.
GUIDANCE_MODE_PPG = "ppg"
GUIDANCE_MODE_HRBAND = "hrband"
GUIDANCE_MODES = (GUIDANCE_MODE_PPG, GUIDANCE_MODE_HRBAND)
GUIDANCE_DEFAULT_MODE = GUIDANCE_MODE_HRBAND
GUIDANCE_HRBAND_HALF_HZ = 0.15      # HR band half-width for the per-region amplitude

DATA_ROOT = CAP_LOG_DIR
CAP_CSV_NAME = "capacitance.csv"
PPG_CSV_FIELDS = ("timestamp_ms", "t_s", "green")
RECORDING_EDGE_TRIM_S = 10.0


@dataclass(frozen=True)
class Settings:
    adb: str
    serial: str
    name: str
    rate: float
    source: str
    read_mode: str
    touch_safe_sleep_ms: int
    baseline_frames: int
    run_viewer: bool
    view_invert_delta: bool
    view_color_max: float | None
    view_refresh_ms: int
    ppg_enabled: bool
    ppg_port: str
    ppg_baud: int
    ppg_auto_kill_port_owner: bool
    finger_detect_delay_s: float
    finger_patch_size: int
    enable_pixel_stream: bool
    finger_patch_auto_detect_enabled: bool
    contact_detect_enabled: bool
    contact_delta_threshold: float
    contact_z_threshold: float
    contact_min_blob_size: int
    contact_log_metrics: bool


def device_properties(adb: Adb) -> dict[str, str]:
    keys = (
        "ro.product.model",
        "ro.product.device",
        "ro.build.version.release",
        "ro.build.fingerprint",
    )
    return {key: adb.shell(f"getprop {key}").strip() for key in keys}


def resolve_output_root(output_path: str | Path | None) -> Path:
    """Resolve a recording parent; relative paths live under data_oneplus."""
    if output_path is None:
        return DATA_ROOT
    path = Path(output_path).expanduser()
    if not path.is_absolute():
        path = DATA_ROOT.parent / path
    return path.resolve()


def make_run_dir(
    run_name: str,
    *,
    output_path: str | Path | None = None,
    exact_name: str | None = None,
) -> Path:
    """Create a timestamped session, or an explicitly named study session."""
    root = resolve_output_root(output_path)
    root.mkdir(parents=True, exist_ok=True)
    if exact_name is not None:
        exact_name = exact_name.strip()
        if (
            not exact_name
            or exact_name in {".", ".."}
            or Path(exact_name).name != exact_name
        ):
            raise ValueError(
                "--name must be one folder name without '/' or path traversal"
            )
        folder_name = exact_name
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"session_{stamp}"
    run_dir = root / folder_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def launch_session_viewer(session_dir: Path) -> subprocess.Popen[bytes] | None:
    """Open the completed recording in oneplus_view.py."""
    viewer_script = Path(__file__).resolve().with_name("oneplus_view.py")
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                str(viewer_script),
                "--session",
                str(session_dir.resolve()),
            ],
            cwd=viewer_script.parent,
        )
    except OSError as exc:
        print(f"Could not open the finished recording in oneplus_view.py: {exc}")
        return None
    print(f"Opened {session_dir.name} in oneplus_view.py")
    return process


def recording_save_bounds(
    recording_start_s: float,
    recording_stop_s: float,
    edge_trim_s: float,
) -> tuple[float, float]:
    """Return the preview interval retained as the final recording."""
    duration_s = max(0.0, recording_stop_s - recording_start_s)
    if edge_trim_s <= 0:
        return recording_start_s, recording_stop_s
    if duration_s <= 2.0 * edge_trim_s:
        print(
            f"Warning: recording is only {duration_s:.1f}s; skipping the "
            f"{edge_trim_s:g}s start/end trim to avoid an empty capture."
        )
        return recording_start_s, recording_stop_s
    return recording_start_s + edge_trim_s, recording_stop_s - edge_trim_s


def trim_and_rebase_csv(
    csv_path: Path,
    time_column: str,
    start_s: float,
    stop_s: float | None = None,
) -> tuple[int, float | None, float | None]:
    """Keep a time interval and rebase its elapsed-time column to zero."""
    temporary = csv_path.with_suffix(csv_path.suffix + ".recording.tmp")
    count = 0
    first_s: float | None = None
    last_s: float | None = None
    with csv_path.open("r", newline="", encoding="utf-8") as source, \
            temporary.open("w", newline="", encoding="utf-8") as destination:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or time_column not in reader.fieldnames:
            temporary.unlink(missing_ok=True)
            return 0, None, None
        writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            try:
                elapsed = float(row[time_column])
            except (TypeError, ValueError):
                continue
            if elapsed + 1e-6 < start_s:
                continue
            if stop_s is not None and elapsed - 1e-6 > stop_s:
                continue
            rebased = max(0.0, elapsed - start_s)
            row[time_column] = f"{rebased:.6f}"
            writer.writerow(row)
            count += 1
            first_s = rebased if first_s is None else min(first_s, rebased)
            last_s = rebased if last_s is None else max(last_s, rebased)
    temporary.replace(csv_path)
    return count, first_s, last_s


def commit_preview_recording(
    preview_dir: Path,
    run_dir: Path,
    recording_start_s: float,
    recording_stop_s: float,
    edge_trim_s: float,
) -> tuple[float, float]:
    """Move preview output into the session and retain the recording interval."""
    for source in preview_dir.iterdir():
        destination = run_dir / source.name
        if destination.exists():
            raise FileExistsError(f"Recording output already exists: {destination}")
        shutil.move(str(source), str(destination))

    save_start_s, save_stop_s = recording_save_bounds(
        recording_start_s, recording_stop_s, edge_trim_s
    )
    time_columns = {
        CAP_CSV_NAME: "elapsed_s",
        PPG_CSV_NAME: "t_s",
        "capacitance_labels.csv": "elapsed_s",
    }
    trim_results: dict[str, tuple[int, float | None, float | None]] = {}
    for csv_path in run_dir.glob("*.csv"):
        time_column = time_columns.get(csv_path.name)
        if time_column is not None:
            trim_results[csv_path.name] = trim_and_rebase_csv(
                csv_path, time_column, save_start_s, save_stop_s
            )

    summary_by_csv = {
        CAP_CSV_NAME: "capacitance_summary.json",
        PPG_CSV_NAME: "ppg_summary.json",
    }
    for csv_name, summary_name in summary_by_csv.items():
        result = trim_results.get(csv_name)
        summary_path = run_dir / summary_name
        if result is None or not summary_path.is_file():
            continue
        count, first_s, last_s = result
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        duration = (
            max(0.0, last_s - first_s)
            if first_s is not None and last_s is not None
            else 0.0
        )
        if csv_name == CAP_CSV_NAME:
            summary["frames"] = count
            summary["matrix_records"] = count
            summary["achieved_frame_rate_hz"] = count / duration if duration else 0.0
        else:
            summary["samples"] = count
            summary["achieved_sample_rate_hz"] = count / duration if duration else 0.0
        summary["actual_duration_s"] = duration
        anchor = summary.get("device_epoch_anchor_ms")
        if isinstance(anchor, int):
            summary["device_epoch_anchor_ms"] = anchor + int(
                round(save_start_s * 1000.0)
            )
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return save_start_s, save_stop_s


def save_locked_regions_npz(
    run_dir: Path, patches: list[FingerPatch]
) -> Path | None:
    """Save finger/palm boxes frozen when Start Recording was clicked."""
    if not patches:
        return None
    try:
        session = load_capacitance_session(run_dir / CAP_CSV_NAME)
    except (OSError, ValueError):
        return None
    delta = session.delta
    if delta.shape[0] == 0:
        return None

    combined_mask = np.zeros((ROWS, COLS), dtype=bool)
    region_data: dict[str, object] = {
        "num_regions": len(patches),
        "region_names": np.array([patch.name for patch in patches], dtype=object),
        "tolerance": 1.0,
        "source_file": str(run_dir),
        "start_frame": int(session.frame_ids[0]),
        "end_frame": int(session.frame_ids[-1]),
        "num_frames_captured": int(delta.shape[0]),
        "frame_indices": session.frame_ids.astype(int),
        "auto_detected": True,
        "locked_at_record_start": True,
        "detect_window_start_s": 0.0,
        "detect_window_tail_trim_s": 0.0,
    }
    for index, patch in enumerate(patches):
        y_min, y_max = patch.y_min, patch.y_max
        x_min, x_max = patch.x_min, patch.x_max
        crop_shape = (y_max - y_min, x_max - x_min)
        local_mask = (
            patch.mask.astype(bool)
            if patch.mask is not None and patch.mask.shape == crop_shape
            else np.ones(crop_shape, dtype=bool)
        )
        full_mask = np.zeros((ROWS, COLS), dtype=bool)
        full_mask[y_min:y_max, x_min:x_max] = local_mask
        combined_mask |= full_mask
        coords = np.column_stack(np.where(full_mask))
        centroid = (
            tuple(np.mean(coords, axis=0))
            if coords.size
            else ((y_min + y_max - 1) / 2.0, (x_min + x_max - 1) / 2.0)
        )
        region_data[f"region_{index}_name"] = patch.name
        region_data[f"region_{index}_kind"] = patch.kind
        region_data[f"region_{index}_mask"] = full_mask
        region_data[f"region_{index}_coords"] = coords
        region_data[f"region_{index}_crops"] = delta[
            :, y_min:y_max, x_min:x_max
        ]
        region_data[f"region_{index}_crop_mask"] = local_mask
        region_data[f"region_{index}_crop_centroid"] = centroid
        region_data[f"region_{index}_crop_bounds"] = (
            y_min,
            y_max,
            x_min,
            x_max,
        )
    region_data["combined_mask"] = combined_mask
    output = run_dir / "regions.npz"
    np.savez(output, **region_data)
    print(
        f"Saved {len(patches)} finger/palm region(s) locked at recording start "
        f"→ {output}"
    )
    return output


def finalize_session_metadata(run_dir: Path, labels: list[tuple[float, str]]) -> None:
    meta_path = run_dir / "metadata.json"
    if not meta_path.is_file():
        return
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return

    duration: float | None = None
    cap_summary = run_dir / "capacitance_summary.json"
    if cap_summary.is_file():
        try:
            summary = json.loads(cap_summary.read_text(encoding="utf-8"))
            duration = float(summary.get("actual_duration_s", 0.0))
        except (json.JSONDecodeError, TypeError, ValueError):
            duration = None

    metadata["duration_seconds"] = duration
    metadata["activity_labels"] = [
        {"elapsed_s": elapsed, "label": label} for elapsed, label in labels
    ]
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def write_metadata(run_dir: Path, args: Settings, adb: Adb) -> None:
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": args.name,
        "storage": {
            "session_dir": str(run_dir.resolve()),
            "parent_dir": str(run_dir.parent.resolve()),
            "folder_name": run_dir.name,
        },
        "duration_seconds": None,
        "activity_labels": [],
        "sample_rate_hz": args.rate,
        "device": device_properties(adb),
        "oneplus": {
            "controller": "Novatek NT36532",
            "matrix_shape": f"{ROWS}x{COLS}",
            "source": args.source,
            "read_mode": args.read_mode,
            "touch_safe_sleep_ms": args.touch_safe_sleep_ms,
            "capacitance_sources": {
                name: {"path": path, "section": section}
                for name, (path, section) in MATRIX_SOURCES.items()
            },
            "notes": [
                "Values are controller units, not calibrated farads.",
                "delta source is diff_data (~8 Hz stream); raw is raw_data (~0.8 Hz).",
            ],
        },
        "arduino": {
            "enabled": args.ppg_enabled,
            "port": args.ppg_port or "auto",
            "baud": args.ppg_baud,
            "csv": PPG_CSV_NAME,
            "protocol": "MAX30101 binary (0xAA + red/ir/green uint32)",
            "configured_sample_rate_hz": PPG_SENSOR_HZ,
            "auto_kill_port_owner": args.ppg_auto_kill_port_owner,
        },
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def write_baseline_matrix(run_dir: Path, baseline: np.ndarray) -> None:
    np.savetxt(run_dir / "baseline_matrix.csv", baseline, delimiter=",", fmt="%.6g")


def record_capacitance(
    adb: Adb,
    run_dir: Path,
    args: Settings,
    stop_event: threading.Event,
    session_t0: float,
    device_epoch_anchor_ms: int | None = None,
) -> int:
    csv_path = run_dir / CAP_CSV_NAME
    period = 1.0 / args.rate if args.rate > 0 else 0.0
    start = session_t0
    frame = 0
    successes = 0
    errors: dict[str, str] = {}
    completed_at = start
    baseline_buf: list[np.ndarray] = []
    baseline: np.ndarray | None = None
    stream: MatrixStream | None = None
    stream_restarts = 0

    def open_stream() -> MatrixStream:
        nonlocal stream
        if stream is not None:
            stream.close()
        stream = MatrixStream(
            adb,
            args.source,
            touch_safe_sleep_ms=args.touch_safe_sleep_ms,
        )
        return stream

    if args.read_mode == "stream":
        open_stream()

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        # Wide layout: one row per frame. Preserve the precision this recorder
        # used historically (raw %.6g, delta %.2f, elapsed %.6f).
        writer = CapWideWriter(
            handle, raw_fmt="{:.6g}", delta_fmt="{:.2f}", elapsed_fmt="{:.6f}"
        )
        while not stop_event.is_set():
            cycle_start = time.monotonic()
            try:
                if stream is not None:
                    matrix = stream.read(timeout=8.0)
                else:
                    matrix = read_matrix(adb, args.source)
            except (RuntimeError, ValueError, TimeoutError) as error:
                message = str(error)
                errors["read"] = message
                if stream is not None and adb_device_ready(adb):
                    stream_restarts += 1
                    time.sleep(0.8)
                    try:
                        open_stream()
                        continue
                    except RuntimeError:
                        pass
                time.sleep(max(0.0, period - (time.monotonic() - cycle_start)))
                continue

            if matrix.shape != (ROWS, COLS):
                errors["shape"] = f"expected {ROWS}x{COLS}, got {matrix.shape}"
                time.sleep(max(0.0, period - (time.monotonic() - cycle_start)))
                continue

            if baseline is None:
                baseline_buf.append(matrix.copy())
                if len(baseline_buf) < args.baseline_frames:
                    time.sleep(max(0.0, period - (time.monotonic() - cycle_start)))
                    continue
                baseline = np.mean(np.stack(baseline_buf, axis=0), axis=0)
                write_baseline_matrix(run_dir, baseline)
                frame = 0

            delta = matrix - baseline
            frame += 1
            sample_time = time.monotonic()
            device_ts = stream.last_device_ts_ms if stream is not None else None
            if device_ts is not None and device_epoch_anchor_ms is not None:
                # Elapsed time on the device's own clock (when the frame was
                # actually read on the tablet), not when it arrived here.
                elapsed = (device_ts - device_epoch_anchor_ms) / 1000.0
            else:
                elapsed = sample_time - start
            ts_ms = device_ts if device_ts is not None else int(time.time() * 1000)
            writer.write_frame(ts_ms, elapsed, frame, matrix, delta)
            handle.flush()
            successes += 1
            completed_at = time.monotonic()
            if period > 0:
                time.sleep(max(0.0, period - (time.monotonic() - cycle_start)))

    if stream is not None:
        stream.close()

    actual_duration_s = max(0.0, completed_at - start)
    achieved_frame_rate_hz = (frame / actual_duration_s) if actual_duration_s else 0.0

    (run_dir / "capacitance_summary.json").write_text(
        json.dumps(
            {
                "frames": frame,
                "matrix_records": successes,
                "source": args.source,
                "read_mode": args.read_mode,
                "errors": errors,
                "csv": CAP_CSV_NAME,
                "requested_sample_rate_hz": args.rate,
                "actual_duration_s": actual_duration_s,
                "achieved_frame_rate_hz": achieved_frame_rate_hz,
                "baseline_frames": args.baseline_frames,
                "matrix_shape": f"{ROWS}x{COLS}",
                "stream_restarts": stream_restarts,
                "elapsed_clock": "device" if device_epoch_anchor_ms is not None else "host_arrival",
                "device_epoch_anchor_ms": device_epoch_anchor_ms,
            },
            indent=2,
        )
        + "\n"
    )
    if successes == 0:
        print("No capacitance frames were recorded. See capacitance_summary.json.")
        return 1
    print(
        f"Capacitance achieved frame rate: {achieved_frame_rate_hz:.3f} Hz "
        f"({frame} frames over {actual_duration_s:.1f} s)"
    )
    return 0


@dataclass
class LiveTrace:
    label: str
    x: list[float]
    y: list[float]


class ActivityLabelPanel:
    """Track activity labels during live recording and persist on save."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.labels: list[tuple[float, str]] = []
        self._label_artists: list = []

    def add(self, elapsed_s: float, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.labels.append((elapsed_s, text))
        self.labels.sort(key=lambda item: item[0])

    def save(self) -> None:
        path = labels_path_for_session(self.run_dir)
        save_activity_labels(path, self.labels)
        sync_metadata_labels(self.run_dir, self.labels)
        if self.labels:
            print(f"Saved {len(self.labels)} activity label(s) → {path.name}")

    def redraw_markers(self, axes) -> None:
        for artist in self._label_artists:
            try:
                artist.remove()
            except ValueError:
                pass
        self._label_artists = draw_label_markers(axes, self.labels)


class CapHeatmapTailer:
    """Tail a wide capacitance.csv and yield the delta grid for each new frame.

    In the wide layout each CSV row is one complete frame:
    ``timestamp_ms, elapsed_s, frame, raw0..rawN-1, delta0..deltaN-1``.
    """

    def __init__(self, csv_path: Path, invert_delta: bool) -> None:
        self.csv_path = csv_path
        self.invert_delta = invert_delta
        self.offset = 0
        self.ready = False
        self._n = ROWS * COLS
        self._expected_cols = 3 + 2 * self._n
        self.latest_grid: np.ndarray | None = None
        self.frame_count = 0
        self.elapsed_s = 0.0
        self.timestamp_ms = 0

    def _accept_row(self, row: list[str]) -> tuple[np.ndarray, int, float] | None:
        if len(row) != self._expected_cols:
            return None  # partially written trailing row; picked up next poll
        try:
            timestamp_ms = int(row[0])
            elapsed = float(row[1])
            frame = int(row[2])
            delta = np.array(row[3 + self._n :], dtype=np.float32)
        except ValueError:
            return None
        grid = (-delta if self.invert_delta else delta).reshape(ROWS, COLS)
        self.latest_grid = grid
        self.frame_count = frame
        self.elapsed_s = elapsed
        self.timestamp_ms = timestamp_ms
        return grid.copy(), frame, elapsed

    def poll_completed_frames(self) -> list[tuple[np.ndarray, int, float]]:
        """Return every newly completed frame since the last poll."""
        if not self.csv_path.exists():
            return []
        completed: list[tuple[np.ndarray, int, float]] = []
        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            if self.ready:
                handle.seek(self.offset)
            reader = csv.reader(handle)
            if not self.ready:
                # Empty file: stay not-ready so the real header is skipped later.
                if next(reader, None) is None:
                    return []
                self.ready = True
            for row in reader:
                result = self._accept_row(row)
                if result is not None:
                    completed.append(result)
            self.offset = handle.tell()
        return completed

    def poll(self) -> bool:
        return bool(self.poll_completed_frames())


class PpgLogTailer:
    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.offset = 0
        self.ready = False
        self.traces: dict[str, LiveTrace] = {}

    def poll(self) -> bool:
        if not self.csv_path.exists():
            return False
        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            if self.ready:
                handle.seek(self.offset)
                reader = csv.DictReader(handle, fieldnames=list(PPG_CSV_FIELDS))
            else:
                reader = csv.DictReader(handle)
                # Empty / header-not-yet-written: do not mark ready, or the next
                # poll would treat "timestamp_ms,t_s,green" as a data row and
                # crash on float("t_s").
                if not reader.fieldnames or "t_s" not in reader.fieldnames:
                    return False
                self.ready = True
            trace = self.traces.setdefault("green", LiveTrace("green", [], []))
            for record in reader:
                t_s = record.get("t_s", "")
                green = record.get("green", "")
                if t_s == "" or green == "" or t_s == "t_s":
                    continue
                try:
                    trace.x.append(float(t_s))
                    trace.y.append(float(green))
                except ValueError:
                    continue
            self.offset = handle.tell()
        return True


# USB CDC devices that enumerate as cu.usbmodem* but are not a MAX30101.
_PPG_SKIP_PORT_MARKERS = (
    "billboard",
    "sn23456789",  # Anker USB-C hub Billboard ACM
)


def list_ppg_port_candidates(exclude: str = "") -> list[str]:
    candidates: list[str] = []
    for pattern in ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.SLAB_USBtoUART*"):
        candidates.extend(sorted(glob.glob(pattern)))
    skip = {exclude} if exclude else set()
    return [port for port in candidates if port and port not in skip]


def is_skipped_ppg_port(port: str) -> bool:
    lowered = port.lower()
    return any(marker in lowered for marker in _PPG_SKIP_PORT_MARKERS)


def find_ppg_port(requested: str, exclude: str = "") -> str:
    if requested:
        return requested
    for port in list_ppg_port_candidates(exclude):
        if not is_skipped_ppg_port(port):
            return port
    raise FileNotFoundError("No PPG serial port found")


def probe_ppg_port(
    port: str,
    baud: int,
    *,
    settle_s: float = 2.0,
    listen_s: float = 2.0,
) -> bool:
    """Return True if ``port`` emits a MAX30101 0xAA sync after open."""
    try:
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        configure_serial(fd, baud)
        termios.tcflush(fd, termios.TCIFLUSH)
        deadline_settle = time.monotonic() + max(0.0, settle_s)
        while time.monotonic() < deadline_settle:
            readable, _, _ = select.select([fd], [], [], 0.2)
            if readable:
                try:
                    os.read(fd, 4096)
                except OSError:
                    pass
        deadline = time.monotonic() + max(0.2, listen_s)
        while time.monotonic() < deadline:
            readable, _, _ = select.select([fd], [], [], 0.2)
            if not readable:
                continue
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                continue
            if chunk and PPG_SYNC in chunk:
                return True
        return False
    except (OSError, ValueError, termios.error):
        return False
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def find_live_ppg_port(
    requested: str = "",
    *,
    baud: int = PPG_BAUD,
    exclude: str = "",
) -> str:
    """Return a MAX30101 port that is actually streaming, or raise FileNotFoundError."""
    if requested:
        if probe_ppg_port(requested, baud):
            return requested
        raise FileNotFoundError(
            f"{requested} opened but sent no MAX30101 0xAA packets"
        )
    tried: list[str] = []
    skipped: list[str] = []
    for port in list_ppg_port_candidates(exclude):
        if is_skipped_ppg_port(port):
            skipped.append(port)
            continue
        tried.append(port)
        if probe_ppg_port(port, baud):
            return port
    detail = []
    if tried:
        detail.append("silent: " + ", ".join(tried))
    if skipped:
        detail.append("skipped: " + ", ".join(skipped))
    suffix = f" ({'; '.join(detail)})" if detail else ""
    raise FileNotFoundError(f"No live MAX30101 serial port found{suffix}")


def configure_serial(fd: int, baud: int) -> None:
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


def port_owner_details(port: str) -> str:
    owner = subprocess.run(
        ["lsof", port],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return owner.stdout.strip()


def port_owner_pids(port: str) -> list[int]:
    result = subprocess.run(
        ["lsof", "-t", port],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    pids = []
    for line in result.stdout.splitlines():
        try:
            pids.append(int(line.strip()))
        except ValueError:
            continue
    return pids


def kill_port_owners(port: str) -> str:
    pids = port_owner_pids(port)
    for pid in pids:
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, 15)
        except OSError:
            pass
    if pids:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            remaining = [pid for pid in port_owner_pids(port) if pid != os.getpid()]
            if not remaining:
                break
            time.sleep(0.1)
    return ", ".join(str(pid) for pid in pids)


def open_serial_port(port: str, args: Settings) -> int:
    try:
        return os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == 16 and args.ppg_auto_kill_port_owner:
            killed = kill_port_owners(port)
            try:
                return os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            except OSError as retry_exc:
                raise OSError(
                    retry_exc.errno,
                    f"{retry_exc.strerror}; auto-killed port owner PID(s): {killed or 'none'}",
                    retry_exc.filename,
                ) from retry_exc
        raise


def record_ppg_green(
    run_dir: Path,
    args: Settings,
    stop_event: threading.Event,
    session_t0: float,
    *,
    exclude_port: str = "",
    csv_name: str = PPG_CSV_NAME,
    summary_name: str = "ppg_summary.json",
) -> None:
    csv_path = run_dir / csv_name
    summary_path = run_dir / summary_name
    started = time.monotonic()
    rows = 0
    error = ""
    port = ""
    first_sample_mono: float | None = None
    last_sample_mono: float | None = None

    try:
        port = find_ppg_port(args.ppg_port, exclude=exclude_port)
        fd = open_serial_port(port, args)
        configure_serial(fd, args.ppg_baud)
        termios.tcflush(fd, termios.TCIFLUSH)
        with os.fdopen(fd, "rb", buffering=0) as serial_handle:
            buffer = bytearray()
            with csv_path.open("w", newline="", encoding="utf-8") as csv_handle:
                writer = csv.writer(csv_handle)
                writer.writerow(PPG_CSV_FIELDS)
                csv_handle.flush()
                while not stop_event.is_set():
                    readable, _, _ = select.select([serial_handle], [], [], 0.05)
                    if not readable:
                        continue
                    chunk = os.read(serial_handle.fileno(), 4096)
                    if not chunk:
                        continue
                    buffer.extend(chunk)
                    while buffer:
                        sync_idx = buffer.find(bytes([PPG_SYNC]))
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
                        if first_sample_mono is None:
                            first_sample_mono = now
                        last_sample_mono = now
                        elapsed = now - session_t0
                        writer.writerow([int(time.time() * 1000), f"{elapsed:.6f}", int(green)])
                        rows += 1
                        if rows % PPG_CSV_FLUSH_EVERY == 0:
                            csv_handle.flush()
                csv_handle.flush()
    except (OSError, ValueError, FileNotFoundError) as exc:
        error = str(exc)
        if "Resource busy" in error:
            error += " (close Serial Monitor or any other app using this port)"
            owner_text = port_owner_details(port)
            if owner_text:
                error += f"\n{owner_text}"
        if not csv_path.exists():
            try:
                with csv_path.open("w", newline="", encoding="utf-8") as csv_handle:
                    csv.writer(csv_handle).writerow(PPG_CSV_FIELDS)
            except FileNotFoundError:
                pass
    finally:
        wall_duration = max(0.0, time.monotonic() - started)
        if first_sample_mono is not None and last_sample_mono is not None and rows > 1:
            stream_duration = max(last_sample_mono - first_sample_mono, 1e-9)
            achieved_hz = (rows - 1) / stream_duration
        else:
            stream_duration = wall_duration
            achieved_hz = rows / wall_duration if wall_duration else 0.0
        summary = {
            "enabled": args.ppg_enabled,
            "port": port or args.ppg_port or "auto",
            "baud": args.ppg_baud,
            "csv": csv_name,
            "protocol": "MAX30101 green channel (0xAA sync)",
            "configured_sample_rate_hz": PPG_SENSOR_HZ,
            "auto_kill_port_owner": args.ppg_auto_kill_port_owner,
            "samples": rows,
            "actual_duration_s": wall_duration,
            "stream_duration_s": stream_duration,
            "achieved_sample_rate_hz": achieved_hz,
            "rate_ok": bool(achieved_hz >= PPG_MIN_OK_HZ) if rows > 1 else False,
            "error": error,
        }
        try:
            summary_path.write_text(
                json.dumps(summary, indent=2) + "\n",
                encoding="utf-8",
            )
        except FileNotFoundError:
            # Preview temp dir can disappear if the UI exits before join completes.
            pass
        label = "PPG green" if csv_name == PPG_CSV_NAME else f"Serial PPG ({csv_name})"
        if error:
            print(f"{label} unavailable: {error}")
        elif rows == 0:
            print(
                f"{label} achieved sample rate: 0.000 Hz "
                f"(opened {port or args.ppg_port or 'auto'} but received no "
                "MAX30101 0xAA packets — is the SparkFun board plugged in?)"
            )
        else:
            status = "OK" if achieved_hz >= PPG_MIN_OK_HZ else f"LOW (want ≥{PPG_MIN_OK_HZ:.0f})"
            print(
                f"{label} achieved sample rate: {achieved_hz:.3f} Hz "
                f"(configured {PPG_SENSOR_HZ:.0f} Hz) [{status}]"
            )


class LiveCsvViewer:
    def __init__(
        self,
        run_dir: Path,
        refresh_ms: int,
        cap_tailer: CapHeatmapTailer,
        ppg_tailer: PpgLogTailer | None,
        stop_event: threading.Event,
        label_panel: ActivityLabelPanel,
        *,
        color_max: float | None,
        finger_detect_delay_s: float = FINGER_DETECT_DELAY_S,
        finger_patch_size: int = FINGER_PATCH_SIZE,
        enable_pixel_stream: bool = ENABLE_PIXEL_STREAM,
        finger_patch_auto_detect_enabled: bool = FINGER_PATCH_AUTO_DETECT_ENABLED,
        contact_detect_enabled: bool = CONTACT_DETECT_ENABLED,
        contact_delta_threshold: float = CONTACT_DELTA_THRESHOLD,
        contact_z_threshold: float = CONTACT_Z_THRESHOLD,
        contact_min_blob_size: int = CONTACT_MIN_BLOB_SIZE,
        contact_log_metrics: bool = CONTACT_LOG_METRICS,
        guidance_enabled: bool = GUIDANCE_ENABLED,
        guidance_mode: str = GUIDANCE_DEFAULT_MODE,
        cpg_extraction: str = CPG_EXTRACTION_PATCH_MEAN,
        ntc_tailer=None,
        serial_ppg_tailer: PpgLogTailer | None = None,
        serial_ppg_label: str = "MAX30101",
        ppg_label: str = "PPG",
        calibrate_ae_callback=None,
        start_streaming_callback=None,
        start_recording_callback=None,
        stop_streaming_callback=None,
        stop_recording_callback=None,
        dynamic_finger_detection: bool = False,
        live_quality_enabled: bool = False,
        auto_clock_t0: float | None = None,
        auto_calibrate_s: float | None = None,
        auto_record_s: float | None = None,
        bipolar_contact: bool = False,
    ) -> None:
        self.run_dir = run_dir
        self.cap_tailer = cap_tailer
        self.ppg_tailer = ppg_tailer
        self.serial_ppg_tailer = serial_ppg_tailer
        self.serial_ppg_label = serial_ppg_label
        self.ppg_label = ppg_label
        self.ntc_tailer = ntc_tailer
        self.refresh_ms = refresh_ms
        self.stop_event = stop_event
        self.label_panel = label_panel
        self.color_max = color_max
        self.finger_detect_delay_s = finger_detect_delay_s
        self.finger_patch_size = finger_patch_size
        self.enable_pixel_stream = enable_pixel_stream
        self.finger_patch_auto_detect_enabled = finger_patch_auto_detect_enabled
        self.contact_detect_enabled = contact_detect_enabled
        self.contact_delta_threshold = contact_delta_threshold
        self.contact_z_threshold = contact_z_threshold
        self.contact_min_blob_size = contact_min_blob_size
        self.contact_log_metrics = contact_log_metrics
        self.guidance_enabled = guidance_enabled
        self._guide_mode = (
            guidance_mode if guidance_mode in GUIDANCE_MODES else GUIDANCE_DEFAULT_MODE
        )
        self._latest_ppg_hr_bpm = float("nan")
        self.cpg_extraction = cpg_extraction
        self.calibrate_ae_callback = calibrate_ae_callback
        self.start_streaming_callback = start_streaming_callback
        self.start_recording_callback = start_recording_callback
        self.stop_streaming_callback = stop_streaming_callback
        self.stop_recording_callback = stop_recording_callback
        self.dynamic_finger_detection = dynamic_finger_detection
        self.live_quality_enabled = live_quality_enabled
        self.auto_clock_t0 = auto_clock_t0
        self.auto_calibrate_s = auto_calibrate_s
        self.auto_record_s = auto_record_s
        self.bipolar_contact = bipolar_contact
        self.live_quality: dict[str, dict[str, object]] = {}
        self.live_quality_overall: dict[str, object] = {}
        self._last_live_quality_mono = -1e9
        self.streaming = start_streaming_callback is None
        self.recording = start_recording_callback is None
        self.finger_detection_locked = not dynamic_finger_detection
        self._last_dynamic_detection_s = -1e9
        self.contact_tracker = ContactRegionTracker()
        self.contact_logger = ContactMetricsLogger(run_dir) if contact_log_metrics else None
        self.contact_regions: list = []
        self.contact_trace_times: list[float] = []
        self.contact_trace_values: dict[str, dict[str, list[float]]] = {}
        self._last_contact_traced_frame = -1
        self.finger_patches: list[FingerPatch] | None = None
        self.finger_detect_attempted = False
        self.finger_detected_at_s: float | None = None
        # Running sum of |Δ| frames before detection, so the detector sees the
        # averaged whole-hand footprint instead of one noisy frame.
        self._detect_footprint_sum: np.ndarray | None = None
        self._detect_footprint_n = 0
        self.pixel_stream_windows: FingerPixelStreamWindows | None = None
        self.pixel_stream_opened = False
        self.cpg_times: list[float] = []
        self.cpg_raw: dict[str, list[float]] = {}
        self.cpg_pixel_raw: dict[str, dict[str, list[float]]] = {}
        self.cpg_pixel_cols: dict[str, list[str]] = {}
        self.cpg_selection: dict[str, dict[str, object]] = {}
        self.cpg_lane_centers: dict[str, float] = {}
        self._last_selection_t: dict[str, float] = {}
        self.patch_colors: dict[str, str] = {}
        self._last_consumed_t = -1.0
        self._last_fft_mono = -1e9
        self._prev_cap_grid: np.ndarray | None = None
        self._cap_stale_streak = 0

    def _note_cap_frame(self, grid: np.ndarray) -> int:
        """Update consecutive bit-identical Δ-frame streak; return the streak."""
        if self._prev_cap_grid is not None and np.array_equal(grid, self._prev_cap_grid):
            self._cap_stale_streak += 1
        else:
            self._cap_stale_streak = 0
        self._prev_cap_grid = grid
        return self._cap_stale_streak

    def _cap_stale_active(self) -> bool:
        return self._cap_stale_streak >= STALE_WARN_STREAK

    def _cap_stale_message(self) -> str:
        n_stale = self._cap_stale_streak + 1
        return (
            f"⚠ CAP STALE — {n_stale} identical frames "
            "(proc cache not refreshing?)"
        )

    def show(self) -> None:
        if self.finger_patch_auto_detect_enabled:
            self._show_integrated_cpg_viewer()
        else:
            self._show_contact_viewer()

    def _show_integrated_cpg_viewer(self) -> None:
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        from matplotlib.patches import Rectangle
        from matplotlib.transforms import blended_transform_factory
        from matplotlib.widgets import Button, RadioButtons, TextBox

        cmap = build_rwgb_colormap()
        grid = np.zeros((ROWS, COLS), dtype=np.float32)
        vmin, vmax = symmetric_limits(grid, self.color_max)
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        has_ppg = self.ppg_tailer is not None
        has_serial_ppg = self.serial_ppg_tailer is not None
        guide_active = self.guidance_enabled and has_ppg
        # Live scoring compares each region's PPG-matched pixels against the
        # camera pulse, so it needs both the reference and the per-pixel history.
        live_quality_active = (
            self.live_quality_enabled
            and has_ppg
            and self.cpg_extraction == CPG_EXTRACTION_TOP4_PPG_CORR
        )
        guide = (
            PressureGuide(start_s=self.finger_detect_delay_s) if guide_active else None
        )
        # Distinct from camera PPG (black): serial MAX30101 overlay only — not used for FFT.
        serial_ppg_color = "#E65100"
        # HR-band coach: one extremum-seeker per finger/palm region.
        region_guides = (
            RegionPressureGuides(start_s=self.finger_detect_delay_s)
            if guide_active
            else None
        )

        # Two-column dashboard: compact diagnostics on the left and the
        # full-height stacked finger stream on the right.
        left_height_ratios = [3.5, 1.5]
        if self.ntc_tailer is not None:
            left_height_ratios.append(0.9)
        guide_row = None
        if guide_active:
            left_height_ratios.append(1.0)
            guide_row = len(left_height_ratios) - 1
        fig_height = 9.8 if self.ntc_tailer is None else 10.8
        if guide_active:
            fig_height += 0.8
        has_stream_buttons = self.start_streaming_callback is not None
        # Extra top band when both the stream/record buttons and coach banner
        # share the header so they don't stack on top of each other.
        if guide_active and has_stream_buttons:
            fig_height += 0.45
        # Keep bottom widgets approximately the same physical height as the
        # figure changes.
        vs = 10.5 / fig_height
        if guide_active and has_stream_buttons:
            top_margin = 0.155 * vs
        elif guide_active:
            top_margin = 0.10 * vs
        else:
            top_margin = 0.07 * vs
        fig = plt.figure(figsize=(17, fig_height))
        spec = GridSpec(
            1,
            2,
            width_ratios=[1.0, 1.35],
            wspace=0.22,
            left=0.055,
            right=0.97,
            top=1.0 - top_margin,
            bottom=0.16 * vs,
        )
        left_spec = spec[0, 0].subgridspec(
            len(left_height_ratios),
            2,
            height_ratios=left_height_ratios,
            width_ratios=[1.0, 0.045],
            hspace=0.55,
            wspace=0.06,
        )
        ax_cap = fig.add_subplot(left_spec[0, 0])
        cap_cax = fig.add_subplot(left_spec[0, 1])
        ax_fft = fig.add_subplot(left_spec[1, 0])
        left_row = 2
        ax_ntc = (
            fig.add_subplot(left_spec[left_row, 0])
            if self.ntc_tailer is not None
            else None
        )
        if self.ntc_tailer is not None:
            left_row += 1
        ax_guide = (
            fig.add_subplot(left_spec[guide_row, 0]) if guide_row is not None else None
        )
        ax_trace = fig.add_subplot(spec[0, 1])

        label_axes = [ax_trace, ax_fft]
        if ax_ntc is not None:
            label_axes.append(ax_ntc)
        recent_label_text = fig.text(
            0.08, 0.11 * vs, "Recent: —", ha="left", va="center", fontsize=9, color="#555555"
        )

        stream_btn = None
        record_btn = None
        if has_stream_buttons:
            # Sit above the coach banner when guidance is on.
            btn_y = 1.0 - (0.038 if guide_active else 0.052) * vs
            btn_h = 0.032 * vs
            stream_btn_ax = fig.add_axes([0.34, btn_y, 0.14, btn_h])
            stream_btn_ax.set_zorder(210)
            stream_btn_ax.set_navigate(False)
            stream_btn = Button(stream_btn_ax, "Start Streaming")
            stream_btn.label.set_fontsize(9)

            record_btn_ax = fig.add_axes([0.50, btn_y, 0.14, btn_h])
            record_btn_ax.set_zorder(210)
            record_btn_ax.set_navigate(False)
            record_btn = Button(record_btn_ax, "Start Recording")
            record_btn.label.set_fontsize(9)
            record_btn.set_active(False)
            if self.streaming:
                stream_btn.label.set_text("Stop Streaming")
                record_btn.set_active(True)

            def toggle_streaming(_event=None) -> None:
                if self.recording:
                    return
                if self.streaming:
                    if self.stop_streaming_callback is not None:
                        self.stop_streaming_callback()
                    self.streaming = False
                    stream_btn.label.set_text("Start Streaming")
                    record_btn.set_active(False)
                    plt.close(fig)
                    return
                started = self.start_streaming_callback()
                if started is False:
                    return
                self.streaming = True
                self.finger_detection_locked = False
                stream_btn.label.set_text("Stop Streaming")
                record_btn.set_active(True)
                trace_status.set_text(
                    "Preview streaming — adjust hand placement; detection is automatic"
                )
                fig.canvas.draw_idle()

            def begin_recording(*, require_patches: bool) -> bool:
                if not self.streaming or self.recording:
                    return bool(self.recording)
                if require_patches and not self.finger_patches:
                    trace_status.set_text(
                        "No finger/palm regions detected — adjust hand placement first"
                    )
                    fig.canvas.draw_idle()
                    return False
                # Freeze the currently displayed regions at the button click,
                # before session setup performs any potentially slow I/O.
                self.finger_detection_locked = True
                try:
                    started = self.start_recording_callback()
                except Exception:
                    self.finger_detection_locked = False
                    raise
                if started is False:
                    self.finger_detection_locked = False
                    return False
                self.recording = True
                stream_btn.set_active(False)
                stream_btn.label.set_text("Streaming")
                record_btn.label.set_text("Stop Recording")
                trace_status.set_text(
                    "Recording — finger/palm detection locations are locked"
                )
                fig.canvas.draw_idle()
                return True

            def toggle_recording(_event=None) -> None:
                if not self.streaming:
                    return
                if self.recording:
                    if self.stop_recording_callback is not None:
                        self.stop_recording_callback()
                    self.recording = False
                    self.streaming = False
                    plt.close(fig)
                    return
                begin_recording(require_patches=True)

            stream_btn.on_clicked(toggle_streaming)
            record_btn.on_clicked(toggle_recording)
            self._stream_button = stream_btn
            self._record_button = record_btn
            self._begin_recording = begin_recording

        def refresh_recent_label_text() -> None:
            if not self.label_panel.labels:
                recent_label_text.set_text("Recent: —")
                return
            elapsed, text = self.label_panel.labels[-1]
            recent_label_text.set_text(f"Recent: t={elapsed:.1f}s  {text}")

        def add_label(_event=None) -> None:
            if self.start_recording_callback is not None and not self.recording:
                return
            elapsed = self.cap_tailer.elapsed_s
            self.label_panel.add(elapsed, label_box.text)
            label_box.set_val("")
            refresh_recent_label_text()
            self.label_panel.redraw_markers(label_axes)
            fig.canvas.draw_idle()

        label_box_w = 0.48 if self.calibrate_ae_callback is not None else 0.62
        label_box_ax = fig.add_axes([0.08, 0.03 * vs, label_box_w, 0.045 * vs])
        label_box_ax.set_zorder(200)
        label_box_ax.set_navigate(False)
        label_box = TextBox(label_box_ax, "Label activity: ", initial="")
        label_box.label.set_fontsize(9)
        label_box.on_submit(add_label)

        label_btn_x = 0.58 if self.calibrate_ae_callback is not None else 0.72
        label_btn_ax = fig.add_axes([label_btn_x, 0.03 * vs, 0.12, 0.045 * vs])
        label_btn_ax.set_zorder(200)
        label_btn_ax.set_navigate(False)
        label_btn = Button(label_btn_ax, "Add Label")
        label_btn.label.set_fontsize(9)
        label_btn.on_clicked(add_label)

        if self.calibrate_ae_callback is not None:
            calibrate_btn_ax = fig.add_axes([0.72, 0.03 * vs, 0.20, 0.045 * vs])
            calibrate_btn_ax.set_zorder(200)
            calibrate_btn_ax.set_navigate(False)
            calibrate_btn = Button(calibrate_btn_ax, "Calibrate AE")
            calibrate_btn.label.set_fontsize(9)
            calibrate_btn.on_clicked(self.calibrate_ae_callback)
            self._calibrate_ae_button = calibrate_btn  # keep ref so it isn't GC'd

        im = ax_cap.imshow(
            grid,
            norm=norm,
            cmap=cmap,
            aspect="equal",
            origin="upper",
            interpolation="nearest",
        )
        ax_cap.set_xlabel(f"Mutual-sense X channel ({COLS} columns)")
        ax_cap.set_ylabel(f"Mutual-sense Y channel ({ROWS} rows)")
        cap_title = ax_cap.set_title(f"Live capacitance Δ — {self.run_dir.name}")
        fig.colorbar(im, cax=cap_cax, label="Δ vs baseline")
        stale_banner = ax_cap.text(
            0.5,
            0.5,
            "⚠ CAP STALE",
            transform=ax_cap.transAxes,
            ha="center",
            va="center",
            fontsize=13,
            color="white",
            fontweight="bold",
            zorder=20,
            visible=False,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "#e65100",
                "alpha": 0.9,
                "edgecolor": "white",
            },
        )

        patch_overlay: list[object] = []
        cpg_metric = (
            "Top-4 PPG-corr"
            if self.cpg_extraction == CPG_EXTRACTION_TOP4_PPG_CORR
            else "patch mean"
        )
        ref_bits = []
        if has_ppg:
            ref_bits.append(self.ppg_label)
        if has_serial_ppg:
            ref_bits.append(self.serial_ppg_label)
        ax_trace.set_title(
            f"B · CPG ({cpg_metric}) + {' + '.join(ref_bits)} — last {SIGNAL_WINDOW_S:.0f} s"
            if ref_bits
            else f"B · CPG ({cpg_metric}) — last {SIGNAL_WINDOW_S:.0f} s"
        )
        ax_trace.set_xlabel("Elapsed time (s)")
        ax_trace.set_ylabel("Stacked AC lanes (CPG high-pass ≥0.5 Hz)")
        ax_trace.grid(True, alpha=0.3)
        ax_trace.set_xlim(
            self.finger_detect_delay_s,
            self.finger_detect_delay_s + SIGNAL_WINDOW_S,
        )
        ax_trace.set_ylim(0.0, trace_lane_step())
        quality_banner = None
        if live_quality_active:
            quality_banner = ax_trace.text(
                0.01,
                0.995,
                f"LIVE QUALITY — waiting for {LIVE_WINDOW_S:.0f} s of signal",
                transform=ax_trace.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                fontweight="bold",
                color="white",
                zorder=15,
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": "#607d8b",
                    "edgecolor": "none",
                    "alpha": 0.9,
                },
            )
        # Scores ride at the right-hand end of their own lane: x pinned to the
        # axes edge so they stay put as the window scrolls, y in data units so
        # each stays level with the trace it describes.
        quality_tag_transform = blended_transform_factory(
            ax_trace.transAxes, ax_trace.transData
        )
        quality_tags: dict[str, object] = {}
        cpg_lines: dict[str, object] = {}
        # Bottom lanes: optional comparison PPG, then primary reference above it.
        # FFT / top-4 corr / coach use ppg_tailer (primary reference).
        serial_ppg_line = None
        ppg_line = None
        if has_serial_ppg:
            (serial_ppg_line,) = ax_trace.plot(
                [],
                [],
                lw=1.4,
                color=serial_ppg_color,
                alpha=0.9,
                label=self.serial_ppg_label,
            )
        if has_ppg:
            (ppg_line,) = ax_trace.plot(
                [], [], lw=1.4, color=PPG_COLOR, alpha=0.9, label=self.ppg_label
            )

        ax_fft.set_xlabel("Frequency (bpm)")
        ax_fft.set_ylabel("Normalised PSD")
        ax_fft.set_xlim(*FFT_DISPLAY_BAND_BPM)
        ax_fft.set_ylim(0.0, 1.08)
        ax_fft.grid(True, alpha=0.3)
        ax_fft.set_title(
            "C · Live FFT — CPG vs PPG (peaks align at the true HR)"
            if has_ppg
            else "C · Live FFT — CPG",
            fontsize=10,
        )
        last_cpg_fft: dict[str, np.ndarray] = {}
        last_ppg_fft: list[np.ndarray | None] = [None]

        auto_armed = (
            self.auto_calibrate_s is not None or self.auto_record_s is not None
        )
        if auto_armed:
            initial_status = (
                "Auto streaming — "
                + (
                    f"AE calibrate at {self.auto_calibrate_s:g}s, "
                    if self.auto_calibrate_s is not None
                    else ""
                )
                + (
                    f"record at {self.auto_record_s:g}s"
                    if self.auto_record_s is not None
                    else "waiting"
                )
            )
        elif self.streaming:
            initial_status = (
                "Preview streaming — adjust hand placement; detection is automatic"
            )
        else:
            initial_status = (
                f"Finger detection at t={self.finger_detect_delay_s:.0f}s…"
            )
        trace_status = fig.text(
            0.08,
            0.015 * vs,
            initial_status,
            ha="left",
            va="bottom",
            fontsize=9,
            color="#444444",
        )

        ntc_artists: dict[str, object] = {}
        if ax_ntc is not None:
            ax_ntc.set_title("Live NTC temperatures")
            ax_ntc.set_ylabel("Temperature (°C)")
            ax_ntc.grid(alpha=0.3)
            ax_ntc.set_xlabel("Elapsed seconds (t_s)")

        # --- Real-time pressure-guidance panel ------------------------------ #
        guide_banner = None
        guide_amp_line = None
        guide_pressure_line = None
        guide_target_line = None
        guide_times: list[float] = []
        guide_quality: list[float] = []
        guide_pressure_norm: list[float] = []
        if guide_active:
            # Below the stream/record buttons when those are present.
            banner_y = (
                1.0 - 0.108 * vs if has_stream_buttons else 1.0 - 0.045 * vs
            )
            guide_banner = fig.text(
                0.5,
                banner_y,
                "PLACE FINGER · PRESS GENTLY",
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#c62828", "edgecolor": "none"},
            )
            ax_guide.set_title(
                "D · Pressure coach — PPG amplitude (% of best) vs finger pressure",
                fontsize=10,
            )
            ax_guide.set_xlabel("Elapsed time (s)")
            ax_guide.set_ylabel("Normalised")
            ax_guide.set_ylim(0.0, 1.08)
            ax_guide.grid(True, alpha=0.3)
            ax_guide.axhspan(
                HOLD_QUALITY_FRAC, 1.08, color="#e8f5e9", zorder=0, label="_hold"
            )
            (guide_amp_line,) = ax_guide.plot(
                [], [], lw=1.8, color="#4CAF50", label="PPG amplitude (÷ best)"
            )
            (guide_pressure_line,) = ax_guide.plot(
                [], [], lw=1.4, color="#8e24aa", alpha=0.85, label="Finger pressure (norm.)"
            )
            guide_target_line = ax_guide.axhline(
                np.nan, color="#8e24aa", ls=":", lw=1.2, alpha=0.8, label="Best-amp pressure"
            )
            self._guide_legend_ppg = ax_guide.legend(
                loc="upper left", fontsize="x-small", ncol=3
            )

        # --- HR-band per-region coach artists (built lazily on detection) --- #
        # A line per region on ax_guide (that region's HR-band amplitude ÷ its
        # own best), plus a coloured instruction label pinned to each patch on
        # the capacitance map. Rolling per-region history feeds the lines.
        region_guide_lines: dict[str, object] = {}
        region_guide_labels: dict[str, object] = {}
        region_guide_hist: dict[str, tuple[list[float], list[float]]] = {}

        # Live mode switch: flip between the global PPG-amplitude coach and the
        # per-region HR-band coach without restarting the session.
        mode_radio = None
        if guide_active:
            radio_ax = fig.add_axes([0.855, 1.0 - 0.095 * vs, 0.135, 0.085 * vs])
            radio_ax.set_navigate(False)
            radio_ax.set_zorder(200)
            mode_labels = ("PPG amplitude", "HR-band / finger")
            self._guide_mode_labels = mode_labels
            active_idx = 1 if self._guide_mode == GUIDANCE_MODE_HRBAND else 0
            mode_radio = RadioButtons(radio_ax, mode_labels, active=active_idx)
            self._guide_mode_radio = mode_radio  # keep a ref so it isn't GC'd
            for txt in mode_radio.labels:
                txt.set_fontsize(8)
            radio_ax.set_title("Coach mode", fontsize=8)

            def on_mode(label: str) -> None:
                self._guide_mode = (
                    GUIDANCE_MODE_HRBAND
                    if label == mode_labels[1]
                    else GUIDANCE_MODE_PPG
                )

            mode_radio.on_clicked(on_mode)

        def ppg_snapshot() -> tuple[list[float], list[float]]:
            if self.ppg_tailer is None:
                return [], []
            green = self.ppg_tailer.traces.get("green")
            if green is None or not green.x:
                return [], []
            return green.x, green.y

        def serial_ppg_snapshot() -> tuple[list[float], list[float]]:
            if self.serial_ppg_tailer is None:
                return [], []
            green = self.serial_ppg_tailer.traces.get("green")
            if green is None or not green.x:
                return [], []
            return green.x, green.y

        def reference_lane_count() -> int:
            return (1 if ppg_line is not None else 0) + (
                1 if serial_ppg_line is not None else 0
            )

        def redraw_patch_overlay() -> None:
            for artist in patch_overlay:
                try:
                    artist.remove()
                except ValueError:
                    pass
            patch_overlay.clear()
            if not self.finger_patches:
                return
            for patch in self.finger_patches:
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
                ax_cap.add_patch(rect)
                patch_overlay.append(rect)
                label = ax_cap.text(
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

        def assign_trace_lanes() -> None:
            """Give every region its own stacked lane; reference PPG(s) at the bottom.

            Optional serial MAX30101 is the lowest lane; camera/reference PPG sits
            just above it. Fingers read top-to-bottom in detection order
            (thumb → little). Y ticks name/colour each lane (no legend).
            """
            patches = [
                patch for patch in (self.finger_patches or []) if not patch.is_palm
            ]
            step = trace_lane_step()
            first_cpg_lane = reference_lane_count()
            self.cpg_lane_centers = {
                patch.name: TRACE_LANE_HALF_H
                + (first_cpg_lane + len(patches) - 1 - index) * step
                for index, patch in enumerate(patches)
            }
            lanes = [
                (self.cpg_lane_centers[patch.name], patch.name,
                 self.patch_colors.get(patch.name, "C0"))
                for patch in patches
            ]
            lane_i = 0
            if serial_ppg_line is not None:
                lanes.append(
                    (TRACE_LANE_HALF_H + lane_i * step, self.serial_ppg_label, serial_ppg_color)
                )
                lane_i += 1
            if ppg_line is not None:
                lanes.append(
                    (TRACE_LANE_HALF_H + lane_i * step, self.ppg_label, PPG_COLOR)
                )
            lanes.sort(key=lambda lane: lane[0])
            ax_trace.set_yticks([center for center, _name, _color in lanes])
            ax_trace.set_yticklabels(
                [name for _center, name, _color in lanes], fontsize=8
            )
            for tick_label, (_center, _name, color) in zip(
                ax_trace.get_yticklabels(), lanes
            ):
                tick_label.set_color(color)
                tick_label.set_fontweight("bold")

        if reference_lane_count() > 0:
            assign_trace_lanes()

        def maybe_detect_fingers(display_grid: np.ndarray) -> None:
            if self.dynamic_finger_detection and not self.finger_detection_locked:
                elapsed_s = self.cap_tailer.elapsed_s
                if elapsed_s - self._last_dynamic_detection_s < 0.5:
                    return
                self._last_dynamic_detection_s = elapsed_s
                detected = detect_finger_patches(
                    display_grid.astype(np.float64)
                    if self.bipolar_contact
                    else np.abs(display_grid).astype(np.float64),
                    self.finger_patch_size,
                    bipolar_contact=self.bipolar_contact,
                )
                if not detected:
                    if self.finger_patches:
                        self.finger_patches = None
                        self.cpg_times.clear()
                        self.cpg_raw.clear()
                        self.cpg_pixel_raw.clear()
                        self.cpg_pixel_cols.clear()
                        self.cpg_selection.clear()
                        self._last_selection_t.clear()
                        self.live_quality.clear()
                        refresh_quality_tags({})
                        self._last_consumed_t = -1.0
                        for line in cpg_lines.values():
                            line.set_data([], [])
                        assign_trace_lanes()
                        redraw_patch_overlay()
                    trace_status.set_text(
                        f"t={elapsed_s:.1f}s · no touch region detected; adjust hand placement"
                    )
                    return
                previous_signature = tuple(
                    (
                        patch.name,
                        patch.kind,
                        patch.y_min,
                        patch.y_max,
                        patch.x_min,
                        patch.x_max,
                    )
                    for patch in (self.finger_patches or [])
                )
                detected_signature = tuple(
                    (
                        patch.name,
                        patch.kind,
                        patch.y_min,
                        patch.y_max,
                        patch.x_min,
                        patch.x_max,
                    )
                    for patch in detected
                )
                if detected_signature != previous_signature:
                    # Pixel histories and cpg_times must always have identical
                    # lengths for interpolation. A moving patch changes its
                    # pixel labels, so begin a fresh preview history instead of
                    # combining samples from two physical locations.
                    self.cpg_times.clear()
                    self.cpg_raw.clear()
                    self.cpg_pixel_raw.clear()
                    self.cpg_pixel_cols.clear()
                    self.cpg_selection.clear()
                    self._last_selection_t.clear()
                    self.live_quality.clear()
                    refresh_quality_tags({})
                    self._last_consumed_t = -1.0
                    active_names = {patch.name for patch in detected}
                    for name, line in cpg_lines.items():
                        if name not in active_names:
                            line.set_data([], [])
                self.finger_patches = detected
                self.finger_detect_attempted = True
                self.finger_detected_at_s = elapsed_s
                for index, patch in enumerate(detected):
                    self.patch_colors.setdefault(patch.name, f"C{index % 10}")
                    self.cpg_raw.setdefault(patch.name, [])
                    if (
                        self.cpg_extraction == CPG_EXTRACTION_TOP4_PPG_CORR
                        and not patch.is_palm
                    ):
                        self.cpg_pixel_cols[patch.name] = [
                            label for _y, _x, label in patch.pixel_coords()
                        ]
                        self.cpg_pixel_raw.setdefault(patch.name, {})
                    if not patch.is_palm and patch.name not in cpg_lines:
                        (line,) = ax_trace.plot(
                            [],
                            [],
                            lw=1.4,
                            color=self.patch_colors[patch.name],
                            label=patch.name,
                        )
                        cpg_lines[patch.name] = line
                assign_trace_lanes()
                redraw_patch_overlay()
                names = ", ".join(patch.name for patch in detected)
                trace_status.set_text(
                    f"Preview detection: {len(detected)} region(s) ({names}) — "
                    "adjust hand or start recording to lock"
                )
                return
            if self.finger_detect_attempted:
                return
            # Accumulate the hand footprint until the detection instant.
            if self._detect_footprint_sum is None:
                seed = (
                    display_grid.astype(np.float64)
                    if self.bipolar_contact
                    else np.abs(display_grid).astype(np.float64)
                )
                self._detect_footprint_sum = seed
            else:
                self._detect_footprint_sum += (
                    display_grid if self.bipolar_contact else np.abs(display_grid)
                )
            self._detect_footprint_n += 1
            if self.cap_tailer.elapsed_s < self.finger_detect_delay_s:
                return
            self.finger_detect_attempted = True
            footprint = (
                self._detect_footprint_sum / max(self._detect_footprint_n, 1)
                if self._detect_footprint_sum is not None
                else display_grid
            )
            # detect_finger_patches names fingers anatomically (thumb→little
            # along the finger axis, thumb at the widest-web end) and palms as
            # palms, so the detected names are used as-is.
            self.finger_patches = detect_finger_patches(
                footprint,
                self.finger_patch_size,
                bipolar_contact=self.bipolar_contact,
            )
            if not self.finger_patches:
                trace_status.set_text(
                    f"t={self.cap_tailer.elapsed_s:.1f}s · no touch region detected"
                )
                print(
                    f"t={self.cap_tailer.elapsed_s:.1f}s: no touch regions detected"
                )
                return
            self.finger_detected_at_s = self.cap_tailer.elapsed_s
            for index, patch in enumerate(self.finger_patches):
                self.patch_colors[patch.name] = f"C{index % 10}"
                self.cpg_raw.setdefault(patch.name, [])
                if self.cpg_extraction == CPG_EXTRACTION_TOP4_PPG_CORR and not patch.is_palm:
                    self.cpg_pixel_cols[patch.name] = [
                        label for _y, _x, label in patch.pixel_coords()
                    ]
                    self.cpg_pixel_raw.setdefault(patch.name, {})
                if not patch.is_palm:
                    (line,) = ax_trace.plot(
                        [],
                        [],
                        lw=1.4,
                        color=self.patch_colors[patch.name],
                        label=patch.name,
                    )
                    cpg_lines[patch.name] = line
            assign_trace_lanes()
            redraw_patch_overlay()
            names = ", ".join(patch.name for patch in self.finger_patches)
            popup_note = ""
            if self.enable_pixel_stream:
                popup_note = (
                    f"  |  per-pixel window at t="
                    f"{self.finger_detected_at_s + FINGER_PIXEL_STREAM_DELAY_AFTER_DETECT_S:.0f}s"
                )
            trace_status.set_text(f"Detected {len(self.finger_patches)} finger(s): {names}{popup_note}")
            print(
                f"t={self.cap_tailer.elapsed_s:.1f}s: auto-detected "
                f"{len(self.finger_patches)} finger region(s) ({names})"
            )

        def accumulate_cpg(display_grid: np.ndarray, elapsed_s: float) -> None:
            if not self.finger_patches:
                return
            if elapsed_s < self.finger_detect_delay_s:
                return
            if elapsed_s <= self._last_consumed_t:
                return
            self._last_consumed_t = elapsed_s
            self.cpg_times.append(elapsed_s)

            ppg_t: list[float] = []
            ppg_v: list[float] = []
            if self.ppg_tailer is not None:
                green = self.ppg_tailer.traces.get("green")
                if green and green.x:
                    ppg_t, ppg_v = green.x, green.y

            for patch in self.finger_patches:
                # Palms use the mask-restricted mean (the bounding box holds
                # many non-contact pixels); the per-pixel top-4 path is finger-only.
                if patch.is_palm:
                    self.cpg_raw[patch.name].append(float(patch.mean(display_grid)))
                    continue
                if self.cpg_extraction == CPG_EXTRACTION_TOP4_PPG_CORR:
                    pixel_cols = self.cpg_pixel_cols.setdefault(
                        patch.name,
                        [label for _y, _x, label in patch.pixel_coords()],
                    )
                    pixel_raw = self.cpg_pixel_raw.setdefault(patch.name, {})
                    for y, x, label in patch.pixel_coords():
                        pixel_raw.setdefault(label, []).append(float(display_grid[y, x]))

                    last_pick = self._last_selection_t.get(patch.name, -1e9)
                    reselected = False
                    if (
                        ppg_t
                        and (elapsed_s - last_pick) >= STRATEGY_SELECTION_REFRESH_S
                        and len(self.cpg_times) >= 4
                    ):
                        selection = refresh_top4_ppg_corr_selection(
                            self.cpg_times,
                            pixel_raw,
                            pixel_cols,
                            ppg_times=ppg_t,
                            ppg_values=ppg_v,
                        )
                        if selection is not None:
                            self.cpg_selection[patch.name] = selection
                            self._last_selection_t[patch.name] = elapsed_s
                            reselected = True

                    # When the pixel set changes, a naive incremental append makes
                    # the raw signal step between the old and new pixel means, and
                    # the band-pass turns each step into a spurious bump (~every 5 s).
                    # Rebuilding the whole history from stored per-pixel data with the
                    # current selection keeps the displayed window internally
                    # consistent, so there is no discontinuity to ring.
                    if reselected:
                        self.cpg_raw[patch.name] = rebuild_top4_history(
                            pixel_raw,
                            pixel_cols,
                            self.cpg_selection.get(patch.name),
                            bipolar_contact=patch.bipolar_contact,
                        )
                    else:
                        value = top4_ppg_corr_sample(
                            patch,
                            display_grid,
                            self.cpg_selection.get(patch.name),
                            pixel_cols,
                        )
                        self.cpg_raw[patch.name].append(value)
                else:
                    self.cpg_raw[patch.name].append(float(patch.mean(display_grid)))

        def update_trace_panel(latest_t: float) -> tuple[dict[str, float], float]:
            hrs: dict[str, float] = {}
            ppg_hr = float("nan")
            x_lo = max(self.finger_detect_delay_s, latest_t - SIGNAL_WINDOW_S)
            x_hi = latest_t
            ax_trace.set_xlim(x_lo, max(x_hi, self.finger_detect_delay_s + 1.0))

            trace_patches = [
                patch for patch in (self.finger_patches or []) if not patch.is_palm
            ]
            if not trace_patches and ppg_line is None and serial_ppg_line is None:
                ax_trace.set_ylim(0.0, trace_lane_step())
                return hrs, ppg_hr

            step = trace_lane_step()
            n_ref = reference_lane_count()
            n_lanes = max(1, len(trace_patches) + n_ref)
            ax_trace.set_ylim(0.0, n_lanes * step + TRACE_LANE_GAP * 0.5)
            default_lane = TRACE_LANE_HALF_H + n_ref * step

            finger_data: list[tuple[FingerPatch, np.ndarray, np.ndarray, float]] = []
            for patch in trace_patches:
                result = process_cpg_history(
                    self.cpg_times,
                    self.cpg_raw.get(patch.name, []),
                    band=None,
                    hp_cutoff_hz=PPG_HP_CUTOFF_HZ,
                    window_s=SIGNAL_WINDOW_S,
                    end_t=latest_t,
                    t_min=self.finger_detect_delay_s,
                )
                if result is None:
                    continue
                t_uniform, ac, hr_bpm = result
                finger_data.append((patch, t_uniform, ac, hr_bpm))

            recent_finger_ac = []
            for _patch, t_uniform, ac, _hr_bpm in finger_data:
                recent = ac[t_uniform >= latest_t - TRACE_SCALE_WINDOW_S]
                recent = recent[np.isfinite(recent)]
                if recent.size:
                    recent_finger_ac.append(recent)
            if recent_finger_ac:
                combined = np.concatenate(recent_finger_ac)
                cpg_scale = max(float(np.max(np.abs(combined))), 1e-9)
            else:
                cpg_scale = 1e-9

            for patch, t_uniform, ac, hr_bpm in finger_data:
                line = cpg_lines.get(patch.name)
                if line is not None:
                    lane = self.cpg_lane_centers.get(patch.name, default_lane)
                    # Scale all fingers from the shared recent 10 s peak so
                    # relative amplitudes remain comparable. Clip older motion
                    # still visible in the 30 s window to its lane boundaries.
                    normalised = np.clip(ac / cpg_scale, -1.0, 1.0)
                    line.set_data(
                        t_uniform,
                        lane + normalised * TRACE_LANE_HALF_H,
                    )
                last_cpg_fft[patch.name] = trailing_fft_segment(
                    t_uniform, ac, window_s=FFT_WINDOW_S
                )
                hrs[patch.name] = hr_bpm

            def _plot_ref_lane(line, times, values, lane_center, *, for_fft: bool) -> float:
                hr = float("nan")
                result = process_cpg_history(
                    times,
                    values,
                    band=None,
                    hp_cutoff_hz=PPG_HP_CUTOFF_HZ,
                    window_s=SIGNAL_WINDOW_S,
                    end_t=latest_t,
                    t_min=self.finger_detect_delay_s,
                )
                if result is None:
                    line.set_data([], [])
                    if for_fft:
                        last_ppg_fft[0] = None
                    return hr
                t_uniform, ac, hr = result
                recent = ac[t_uniform >= latest_t - TRACE_SCALE_WINDOW_S]
                finite = recent[np.isfinite(recent)]
                scale = (
                    max(float(np.max(np.abs(finite))), 1e-9) if finite.size else 1e-9
                )
                line.set_data(
                    t_uniform,
                    lane_center + np.clip(ac / scale, -1.0, 1.0) * TRACE_LANE_HALF_H,
                )
                if for_fft:
                    last_ppg_fft[0] = trailing_fft_segment(
                        t_uniform, ac, window_s=FFT_WINDOW_S
                    )
                return hr

            lane_i = 0
            if serial_ppg_line is not None:
                ser_t, ser_v = serial_ppg_snapshot()
                _plot_ref_lane(
                    serial_ppg_line,
                    ser_t,
                    ser_v,
                    TRACE_LANE_HALF_H + lane_i * step,
                    for_fft=False,
                )
                lane_i += 1
            if ppg_line is not None:
                ppg_t, ppg_v = ppg_snapshot()
                ppg_hr = _plot_ref_lane(
                    ppg_line,
                    ppg_t,
                    ppg_v,
                    TRACE_LANE_HALF_H + lane_i * step,
                    for_fft=True,
                )

            return hrs, ppg_hr

        def update_fft() -> None:
            trace_patches = [
                patch for patch in (self.finger_patches or []) if not patch.is_palm
            ]
            if not trace_patches and last_ppg_fft[0] is None:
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
            for patch in trace_patches:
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
                    ax_fft.plot(bpm, norm, color=PPG_COLOR, lw=2.0, alpha=0.85, label="PPG")
                    hr_ppg = dominant_hr(bpm, norm)
                    if np.isfinite(hr_ppg):
                        ax_fft.axvline(hr_ppg, color=PPG_COLOR, ls="--", lw=1.4, alpha=0.9)
                        hr_bits.append(f"PPG {hr_ppg:.0f}")
                    drew = True

            title = "C · Live PSD — CPG vs PPG" if has_ppg else "C · Live PSD — CPG"
            if hr_bits:
                title += f"  ({' · '.join(hr_bits)} bpm)"
            ax_fft.set_title(title, fontsize=10)
            if drew:
                ax_fft.legend(loc="upper right", fontsize="x-small", ncol=3)

        def live_quality_inputs(patch) -> tuple[np.ndarray, np.ndarray] | None:
            """This region's trailing per-pixel history, aligned with cpg_times."""
            columns = self.cpg_pixel_cols.get(patch.name) or []
            history = self.cpg_pixel_raw.get(patch.name) or {}
            if not columns or not history:
                return None
            # A patch re-detected mid-preview can leave one pixel column a sample
            # short of the others, and interpolation needs equal lengths.
            usable = min(
                [len(self.cpg_times)]
                + [len(history.get(column, ())) for column in columns]
            )
            if usable < 2:
                return None
            times = np.asarray(self.cpg_times[:usable], dtype=float)
            first = int(np.searchsorted(times, times[-1] - LIVE_WINDOW_S))
            return times[first:], np.column_stack(
                [
                    np.asarray(history[column][first:usable], dtype=float)
                    for column in columns
                ]
            )

        def refresh_quality_tags(scores: dict[str, dict[str, object]]) -> None:
            """Draw each region's score at the end of its lane; hide the rest."""
            for name, row in scores.items():
                tag = quality_tags.get(name)
                if tag is None:
                    tag = ax_trace.text(
                        0.0,
                        0.0,
                        "",
                        transform=quality_tag_transform,
                        ha="right",
                        va="center",
                        fontsize=10,
                        fontweight="bold",
                        zorder=14,
                        bbox={
                            "boxstyle": "round,pad=0.22",
                            "facecolor": "white",
                            "alpha": 0.85,
                        },
                    )
                    quality_tags[name] = tag
                color = SCORE_COLORS.get(str(row["quality_label"]), "#444444")
                tag.set_position((0.988, self.cpg_lane_centers.get(name, 0.0)))
                tag.set_text(f"{float(row['quality_score']):.0f}")
                tag.set_color(color)
                bbox = tag.get_bbox_patch()
                if bbox is not None:
                    bbox.set_edgecolor(color)
                tag.set_visible(True)
            for name, tag in quality_tags.items():
                if name not in scores:
                    tag.set_visible(False)

        def update_live_quality(latest_t: float) -> None:
            if not live_quality_active or quality_banner is None:
                return
            now = time.monotonic()
            if now - self._last_live_quality_mono < LIVE_UPDATE_S:
                return
            self._last_live_quality_mono = now

            raw_ppg_t, raw_ppg_v = ppg_snapshot()
            if len(raw_ppg_t) < 2:
                return
            ppg_t = np.asarray(raw_ppg_t, dtype=float)
            ppg_v = np.asarray(raw_ppg_v, dtype=float)

            # Rebuilt rather than updated in place, so a region that drops out
            # loses its stale number instead of showing a frozen one.
            scores: dict[str, dict[str, object]] = {}
            for patch in self.finger_patches or []:
                if patch.is_palm:
                    continue
                inputs = live_quality_inputs(patch)
                if inputs is None:
                    continue
                row = score_window(*inputs, ppg_t, ppg_v, end_s=latest_t)
                if row is not None:
                    scores[patch.name] = {
                        "region_name": patch.name,
                        "region_kind": patch.kind,
                        **row,
                    }
            self.live_quality = scores
            refresh_quality_tags(scores)
            if not scores:
                return

            self.live_quality_overall = overall_quality(list(scores.values()))
            label = str(self.live_quality_overall["overall_label"])
            quality_banner.set_text(
                f"LIVE QUALITY {float(self.live_quality_overall['overall_score']):.0f}"
                f"/100 ({label})  ·  last {LIVE_WINDOW_S:.0f} s  ·  motion "
                f"{float(self.live_quality_overall['mean_motion_percent']):.0f}%"
            )
            bbox = quality_banner.get_bbox_patch()
            if bbox is not None:
                bbox.set_facecolor(SCORE_COLORS.get(label, "#607d8b"))

        def update_ntc() -> None:
            if self.ntc_tailer is None or ax_ntc is None:
                return
            if not self.ntc_tailer.poll():
                return
            plot_ys: list[float] = []
            latest_ntc_t = 0.0
            for name, trace in self.ntc_tailer.traces.items():
                if not trace.x:
                    continue
                latest_ntc_t = max(latest_ntc_t, trace.x[-1])
                plot_ys.extend(trace.y)
                color = getattr(trace, "color", None)
                if name not in ntc_artists:
                    kwargs = {"label": name, "linewidth": 1}
                    if color:
                        kwargs["color"] = color
                    (artist,) = ax_ntc.plot(trace.x, trace.y, **kwargs)
                    ntc_artists[name] = artist
                    ax_ntc.legend(loc="upper right", fontsize="small")
                else:
                    ntc_artists[name].set_data(trace.x, trace.y)
            if plot_ys:
                y_pad = max(0.05, (max(plot_ys) - min(plot_ys)) * 0.12)
                ax_ntc.set_ylim(min(plot_ys) - y_pad, max(plot_ys) + y_pad)
            if latest_ntc_t > 0:
                start = max(0.0, latest_ntc_t - SIGNAL_WINDOW_S)
                ax_ntc.set_xlim(start, max(latest_ntc_t, start + 1.0))

        def maybe_open_pixel_stream_windows() -> None:
            if not self.enable_pixel_stream or not self.finger_patches:
                return
            if self.pixel_stream_opened:
                return
            if self.finger_detected_at_s is None:
                return
            open_at = self.finger_detected_at_s + FINGER_PIXEL_STREAM_DELAY_AFTER_DETECT_S
            if self.cap_tailer.elapsed_s < open_at:
                return
            self.pixel_stream_opened = True
            # Per-pixel lanes only make sense for small finger patches; a palm
            # bounding box has hundreds of pixels, so exclude palms here.
            stream_patches = [p for p in self.finger_patches if not p.is_palm]
            if not stream_patches:
                return
            self.pixel_stream_windows = FingerPixelStreamWindows(
                self.run_dir,
                color_max=self.color_max,
                ppg_tailer=self.ppg_tailer,
                ppg_x_is_elapsed=True,
            )
            self.pixel_stream_windows.open(stream_patches)
            names = ", ".join(patch.name for patch in stream_patches)
            print(
                f"t={self.cap_tailer.elapsed_s:.1f}s: opened per-pixel stream window(s) "
                f"for {len(self.finger_patches)} finger(s) ({names})"
            )
            trace_status.set_text(f"Streaming per-pixel for: {names}")

        def update_pixel_stream_windows(
            display_grid: np.ndarray,
            *,
            elapsed_s: float,
            frame_count: int,
        ) -> None:
            if not self.enable_pixel_stream:
                return
            maybe_open_pixel_stream_windows()
            if self.pixel_stream_windows is None:
                return
            self.pixel_stream_windows.update(display_grid, elapsed_s, frame_count)
            self.pixel_stream_windows.prune_closed()

        def update_pixel_stream_ppg() -> None:
            if not self.enable_pixel_stream or self.pixel_stream_windows is None:
                return
            self.pixel_stream_windows.update_ppg()

        def current_ppg_amplitude(latest_t: float) -> float:
            ppg_t, ppg_v = ppg_snapshot()
            if not ppg_t:
                return float("nan")
            result = process_cpg_history(
                ppg_t,
                ppg_v,
                band=GUIDANCE_AMP_BAND_HZ,
                window_s=GUIDANCE_AMP_WINDOW_S,
                end_t=latest_t,
                t_min=None,
            )
            if result is None:
                return float("nan")
            _, ac, _ = result
            return robust_amplitude(ac)

        def set_guide_mode_artists() -> None:
            """Show only the artists belonging to the currently selected mode."""
            ppg_mode = self._guide_mode == GUIDANCE_MODE_PPG
            for art in (guide_amp_line, guide_pressure_line):
                if art is not None:
                    art.set_visible(ppg_mode)
            if guide_target_line is not None and not ppg_mode:
                guide_target_line.set_visible(False)
            legend = getattr(self, "_guide_legend_ppg", None)
            if legend is not None:
                legend.set_visible(ppg_mode)
            for line in region_guide_lines.values():
                line.set_visible(not ppg_mode)
            for lbl in region_guide_labels.values():
                lbl.set_visible(not ppg_mode)

        def update_guidance_ppg(latest_t: float) -> None:
            grid = self.cap_tailer.latest_grid
            if grid is None or latest_t <= 0:
                return
            pressure = estimate_pressure(grid)
            amplitude = current_ppg_amplitude(latest_t)
            state = guide.update(latest_t, pressure, amplitude)

            detail_suffix = f"  ({state.detail})" if state.detail else ""
            guide_banner.set_text(f"{state.symbol}   {state.message}{detail_suffix}")
            patch = guide_banner.get_bbox_patch()
            if patch is not None:
                patch.set_facecolor(state.color)

            guide_times.append(latest_t)
            guide_quality.append(state.quality)
            guide_pressure_norm.append(state.pressure_norm)
            cutoff = latest_t - GUIDANCE_DISPLAY_WINDOW_S
            while guide_times and guide_times[0] < cutoff:
                guide_times.pop(0)
                guide_quality.pop(0)
                guide_pressure_norm.pop(0)

            guide_amp_line.set_data(guide_times, guide_quality)
            guide_pressure_line.set_data(guide_times, guide_pressure_norm)
            if np.isfinite(state.target_norm):
                guide_target_line.set_ydata([state.target_norm, state.target_norm])
                guide_target_line.set_visible(True)
            else:
                guide_target_line.set_visible(False)
            x_lo = max(0.0, latest_t - GUIDANCE_DISPLAY_WINDOW_S)
            ax_guide.set_xlim(x_lo, max(latest_t, x_lo + 1.0))

            detail = f"  ({state.detail})" if state.detail else ""
            ax_guide.set_title(
                "D · Pressure coach [PPG amplitude] — % of best vs finger pressure"
                + detail,
                fontsize=10,
            )

        def ensure_region_guide_artists() -> None:
            """One HR-band curve on the coach panel + one instruction tag per patch."""
            for patch in (
                patch
                for patch in (self.finger_patches or [])
                if not patch.is_palm
            ):
                if patch.name in region_guide_lines:
                    continue
                color = self.patch_colors.get(patch.name, "C0")
                (line,) = ax_guide.plot([], [], lw=1.6, color=color, label=patch.name)
                line.set_visible(self._guide_mode == GUIDANCE_MODE_HRBAND)
                region_guide_lines[patch.name] = line
                region_guide_hist[patch.name] = ([], [])
                tag = ax_cap.text(
                    patch.x_max + 0.4,
                    (patch.y_min + patch.y_max) / 2.0,
                    "",
                    ha="left",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color=color,
                    zorder=13,
                    bbox={
                        "boxstyle": "round,pad=0.2",
                        "facecolor": "white",
                        "edgecolor": color,
                        "alpha": 0.85,
                    },
                )
                tag.set_visible(self._guide_mode == GUIDANCE_MODE_HRBAND)
                region_guide_labels[patch.name] = tag

        def update_guidance_hrband(latest_t: float) -> None:
            grid = self.cap_tailer.latest_grid
            finger_patches = [
                patch for patch in (self.finger_patches or []) if not patch.is_palm
            ]
            if grid is None or latest_t <= 0 or not finger_patches:
                guide_banner.set_text("…   HR-BAND COACH · WAITING FOR FINGERS")
                patch = guide_banner.get_bbox_patch()
                if patch is not None:
                    patch.set_facecolor("#607d8b")
                return
            ensure_region_guide_artists()
            # Same HR the perfusion map uses: the reference camera-PPG peak, so
            # every region is scored against the true cardiac frequency.
            f_hr = self._latest_ppg_hr_bpm / 60.0

            cutoff = latest_t - GUIDANCE_DISPLAY_WINDOW_S
            summary_bits: list[str] = []
            for patch in finger_patches:
                pressure = estimate_pressure(patch.crop(grid))
                amplitude = hr_band_amplitude(
                    self.cpg_times,
                    self.cpg_raw.get(patch.name, []),
                    f_hr,
                    GUIDANCE_HRBAND_HALF_HZ,
                )
                state = region_guides.update(patch.name, latest_t, pressure, amplitude)

                times, quality = region_guide_hist[patch.name]
                times.append(latest_t)
                quality.append(state.quality)
                while times and times[0] < cutoff:
                    times.pop(0)
                    quality.pop(0)
                region_guide_lines[patch.name].set_data(times, quality)

                tag = region_guide_labels[patch.name]
                tag.set_text(f"{state.symbol} {patch.name}")
                tag.set_color(state.color)
                bbox = tag.get_bbox_patch()
                if bbox is not None:
                    bbox.set_edgecolor(state.color)
                summary_bits.append(f"{patch.name}:{state.symbol}")

            guide_banner.set_text("HR-BAND COACH · follow the per-finger arrows on the map")
            bbox = guide_banner.get_bbox_patch()
            if bbox is not None:
                bbox.set_facecolor("#00695c")

            x_lo = max(0.0, latest_t - GUIDANCE_DISPLAY_WINDOW_S)
            ax_guide.set_xlim(x_lo, max(latest_t, x_lo + 1.0))
            summary = "  ".join(summary_bits)
            ax_guide.set_title(
                "D · Pressure coach [HR-band / finger] — each region ÷ its own best"
                f"   {summary}",
                fontsize=10,
            )

        def update_guidance(latest_t: float) -> None:
            if guide is None or ax_guide is None:
                return
            set_guide_mode_artists()
            if self._guide_mode == GUIDANCE_MODE_HRBAND:
                update_guidance_hrband(latest_t)
            else:
                update_guidance_ppg(latest_t)

        def update() -> None:
            new_frames = self.cap_tailer.poll_completed_frames()
            latest_t = self.cap_tailer.elapsed_s
            if self.ppg_tailer is not None:
                self.ppg_tailer.poll()
                green = self.ppg_tailer.traces.get("green")
                if green and green.x:
                    latest_t = max(latest_t, green.x[-1])
            if self.serial_ppg_tailer is not None:
                self.serial_ppg_tailer.poll()
                serial_green = self.serial_ppg_tailer.traces.get("green")
                if serial_green and serial_green.x:
                    latest_t = max(latest_t, serial_green.x[-1])

            if new_frames:
                for grid, frame_count, elapsed_s in new_frames:
                    self._note_cap_frame(grid)
                    latest_t = max(latest_t, elapsed_s)
                    maybe_detect_fingers(grid)
                    accumulate_cpg(grid, elapsed_s)
                    update_pixel_stream_windows(
                        grid,
                        elapsed_s=elapsed_s,
                        frame_count=frame_count,
                    )

                latest_grid, frame_count, elapsed_s = new_frames[-1]
                latest_t = max(latest_t, elapsed_s)
                im.set_data(latest_grid)
                fvmin, fvmax = symmetric_limits(latest_grid, self.color_max)
                im.set_norm(mcolors.TwoSlopeNorm(vmin=fvmin, vcenter=0, vmax=fvmax))
                stale_active = self._cap_stale_active()
                stale_banner.set_visible(stale_active)
                if stale_active:
                    stale_banner.set_text(self._cap_stale_message())
                stale_note = (
                    f"  |  ⚠ STALE×{self._cap_stale_streak + 1}"
                    if stale_active
                    else ""
                )
                if not self.finger_detect_attempted:
                    remaining = max(0.0, self.finger_detect_delay_s - elapsed_s)
                    cap_title.set_text(
                        f"A · Live capacitance Δ — {self.run_dir.name}  |  "
                        f"detecting finger in {remaining:.0f}s{stale_note}"
                    )
                else:
                    cap_title.set_text(
                        f"A · Live capacitance Δ — {self.run_dir.name}  |  "
                        f"frame {frame_count}  |  t={elapsed_s:.2f}s{stale_note}"
                    )
                fig.canvas.draw_idle()

            if latest_t > 0:
                hrs, ppg_hr = update_trace_panel(latest_t)
                if np.isfinite(ppg_hr):
                    self._latest_ppg_hr_bpm = ppg_hr
                update_fft()
                update_live_quality(latest_t)
                if self.finger_patches:
                    def hr_label(name: str) -> str:
                        hr = hrs.get(name)
                        return (
                            f"{name} {hr:.0f}"
                            if hr is not None and np.isfinite(hr)
                            else f"{name} —"
                        )

                    trace_patches = [
                        patch for patch in self.finger_patches if not patch.is_palm
                    ]
                    hr_summary = " · ".join(hr_label(p.name) for p in trace_patches)
                    ppg_note = f" · PPG {ppg_hr:.0f} bpm" if np.isfinite(ppg_hr) else ""
                    stale_flag = (
                        f"  |  ⚠ CAP STALE ({self._cap_stale_streak + 1} identical)"
                        if self._cap_stale_active()
                        else ""
                    )
                    base = trace_status.get_text().split("  |  ")[0]
                    if trace_patches and ("Detected" in base or "Streaming" in base):
                        trace_status.set_text(
                            f"{base}  |  {hr_summary} bpm{ppg_note}{stale_flag}"
                        )

            update_ntc()
            update_pixel_stream_ppg()
            update_guidance(latest_t)

        if auto_armed:
            # t=0 is the instant the viewer is fully built, just before it shows.
            auto_t0 = (
                time.monotonic()
                if self.auto_clock_t0 is None
                else float(self.auto_clock_t0)
            )
            if self.start_streaming_callback is not None and not self.streaming:
                started = self.start_streaming_callback()
                if started is not False:
                    self.streaming = True
                    self.finger_detection_locked = False
                    if stream_btn is not None:
                        stream_btn.label.set_text("Stop Streaming")
                    if record_btn is not None:
                        record_btn.set_active(True)
                    trace_status.set_text(initial_status)
            auto_calibrated = [False]
            auto_recorded = [False]
            auto_calibrate_warned = [False]

            def auto_tick() -> None:
                if self.stop_event.is_set():
                    self._auto_timer.stop()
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
                        print(
                            "Auto: camera stream not ready — retrying AE calibration."
                        )
                        auto_calibrate_warned[0] = True
                if (
                    self.auto_record_s is not None
                    and not auto_recorded[0]
                    and elapsed + 1e-6 >= self.auto_record_s
                ):
                    begin = getattr(self, "_begin_recording", None)
                    if begin is not None:
                        begin(require_patches=False)
                    elif self.start_recording_callback is not None:
                        self.start_recording_callback()
                        self.recording = True
                        self.finger_detection_locked = True
                    auto_recorded[0] = True
                if (
                    (self.auto_calibrate_s is None or auto_calibrated[0])
                    and (self.auto_record_s is None or auto_recorded[0])
                ):
                    self._auto_timer.stop()

            self._auto_timer = fig.canvas.new_timer(interval=200)
            self._auto_timer.add_callback(auto_tick)
            self._auto_timer.start()

        fig.show()
        try:
            while plt.fignum_exists(fig.number):
                if self.stop_event.is_set():
                    plt.close(fig)
                    break
                update()
                plt.pause(self.refresh_ms / 1000.0)
        finally:
            if not self.stop_event.is_set():
                self.stop_event.set()
            self.label_panel.save()

    def _show_contact_viewer(self) -> None:
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        from matplotlib.patches import Circle, Ellipse, Rectangle
        from matplotlib.widgets import Button, TextBox

        cmap = build_rwgb_colormap()
        grid = np.zeros((ROWS, COLS), dtype=np.float32)
        vmin, vmax = symmetric_limits(grid, self.color_max)
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

        contact_trace_ratio = 0.75 if self.contact_detect_enabled else 0.0
        ntc_ratio = 0.9 if self.ntc_tailer is not None else 0.0
        ppg_ratio = 1.2 if self.ppg_tailer is not None else 0.0
        height_ratios = [3.5]
        if self.contact_detect_enabled:
            height_ratios.append(contact_trace_ratio)
        if self.ntc_tailer is not None:
            height_ratios.append(ntc_ratio)
        if self.ppg_tailer is not None:
            height_ratios.append(ppg_ratio)
        extra_rows = len(height_ratios) - 1
        fig_height = 8.2 + extra_rows * 1.1
        if self.contact_detect_enabled:
            fig_height += 0.8
        fig = plt.figure(figsize=(12, fig_height))
        spec = GridSpec(
            len(height_ratios),
            1,
            height_ratios=height_ratios,
            hspace=0.35,
            left=0.08,
            right=0.96,
            top=0.94,
            bottom=0.16,
        )
        ax_cap = fig.add_subplot(spec[0])
        row_idx = 1
        ax_contact = (
            fig.add_subplot(spec[row_idx], sharex=None)
            if self.contact_detect_enabled
            else None
        )
        if self.contact_detect_enabled:
            row_idx += 1
        ax_ntc = fig.add_subplot(spec[row_idx]) if self.ntc_tailer else None
        if self.ntc_tailer is not None:
            row_idx += 1
        ax_ppg = fig.add_subplot(spec[row_idx]) if self.ppg_tailer is not None else None
        time_axis = ax_contact or ax_ntc or ax_ppg

        label_axes = []
        if ax_contact is not None:
            label_axes.append(ax_contact)
        if ax_ntc is not None:
            label_axes.append(ax_ntc)
        if ax_ppg is not None:
            label_axes.append(ax_ppg)
        recent_label_text = fig.text(
            0.08, 0.11, "Recent: —", ha="left", va="center", fontsize=9, color="#555555"
        )

        def refresh_recent_label_text() -> None:
            if not self.label_panel.labels:
                recent_label_text.set_text("Recent: —")
                return
            elapsed, text = self.label_panel.labels[-1]
            recent_label_text.set_text(f"Recent: t={elapsed:.1f}s  {text}")

        def add_label(_event=None) -> None:
            elapsed = self.cap_tailer.elapsed_s
            self.label_panel.add(elapsed, label_box.text)
            label_box.set_val("")
            refresh_recent_label_text()
            self.label_panel.redraw_markers(label_axes)
            fig.canvas.draw_idle()

        label_box_ax = fig.add_axes([0.08, 0.03, 0.62, 0.045])
        label_box_ax.set_zorder(200)
        label_box_ax.set_navigate(False)
        label_box = TextBox(label_box_ax, "Label activity: ", initial="")
        label_box.label.set_fontsize(9)
        label_box.on_submit(add_label)

        label_btn_ax = fig.add_axes([0.72, 0.03, 0.12, 0.045])
        label_btn_ax.set_zorder(200)
        label_btn_ax.set_navigate(False)
        label_btn = Button(label_btn_ax, "Add Label")
        label_btn.label.set_fontsize(9)
        label_btn.on_clicked(add_label)

        im = ax_cap.imshow(
            grid,
            norm=norm,
            cmap=cmap,
            aspect="equal",
            origin="upper",
            interpolation="nearest",
        )
        ax_cap.set_xlabel(f"Mutual-sense X channel ({COLS} columns)")
        ax_cap.set_ylabel(f"Mutual-sense Y channel ({ROWS} rows)")
        ax_cap.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
        ax_cap.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
        ax_cap.grid(which="minor", color="lightgrey", linestyle="-", linewidth=0.3)
        ax_cap.tick_params(which="minor", size=0)
        cap_title = ax_cap.set_title(f"Live capacitance Δ — {self.run_dir.name}")
        cbar = fig.colorbar(im, ax=ax_cap, fraction=0.046, pad=0.04)
        cbar.set_label("Δ vs baseline (controller units)")
        stale_banner = ax_cap.text(
            0.5,
            0.5,
            "⚠ CAP STALE",
            transform=ax_cap.transAxes,
            ha="center",
            va="center",
            fontsize=13,
            color="white",
            fontweight="bold",
            zorder=20,
            visible=False,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "#e65100",
                "alpha": 0.9,
                "edgecolor": "white",
            },
        )

        contact_overlay: list[object] = []
        contact_metrics_text = ax_cap.text(
            0.01,
            1.01,
            "Contacts: —",
            transform=ax_cap.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            color="#333333",
            clip_on=False,
        )
        contact_trace_artists: dict[str, object] = {}
        if ax_contact is not None:
            ax_contact.set_title("Contact metrics (est. pressure & size from Δ map)")
            ax_contact.set_ylabel("Est. P / size")
            ax_contact.grid(alpha=0.3)
            ax_contact.set_ylim(0, 28)
            if ax_ntc is not None or ax_ppg is not None:
                plt.setp(ax_contact.get_xticklabels(), visible=False)

        ntc_artists: dict[str, object] = {}
        if ax_ntc is not None:
            ax_ntc.set_title("Live NTC temperatures")
            ax_ntc.set_ylabel("Temperature (°C)")
            ax_ntc.grid(alpha=0.3)
            if ax_ppg is not None:
                plt.setp(ax_ntc.get_xticklabels(), visible=False)

        ppg_artists: dict[str, object] = {}
        if ax_ppg is not None:
            ax_ppg.set_title("Live PPG green")
            ax_ppg.set_xlabel("Elapsed seconds (t_s)")
            ax_ppg.set_ylabel("Green ADC")
            ax_ppg.grid(alpha=0.3)
        elif ax_ntc is not None:
            ax_ntc.set_xlabel("Elapsed seconds (t_s)")

        def sync_time_axes(latest_s: float) -> None:
            if time_axis is None:
                return
            start = max(0.0, latest_s - CAP_TRACE_WINDOW_S)
            end = max(latest_s, start + 1.0)
            time_axis.set_xlim(start, end)
            if ax_contact is not None and ax_contact is not time_axis:
                ax_contact.set_xlim(start, end)
            if ax_ntc is not None and ax_ntc is not time_axis:
                ax_ntc.set_xlim(start, end)
            if ax_ppg is not None and ax_ppg is not time_axis:
                ax_ppg.set_xlim(start, end)

        def redraw_contact_overlay() -> None:
            for artist in contact_overlay:
                try:
                    artist.remove()
                except ValueError:
                    pass
            contact_overlay.clear()
            if not self.contact_regions:
                return
            for region in self.contact_regions:
                color = CONTACT_OVERLAY_COLORS[region.index % len(CONTACT_OVERLAY_COLORS)]
                y_min, y_max, x_min, x_max = region.bbox
                width = x_max - x_min + 1
                height = y_max - y_min + 1
                rect = Rectangle(
                    (x_min - 0.5, y_min - 0.5),
                    width,
                    height,
                    linewidth=1.5,
                    edgecolor=color,
                    facecolor="none",
                    linestyle="-",
                    alpha=0.9,
                    zorder=9,
                )
                ax_cap.add_patch(rect)
                contact_overlay.append(rect)
                ellipse = Ellipse(
                    (region.centroid_col, region.centroid_row),
                    max(region.width_pixels, 1),
                    max(region.height_pixels, 1),
                    linewidth=1.0,
                    edgecolor=color,
                    facecolor="none",
                    linestyle=":",
                    alpha=0.75,
                    zorder=9,
                )
                ax_cap.add_patch(ellipse)
                contact_overlay.append(ellipse)
                marker = Circle(
                    (region.centroid_col, region.centroid_row),
                    radius=0.35,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.8,
                    alpha=0.95,
                    zorder=10,
                )
                ax_cap.add_patch(marker)
                contact_overlay.append(marker)
                label = ax_cap.text(
                    x_min,
                    y_min - 0.6,
                    (
                        f"{region.name}  P≈{region.pressure_est}  "
                        f"sz≈{region.touch_major_est}\n"
                        f"({region.x_px},{region.y_px})  ΣΔ={region.sum_pos:.0f}"
                    ),
                    ha="left",
                    va="bottom",
                    fontsize=7,
                    color=color,
                    fontweight="bold",
                    zorder=12,
                    clip_on=True,
                    bbox=dict(
                        boxstyle="round,pad=0.2",
                        facecolor="black",
                        alpha=0.55,
                        edgecolor="none",
                    ),
                )
                contact_overlay.append(label)

        def update_contact_metrics(
            display_grid: np.ndarray,
            *,
            frame_count: int,
            elapsed_s: float,
            timestamp_ms: int,
        ) -> None:
            if not self.contact_detect_enabled:
                return
            if frame_count == self._last_contact_traced_frame:
                return
            self._last_contact_traced_frame = frame_count

            detected = detect_contact_regions(
                display_grid,
                z_threshold=self.contact_z_threshold,
                min_size=self.contact_min_blob_size,
                delta_threshold=self.contact_delta_threshold,
            )
            self.contact_regions = self.contact_tracker.update(detected)
            contact_metrics_text.set_text(
                f"Contacts ({len(self.contact_regions)}): {format_contact_summary(self.contact_regions)}"
            )
            redraw_contact_overlay()

            if self.contact_logger is not None and self.contact_regions:
                self.contact_logger.write_frame(
                    timestamp_ms=timestamp_ms,
                    elapsed_s=elapsed_s,
                    frame=frame_count,
                    regions=self.contact_regions,
                )

            if ax_contact is None or not self.contact_regions:
                return

            self.contact_trace_times.append(elapsed_s)
            for region in self.contact_regions:
                series = self.contact_trace_values.setdefault(
                    region.name,
                    {"pressure": [], "size": []},
                )
                series["pressure"].append(float(region.pressure_est))
                series["size"].append(float(region.touch_major_est))

            start = max(0.0, elapsed_s - CAP_TRACE_WINDOW_S)
            start_idx = int(np.searchsorted(self.contact_trace_times, start))
            times = self.contact_trace_times[start_idx:]
            if not times:
                return

            for index, region in enumerate(self.contact_regions):
                color = CONTACT_OVERLAY_COLORS[region.index % len(CONTACT_OVERLAY_COLORS)]
                series = self.contact_trace_values.get(region.name)
                if series is None:
                    continue
                pressure_key = f"{region.name}_P"
                size_key = f"{region.name}_sz"
                ys_p = series["pressure"][start_idx:]
                ys_s = series["size"][start_idx:]
                if pressure_key not in contact_trace_artists:
                    (line_p,) = ax_contact.plot(
                        [],
                        [],
                        color=color,
                        linewidth=1.2,
                        linestyle="-",
                        label=f"{region.name} P",
                    )
                    contact_trace_artists[pressure_key] = line_p
                else:
                    contact_trace_artists[pressure_key].set_data(times, ys_p)
                if size_key not in contact_trace_artists:
                    (line_s,) = ax_contact.plot(
                        [],
                        [],
                        color=color,
                        linewidth=1.0,
                        linestyle="--",
                        alpha=0.75,
                        label=f"{region.name} sz",
                    )
                    contact_trace_artists[size_key] = line_s
                else:
                    contact_trace_artists[size_key].set_data(times, ys_s)

            handles, labels = ax_contact.get_legend_handles_labels()
            if handles:
                ax_contact.legend(loc="upper right", fontsize="x-small", ncol=2)
            sync_time_axes(elapsed_s)

        def update_ntc() -> None:
            if self.ntc_tailer is None or ax_ntc is None:
                return
            if not self.ntc_tailer.poll():
                return
            latest_s = 0.0
            plot_ys: list[float] = []
            for name, trace in self.ntc_tailer.traces.items():
                if not trace.x:
                    continue
                latest_s = max(latest_s, trace.x[-1])
                plot_ys.extend(trace.y)
                color = getattr(trace, "color", None)
                if name not in ntc_artists:
                    kwargs = {"label": name, "linewidth": 1}
                    if color:
                        kwargs["color"] = color
                    (artist,) = ax_ntc.plot(trace.x, trace.y, **kwargs)
                    ntc_artists[name] = artist
                    ax_ntc.legend(loc="upper right", fontsize="small")
                else:
                    ntc_artists[name].set_data(trace.x, trace.y)
            if plot_ys:
                y_pad = max(0.05, (max(plot_ys) - min(plot_ys)) * 0.12)
                ax_ntc.set_ylim(min(plot_ys) - y_pad, max(plot_ys) + y_pad)
            if latest_s > 0:
                sync_time_axes(max(latest_s, self.cap_tailer.elapsed_s))
                ax_ntc.figure.canvas.draw_idle()

        def update_ppg() -> None:
            if self.ppg_tailer is None or ax_ppg is None:
                return
            if not self.ppg_tailer.poll():
                return
            latest_s = 0.0
            for name, trace in self.ppg_tailer.traces.items():
                if not trace.x:
                    continue
                latest_s = max(latest_s, trace.x[-1])
                if name not in ppg_artists:
                    (artist,) = ax_ppg.plot(trace.x, trace.y, label=name, linewidth=1)
                    ppg_artists[name] = artist
                    ax_ppg.legend(loc="upper right", fontsize="small")
                else:
                    ppg_artists[name].set_data(trace.x, trace.y)
            if self.ppg_tailer.traces:
                xs = [value for trace in self.ppg_tailer.traces.values() for value in trace.x]
                ys = [value for trace in self.ppg_tailer.traces.values() for value in trace.y]
                if xs and ys:
                    y_pad = max(1.0, (max(ys) - min(ys)) * 0.10)
                    ax_ppg.set_ylim(min(ys) - y_pad, max(ys) + y_pad)
                if latest_s > 0:
                    sync_time_axes(max(latest_s, self.cap_tailer.elapsed_s))
                ax_ppg.figure.canvas.draw_idle()

        def update() -> None:
            new_frames = self.cap_tailer.poll_completed_frames()
            if new_frames:
                for grid, frame_count, elapsed_s in new_frames:
                    self._note_cap_frame(grid)
                    update_contact_metrics(
                        grid,
                        frame_count=frame_count,
                        elapsed_s=elapsed_s,
                        timestamp_ms=self.cap_tailer.timestamp_ms,
                    )

                latest_grid, frame_count, elapsed_s = new_frames[-1]
                im.set_data(latest_grid)
                vmin, vmax = symmetric_limits(latest_grid, self.color_max)
                im.set_norm(mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax))
                stale_active = self._cap_stale_active()
                stale_banner.set_visible(stale_active)
                if stale_active:
                    stale_banner.set_text(self._cap_stale_message())
                stale_note = (
                    f"  |  ⚠ STALE×{self._cap_stale_streak + 1}"
                    if stale_active
                    else ""
                )
                cap_title.set_text(
                    f"Live capacitance Δ — {self.run_dir.name}  |  "
                    f"frame {frame_count}  |  "
                    f"t={elapsed_s:.2f}s  |  "
                    f"Δ [{np.min(latest_grid):.0f}, {np.max(latest_grid):.0f}]"
                    f"{stale_note}"
                )
                sync_time_axes(elapsed_s)
                fig.canvas.draw_idle()
            update_ntc()
            update_ppg()

        fig.show()
        try:
            while plt.fignum_exists(fig.number):
                if self.stop_event.is_set():
                    plt.close(fig)
                    break
                update()
                plt.pause(self.refresh_ms / 1000.0)
        finally:
            if not self.stop_event.is_set():
                self.stop_event.set()
            self.label_panel.save()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-pixel-stream",
        action="store_true",
        help="Disable per-pixel popup windows after finger detection",
    )
    parser.add_argument(
        "--contact-detect",
        action="store_true",
        help=(
            "Real-time contact region detection with pressure/size metrics from the "
            "delta map (disables 10 s finger-patch lock-in and per-pixel / CPG popup windows)"
        ),
    )
    parser.add_argument(
        "--no-contact-log",
        action="store_true",
        help="With --contact-detect, skip writing contact_metrics.csv",
    )
    parser.add_argument(
        "--path",
        default=None,
        metavar="DIR",
        help=(
            "Recording parent directory; relative paths are under data_oneplus "
            "(example: --path user-study)"
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        metavar="SESSION",
        help=(
            "Exact session folder name (example: --name ashee-1). "
            "Without this option, a session_timestamp folder is used."
        ),
    )
    parser.add_argument("--no-ppg", action="store_true", help="Disable PPG green logging")
    parser.add_argument(
        "--ppg-port",
        default=PPG_PORT,
        help="Serial port for PPG MAX30101 (default: auto-detect)",
    )
    parser.add_argument(
        "--edge-trim-s",
        type=float,
        default=RECORDING_EDGE_TRIM_S,
        help=(
            "Seconds trimmed from each end after Stop Recording "
            f"(default: {RECORDING_EDGE_TRIM_S:g})"
        ),
    )
    return parser


def settings_from_cli(parsed: argparse.Namespace) -> Settings:
    if parsed.contact_detect:
        finger_patch_enabled = False
        contact_enabled = True
    else:
        finger_patch_enabled = FINGER_PATCH_AUTO_DETECT_ENABLED
        contact_enabled = CONTACT_DETECT_ENABLED

    return Settings(
        adb=ADB,
        serial=SERIAL,
        name=parsed.name or RUN_NAME,
        rate=SAMPLE_RATE_HZ,
        source=SOURCE,
        read_mode=READ_MODE,
        touch_safe_sleep_ms=TOUCH_SAFE_SLEEP_MS,
        baseline_frames=BASELINE_FRAMES,
        run_viewer=RUN_VIEWER,
        view_invert_delta=VIEW_INVERT_DELTA,
        view_color_max=None if VIEW_COLOR_MAX == 0 else VIEW_COLOR_MAX,
        view_refresh_ms=VIEW_REFRESH_MS,
        ppg_enabled=PPG_ENABLED and not parsed.no_ppg,
        ppg_port=parsed.ppg_port or PPG_PORT,
        ppg_baud=PPG_BAUD,
        ppg_auto_kill_port_owner=PPG_AUTO_KILL_PORT_OWNER,
        finger_detect_delay_s=FINGER_DETECT_DELAY_S,
        finger_patch_size=FINGER_PATCH_SIZE,
        enable_pixel_stream=ENABLE_PIXEL_STREAM and not parsed.no_pixel_stream,
        finger_patch_auto_detect_enabled=finger_patch_enabled,
        contact_detect_enabled=contact_enabled,
        contact_delta_threshold=CONTACT_DELTA_THRESHOLD,
        contact_z_threshold=CONTACT_Z_THRESHOLD,
        contact_min_blob_size=CONTACT_MIN_BLOB_SIZE,
        contact_log_metrics=contact_enabled and CONTACT_LOG_METRICS and not parsed.no_contact_log,
    )


def run_interactive(
    *,
    adb: Adb,
    args: Settings,
    parsed: argparse.Namespace,
) -> int:
    """Preview continuously, then save only the interval selected with Record."""
    preview = tempfile.TemporaryDirectory(prefix="oneplus_ppg_preview_")
    preview_dir = Path(preview.name)
    stop_event = threading.Event()
    cap_tailer = CapHeatmapTailer(
        preview_dir / CAP_CSV_NAME, args.view_invert_delta
    )
    ppg_tailer = (
        PpgLogTailer(preview_dir / PPG_CSV_NAME) if args.ppg_enabled else None
    )
    label_panel = ActivityLabelPanel(preview_dir)
    state: dict[str, object] = {
        "streaming": False,
        "recording": False,
        "session_t0": 0.0,
        "device_anchor": None,
        "recording_offset_s": 0.0,
        "recording_stop_s": None,
        "run_dir": None,
        "locked_patches": [],
    }
    threads: list[threading.Thread] = []
    result: dict[str, int] = {}

    def start_streaming() -> bool:
        if bool(state["streaming"]):
            return True
        session_t0 = time.monotonic()
        # Both serial PPG and capacitance use this host monotonic anchor. Using
        # a device epoch only for capacitance would shift the two live signals.
        device_anchor = None
        state["session_t0"] = session_t0
        state["device_anchor"] = device_anchor
        state["streaming"] = True

        if args.ppg_enabled:
            ppg_thread = threading.Thread(
                target=record_ppg_green,
                args=(preview_dir, args, stop_event, session_t0),
                daemon=True,
            )
            ppg_thread.start()
            threads.append(ppg_thread)

        def cap_worker() -> None:
            result["status"] = record_capacitance(
                adb,
                preview_dir,
                args,
                stop_event,
                session_t0,
                device_anchor,
            )

        cap_thread = threading.Thread(target=cap_worker, daemon=True)
        cap_thread.start()
        threads.append(cap_thread)
        print("Preview streaming — adjust hand placement before recording.")
        return True

    def start_recording() -> bool:
        if not bool(state["streaming"]):
            return False
        offset_s = max(
            0.0, time.monotonic() - float(state["session_t0"])
        )
        run_dir = make_run_dir(
            args.name,
            output_path=parsed.path,
            exact_name=parsed.name,
        )
        write_metadata(run_dir, args, adb)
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
            None
            if not isinstance(anchor, int)
            else anchor + int(round(offset_s * 1000.0))
        )
        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        state["recording_offset_s"] = offset_s
        state["recording_stop_s"] = None
        state["run_dir"] = run_dir
        state["locked_patches"] = list(viewer.finger_patches or [])
        state["recording"] = True
        print(
            f"Recording started at preview t={offset_s:.2f}s → {run_dir}; "
            "finger/palm locations locked."
        )
        return True

    def stop_streaming() -> None:
        state["streaming"] = False
        stop_event.set()

    def stop_recording() -> None:
        state["recording_stop_s"] = max(
            0.0, time.monotonic() - float(state["session_t0"])
        )
        state["recording"] = False
        state["streaming"] = False
        stop_event.set()

    viewer = LiveCsvViewer(
        run_dir=preview_dir,
        refresh_ms=args.view_refresh_ms,
        cap_tailer=cap_tailer,
        ppg_tailer=ppg_tailer,
        stop_event=stop_event,
        label_panel=label_panel,
        color_max=args.view_color_max,
        finger_detect_delay_s=0.0,
        finger_patch_size=args.finger_patch_size,
        enable_pixel_stream=args.enable_pixel_stream,
        finger_patch_auto_detect_enabled=args.finger_patch_auto_detect_enabled,
        contact_detect_enabled=False,
        contact_delta_threshold=args.contact_delta_threshold,
        contact_z_threshold=args.contact_z_threshold,
        contact_min_blob_size=args.contact_min_blob_size,
        contact_log_metrics=False,
        guidance_enabled=False,
        cpg_extraction=CPG_EXTRACTION_TOP4_PPG_CORR,
        serial_ppg_tailer=None,
        start_streaming_callback=start_streaming,
        start_recording_callback=start_recording,
        stop_streaming_callback=stop_streaming,
        stop_recording_callback=stop_recording,
        dynamic_finger_detection=True,
        live_quality_enabled=args.ppg_enabled,
    )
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

    offset_s = float(state["recording_offset_s"])
    raw_stop_s = state["recording_stop_s"]
    stop_s = (
        float(raw_stop_s)
        if isinstance(raw_stop_s, (int, float))
        else max(offset_s, time.monotonic() - float(state["session_t0"]))
    )
    save_start_s, save_stop_s = commit_preview_recording(
        preview_dir,
        run_dir,
        offset_s,
        stop_s,
        max(0.0, parsed.edge_trim_s),
    )
    label_panel.run_dir = run_dir
    label_panel.labels = [
        (elapsed - save_start_s, text)
        for elapsed, text in label_panel.labels
        if elapsed + 1e-6 >= save_start_s and elapsed - 1e-6 <= save_stop_s
    ]
    label_panel.save()
    finalize_session_metadata(run_dir, label_panel.labels)
    locked_patches = state["locked_patches"]
    if not isinstance(locked_patches, list) or not save_locked_regions_npz(
        run_dir, locked_patches
    ):
        build_regions_npz(run_dir)

    metadata_path = run_dir / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["recording_edge_trim"] = {
            "requested_each_end_s": max(0.0, parsed.edge_trim_s),
            "recording_duration_before_trim_s": round(stop_s - offset_s, 6),
            "saved_preview_start_s": round(save_start_s, 6),
            "saved_preview_stop_s": round(save_stop_s, 6),
            "saved_duration_s": round(save_stop_s - save_start_s, 6),
        }
        anchor = state["device_anchor"]
        if isinstance(anchor, int):
            metadata["device_epoch_anchor_ms"] = anchor + int(
                round(save_start_s * 1000.0)
            )
        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, json.JSONDecodeError):
        pass

    print("Scoring recording quality…")
    quality_report: dict[str, object] | None = None
    quality_error = ""
    try:
        quality_report = analyze_recording(run_dir)
        print(format_quality_summary(quality_report))
    except (FileNotFoundError, OSError, ValueError) as exc:
        quality_error = f"Automatic recording quality unavailable: {exc}"
        print(quality_error)

    preview.cleanup()
    print(f"Wrote {run_dir}")
    launch_session_viewer(run_dir)
    show_quality_summary(quality_report, title=run_dir.name, error=quality_error)
    return result.get("status", 0)


def main() -> int:
    if SAMPLE_RATE_HZ < 0:
        raise SystemExit("SAMPLE_RATE_HZ cannot be negative")
    if SOURCE not in MATRIX_SOURCES:
        raise SystemExit(f"SOURCE must be one of {', '.join(MATRIX_SOURCES)}")
    if READ_MODE not in ("stream", "poll"):
        raise SystemExit('READ_MODE must be "stream" or "poll"')

    parsed = build_parser().parse_args()
    args = settings_from_cli(parsed)

    adb = Adb(find_adb(args.adb), args.serial or None)
    if args.run_viewer:
        if args.contact_detect_enabled:
            raise SystemExit(
                "--contact-detect uses the separate contact viewer and is not "
                "compatible with the preview/recording controls."
            )
        print(
            "Mode: live finger/palm preview with Start Streaming and "
            "Start Recording controls"
        )
        return run_interactive(adb=adb, args=args, parsed=parsed)

    run_dir = make_run_dir(
        args.name,
        output_path=parsed.path,
        exact_name=parsed.name,
    )
    write_metadata(run_dir, args, adb)
    print(f"Recording capacitance ({args.source}, {args.read_mode}) to {run_dir}")

    stop_event = threading.Event()
    session_t0 = time.monotonic()
    label_panel = ActivityLabelPanel(run_dir)
    existing_labels = load_activity_labels(labels_path_for_session(run_dir))
    if existing_labels:
        label_panel.labels = list(existing_labels)

    ppg_thread = None
    if args.ppg_enabled:
        ppg_thread = threading.Thread(
            target=record_ppg_green,
            args=(run_dir, args, stop_event, session_t0),
        )
        ppg_thread.start()

    print("Recording… press Ctrl+C to stop.")
    try:
        status = record_capacitance(adb, run_dir, args, stop_event, session_t0)
    except KeyboardInterrupt:
        stop_event.set()
        status = 0
    if ppg_thread is not None:
        ppg_thread.join()
    label_panel.save()
    finalize_session_metadata(run_dir, label_panel.labels)
    build_regions_npz(run_dir)
    print(f"Wrote {run_dir}")
    return status


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
