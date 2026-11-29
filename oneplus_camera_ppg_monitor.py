#!/usr/bin/env python3
"""Log OnePlus Pad capacitance (CPG) with camera and external PPG.

When a MAX30101 is plugged in over USB serial, it is the primary reference for
the live FFT, top-4 CPG correlation, pressure coach, and quality scoring. The
front-camera PPG remains visible as a comparison trace. Without a serial sensor,
the camera PPG remains the fallback reference.

Why a companion app instead of grabbing frames here: Android has no adb command
that reads the camera, and shipping raw frames over USB would fight the ~7-8 Hz
capacitance read on the same link. So ``oneplus-cap-monitor`` averages a centre
ROI *on the device* and streams only ``deviceTsMs,green,red,blue`` per frame
over a localhost TCP socket. We reach it through ``adb forward`` — a few hundred
bytes/sec, so the cap stream is unaffected.

By default the host starts the screen-on UI (``CameraPpgActivity``). Pass
``--screen-off`` to use ``CameraPpgServiceLauncher`` → ``CameraPpgService``
(foreground service + partial wake lock) so the stream keeps running with the
display blanked. A pre-refactor screen-on copy lives in
``oneplus-cap-monitor/backup/``.

The camera *red* channel is written to ``ppg_green.csv`` in the exact layout the
serial recorder used (column still named ``green`` for compatibility), so the live
viewer, FFT overlay, and every downstream analysis reuse unchanged. A richer
``camera_ppg.csv`` (red/green/blue) is written too. When present, MAX30101 green
goes to ``serial_ppg.csv``.

Prerequisites (one-time):
    * Build & install the app:  cd oneplus-cap-monitor && ./gradlew installDebug
    * adb + root capacitance access, as with oneplus_ppg_monitor.py.

Run:
    python3 oneplus_camera_ppg_monitor.py
    python3 oneplus_camera_ppg_monitor.py --no-ppg          # cap only
    python3 oneplus_camera_ppg_monitor.py --no-serial-ppg   # camera PPG only
    python3 oneplus_camera_ppg_monitor.py --roi 0.5 --port 5057
    
    python3 oneplus_camera_ppg_monitor.py --path user-study --name siqi-1
    python3 oneplus_camera_ppg_monitor.py --path user-study --name siqi-1 --auto
    
    python3 oneplus_camera_ppg_monitor.py --path benchmarks --name siqi-cuff-1 --auto   
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import oneplus_cpg_demo as _cpg_demo

# Longer PSD window → finer Welch bins in the live FFT panel (trace stays at
# SIGNAL_WINDOW_S).
_cpg_demo.FFT_WINDOW_S = 60.0

import oneplus_ppg_monitor as opm
from oneplus_capacitance import (
    CAP_LOG_DIR,
    COLS,
    DEFAULT_MATRIX_SOURCE,
    MATRIX_SOURCES,
    ROWS,
    Adb,
    device_epoch_ms,
    find_adb,
    load_capacitance_session,
    resolve_adb_serial,
)
from activity_labels import (
    labels_path_for_session,
    load_activity_labels,
)
from recording_quality import (
    analyze_recording,
    format_quality_summary,
    show_quality_summary,
)
from ppg_sources import live_scoring_ppg_source, ppg_value_column

# Edit these defaults before running.
ADB = ""  # empty → system adb from PATH
RUN_NAME = "oneplus_camera_test"
SERIAL = ""
PPG_ENABLED = True

# Optional MAX30101 USB serial PPG (best-effort; missing/busy port is ignored).
SERIAL_PPG_ENABLED = True
SERIAL_PPG_PORT = ""  # empty → auto-detect /dev/cu.usbmodem* etc.
SERIAL_PPG_BAUD = opm.PPG_BAUD
SERIAL_PPG_CSV_NAME = "serial_ppg.csv"
SERIAL_PPG_SUMMARY_NAME = "serial_ppg_summary.json"

CAMERA_PACKAGE = "com.screenbloodflow.onepluscap"
CAMERA_ACTIVITY = ".CameraPpgActivity"                 # default: screen-on UI
CAMERA_SERVICE_LAUNCHER = ".CameraPpgServiceLauncher"  # --screen-off: starts FGS then finishes
CAMERA_SERVICE = ".CameraPpgService"
CAMERA_PORT = 5057          # host + device TCP port (adb forward tcp:PORT tcp:PORT)
CAMERA_ROI = 0.6            # centre fraction of the frame averaged on-device
CAMERA_CONNECT_TIMEOUT_S = 20.0
CAMERA_SCREEN_OFF = False   # default: CameraPpgActivity; True → FGS + blank display
FFT_WINDOW_S = _cpg_demo.FFT_WINDOW_S

CAP_CSV_NAME = opm.CAP_CSV_NAME
PPG_CSV_NAME = opm.PPG_CSV_NAME          # ppg_green.csv — legacy name; carries one camera channel
PPG_CSV_FIELDS = opm.PPG_CSV_FIELDS      # ("timestamp_ms", "t_s", "green") — "green" = chosen ROI mean
PPG_LEGACY_CHANNEL = "red"               # camera channel written into the "green" column
CAMERA_CSV_NAME = "camera_ppg.csv"
CAMERA_CSV_FIELDS = ("timestamp_ms", "t_s", "red", "green", "blue", "device_ts_ms")

DATA_ROOT = CAP_LOG_DIR
RECORDING_EDGE_TRIM_S = 0.0
AUTO_CALIBRATE_S = 8.0
AUTO_RECORD_S = 10.0


# --------------------------------------------------------------------------- #
# Device-side camera app control (adb forward + am start)
# --------------------------------------------------------------------------- #
def grant_camera_permission(adb: Adb) -> None:
    # OxygenOS rejects `pm grant` from the shell user (SecurityException:
    # missing GRANT_RUNTIME_PERMISSIONS), so fall back to root.
    for command in (
        f"pm grant {CAMERA_PACKAGE} android.permission.CAMERA",
        f"su -c 'pm grant {CAMERA_PACKAGE} android.permission.CAMERA'",
    ):
        try:
            adb.shell(command)
            return
        except (RuntimeError, subprocess.SubprocessError):
            continue
    print(
        "Warning: could not grant CAMERA permission via adb; "
        "accept the prompt on the tablet if one appears."
    )


def adb_forward(adb: Adb, host_port: int, device_port: int) -> None:
    adb.run("forward", f"tcp:{host_port}", f"tcp:{device_port}")


def adb_remove_forward(adb: Adb, host_port: int) -> None:
    try:
        adb.run("forward", "--remove", f"tcp:{host_port}", check=False)
    except (RuntimeError, subprocess.SubprocessError):
        pass


def wake_device_screen(adb: Adb) -> None:
    """Wake the display so a while-in-use camera FGS can be started."""
    try:
        adb.shell("input keyevent 224", check=False)  # KEYCODE_WAKEUP
    except (RuntimeError, subprocess.SubprocessError):
        pass


def turn_device_screen_off(adb: Adb) -> None:
    """Turn the display off; camera FGS keeps streaming."""
    try:
        adb.shell("input keyevent 223", check=False)  # KEYCODE_SLEEP
    except (RuntimeError, subprocess.SubprocessError):
        pass


def launch_camera_activity(adb: Adb, device_port: int, roi: float) -> None:
    """Default screen-on path: visible CameraPpgActivity (stops if screen offs)."""
    component = f"{CAMERA_PACKAGE}/{CAMERA_ACTIVITY}"
    adb.shell(
        f"am start -n {component} --ei port {device_port} --ef roi {roi:.4f}"
    )


def launch_camera_service(adb: Adb, device_port: int, roi: float) -> None:
    """Optional screen-off path: brief launcher activity → CameraPpgService FGS."""
    wake_device_screen(adb)
    time.sleep(0.4)
    component = f"{CAMERA_PACKAGE}/{CAMERA_SERVICE_LAUNCHER}"
    adb.shell(
        f"am start -n {component} --ei port {device_port} --ef roi {roi:.4f}"
    )


def launch_camera_ppg(
    adb: Adb,
    device_port: int,
    roi: float,
    *,
    screen_off: bool = CAMERA_SCREEN_OFF,
) -> None:
    """Launch on-device camera PPG (activity/screen-on by default)."""
    if screen_off:
        launch_camera_service(adb, device_port, roi)
        # Give the FGS a moment to open the camera, then blank the display.
        time.sleep(1.0)
        turn_device_screen_off(adb)
    else:
        launch_camera_activity(adb, device_port, roi)


def stop_camera_activity(adb: Adb) -> None:
    """Stop camera PPG (force-stops the whole package — service + activity)."""
    try:
        # Prefer a clean service stop; force-stop covers both paths.
        adb.shell(
            f"am stopservice {CAMERA_PACKAGE}/{CAMERA_SERVICE}",
            check=False,
        )
    except (RuntimeError, subprocess.SubprocessError):
        pass
    try:
        adb.shell(f"am force-stop {CAMERA_PACKAGE}", check=False)
    except (RuntimeError, subprocess.SubprocessError):
        pass


class CameraStreamControl:
    """Host→device control over the live camera TCP stream (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None

    def attach(self, sock: socket.socket) -> None:
        with self._lock:
            self._sock = sock

    def detach(self) -> None:
        with self._lock:
            self._sock = None

    def request_calibration(self) -> bool:
        """Send one-shot AE calibrate. Returns False if the stream is not up."""
        with self._lock:
            sock = self._sock
            if sock is None:
                return False
            try:
                sock.sendall(b"CALIBRATE\n")
                return True
            except OSError:
                return False


def connect_camera_stream(
    host_port: int, stop_event: threading.Event, deadline: float
) -> socket.socket | None:
    """Connect and wait for the first bytes to prove the device end is live.

    ``adb forward`` accepts the local connection immediately even when nothing
    is listening on the device port yet, then closes it — so a bare connect()
    succeeding proves nothing. Reconnect until actual data arrives.
    """
    while not stop_event.is_set() and time.monotonic() < deadline:
        try:
            sock = socket.create_connection(("127.0.0.1", host_port), timeout=2.0)
        except OSError:
            time.sleep(0.3)
            continue
        sock.settimeout(0.5)
        while not stop_event.is_set() and time.monotonic() < deadline:
            try:
                first = sock.recv(4096, socket.MSG_PEEK)
            except socket.timeout:
                continue
            except OSError:
                first = b""
            if first:
                return sock
            break  # closed by adb: device side not listening yet, reconnect
        try:
            sock.close()
        except OSError:
            pass
        time.sleep(0.3)
    return None


# --------------------------------------------------------------------------- #
# PPG source: front camera over the socket (drop-in for record_ppg_green)
# --------------------------------------------------------------------------- #
def record_ppg_camera(
    run_dir: Path,
    stop_event: threading.Event,
    session_t0: float,
    adb: Adb,
    *,
    host_port: int,
    device_port: int,
    roi: float,
    device_epoch_anchor_ms: int | None = None,
    screen_off: bool = CAMERA_SCREEN_OFF,
    stop_device: bool = True,
    launch: bool = True,
    stream_control: CameraStreamControl | None = None,
) -> None:
    green_path = run_dir / PPG_CSV_NAME
    full_path = run_dir / CAMERA_CSV_NAME
    summary_path = run_dir / "camera_ppg_summary.json"
    started = time.monotonic()
    rows = 0
    error = ""
    sock: socket.socket | None = None
    component = (
        f"{CAMERA_PACKAGE}/{CAMERA_SERVICE_LAUNCHER}"
        if screen_off
        else f"{CAMERA_PACKAGE}/{CAMERA_ACTIVITY}"
    )

    try:
        grant_camera_permission(adb)
        adb_forward(adb, host_port, device_port)
        if launch:
            launch_camera_ppg(adb, device_port, roi, screen_off=screen_off)

        deadline = time.monotonic() + CAMERA_CONNECT_TIMEOUT_S
        sock = connect_camera_stream(host_port, stop_event, deadline)
        if sock is None:
            if not stop_event.is_set():
                error = (
                    "Timed out connecting to the camera stream. Is the app "
                    f"installed and {component} able to bind port {device_port}? "
                    "For screen-off, rebuild: cd oneplus-cap-monitor && ./gradlew installDebug"
                )
            raise TimeoutError(error or "stopped before camera connected")
        if stream_control is not None:
            stream_control.attach(sock)

        with green_path.open("w", newline="", encoding="utf-8") as green_handle, \
                full_path.open("w", newline="", encoding="utf-8") as full_handle:
            green_writer = csv.writer(green_handle)
            green_writer.writerow(PPG_CSV_FIELDS)
            green_handle.flush()
            full_writer = csv.writer(full_handle)
            full_writer.writerow(CAMERA_CSV_FIELDS)
            full_handle.flush()

            buffer = b""
            while not stop_event.is_set():
                try:
                    chunk = sock.recv(4096)
                except socket.timeout:
                    continue
                except OSError as exc:
                    error = str(exc)
                    break
                if not chunk:
                    # Device closed the socket. With adb forward the local
                    # connect always succeeds, so an instant close means
                    # nothing was listening on the device port (activity
                    # not running, crashed, or stuck on a permission prompt).
                    if rows == 0:
                        error = (
                            "camera stream closed before any frames arrived — "
                            "is CameraPpgService running (notification), and "
                            "does the app have camera permission?"
                        )
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    parsed = _parse_camera_line(line)
                    if parsed is None:
                        continue
                    device_ts_ms, green, red, blue = parsed
                    legacy = _legacy_ppg_value(green, red, blue)
                    if device_epoch_anchor_ms is not None:
                        # Elapsed time on the device's own clock (when the
                        # camera frame was actually captured), not when its
                        # bytes arrived here over adb — same anchor the
                        # capacitance stream uses, so both stay in sync.
                        elapsed = (device_ts_ms - device_epoch_anchor_ms) / 1000.0
                    else:
                        elapsed = time.monotonic() - session_t0
                    host_ts_ms = int(time.time() * 1000)
                    green_writer.writerow(
                        [host_ts_ms, f"{elapsed:.6f}", f"{legacy:.4f}"]
                    )
                    full_writer.writerow(
                        [
                            host_ts_ms,
                            f"{elapsed:.6f}",
                            f"{red:.4f}",
                            f"{green:.4f}",
                            f"{blue:.4f}",
                            device_ts_ms,
                        ]
                    )
                    green_handle.flush()
                    full_handle.flush()
                    rows += 1
    except (OSError, TimeoutError, ValueError, RuntimeError,
            subprocess.SubprocessError) as exc:
        if not error:
            error = str(exc)
        if "does not exist" in error or "Error type 3" in error:
            error += (
                "\n  → Camera PPG components missing on the tablet. Rebuild & reinstall "
                "the app:  cd oneplus-cap-monitor && ./gradlew installDebug"
            )
        if not green_path.exists():
            with green_path.open("w", newline="", encoding="utf-8") as green_handle:
                csv.writer(green_handle).writerow(PPG_CSV_FIELDS)
    finally:
        if stream_control is not None:
            stream_control.detach()
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if stop_device:
            stop_camera_activity(adb)
            adb_remove_forward(adb, host_port)
        duration = max(0.0, time.monotonic() - started)
        summary_path.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "source": "front_camera",
                    "package": CAMERA_PACKAGE,
                    "component": component,
                    "activity": CAMERA_ACTIVITY,
                    "service_launcher": CAMERA_SERVICE_LAUNCHER,
                    "service": CAMERA_SERVICE,
                    "screen_off": screen_off,
                    "host_port": host_port,
                    "device_port": device_port,
                    "roi_fraction": roi,
                    "green_csv": PPG_CSV_NAME,
                    "green_csv_channel": PPG_LEGACY_CHANNEL,
                    "full_csv": CAMERA_CSV_NAME,
                    "samples": rows,
                    "actual_duration_s": duration,
                    "achieved_sample_rate_hz": rows / duration if duration else 0.0,
                    "elapsed_clock": "device" if device_epoch_anchor_ms is not None else "host_arrival",
                    "device_epoch_anchor_ms": device_epoch_anchor_ms,
                    "error": error,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if error:
            print(f"Camera PPG unavailable: {error}")
        else:
            print(
                f"Camera PPG achieved sample rate: "
                f"{rows / duration if duration else 0.0:.3f} Hz"
            )


def _legacy_ppg_value(green: float, red: float, blue: float) -> float:
    return {"red": red, "green": green, "blue": blue}[PPG_LEGACY_CHANNEL]


def _parse_camera_line(line: bytes) -> tuple[int, float, float, float] | None:
    try:
        text = line.decode("ascii", "ignore").strip()
    except UnicodeDecodeError:
        return None
    if not text:
        return None
    parts = text.split(",")
    if len(parts) < 4:
        return None
    try:
        device_ts_ms = int(parts[0])
        green = float(parts[1])
        red = float(parts[2])
        blue = float(parts[3])
    except ValueError:
        return None
    return device_ts_ms, green, red, blue


# --------------------------------------------------------------------------- #
# Session setup / metadata
# --------------------------------------------------------------------------- #
def get_device_epoch_anchor(adb: Adb) -> int | None:
    """Best-effort device-clock anchor shared by the cap and camera streams.

    Both streams stamp each sample with the tablet's own wall clock (see
    ``device_epoch_ms``); subtracting this one anchor from either stream's
    device timestamp gives elapsed time as produced on the device, immune to
    adb/USB latency and host scheduling jitter. Falls back to ``None`` (host
    arrival-time elapsed, the old behaviour) if the clock can't be read.
    """
    try:
        return device_epoch_ms(adb)
    except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(
            f"Warning: could not read the device clock ({exc}); "
            "timestamps will fall back to host-arrival time."
        )
        return None


def make_run_dir(
    run_name: str,
    *,
    output_path: str | Path | None = None,
    exact_name: str | None = None,
) -> Path:
    """Create a recording directory using the shared monitor path rules."""
    return opm.make_run_dir(
        run_name,
        output_path=output_path,
        exact_name=exact_name,
    )


def launch_session_viewer(session_dir: Path) -> subprocess.Popen[bytes] | None:
    """Open oneplus_view.py directly on the session that just finished."""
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
    """Return the retained preview-time interval, preserving very short captures."""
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


def commit_preview_recording(
    preview_dir: Path,
    run_dir: Path,
    recording_start_s: float,
    recording_stop_s: float,
    edge_trim_s: float,
) -> tuple[float, float]:
    """Move preview files into the session and retain the requested interval."""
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
        CAMERA_CSV_NAME: "t_s",
        PPG_CSV_NAME: "t_s",
        SERIAL_PPG_CSV_NAME: "t_s",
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
        CAMERA_CSV_NAME: "camera_ppg_summary.json",
        SERIAL_PPG_CSV_NAME: SERIAL_PPG_SUMMARY_NAME,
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


def trim_and_rebase_csv(
    csv_path: Path,
    time_column: str,
    start_s: float,
    stop_s: float | None = None,
) -> tuple[int, float | None, float | None]:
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


def save_locked_regions_npz(
    run_dir: Path, patches: list[opm.FingerPatch]
) -> Path | None:
    """Save the finger/palm boxes frozen at Record click for downstream analysis."""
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


def write_metadata(
    run_dir: Path,
    args: opm.Settings,
    adb: Adb,
    roi: float,
    *,
    screen_off: bool = CAMERA_SCREEN_OFF,
    serial_ppg_port: str = "",
    serial_ppg_enabled: bool = False,
) -> None:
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
        "device": opm.device_properties(adb),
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
        "camera_ppg": {
            "enabled": args.ppg_enabled,
            "source": "front_camera",
            "package": CAMERA_PACKAGE,
            "activity": CAMERA_ACTIVITY,
            "service_launcher": CAMERA_SERVICE_LAUNCHER,
            "service": CAMERA_SERVICE,
            "screen_off": screen_off,
            "port": CAMERA_PORT,
            "roi_fraction": roi,
            "green_csv": PPG_CSV_NAME,
            "green_csv_channel": PPG_LEGACY_CHANNEL,
            "full_csv": CAMERA_CSV_NAME,
            "protocol": "on-device ROI mean, deviceTsMs,green,red,blue over TCP",
            "notes": [
                f"ppg_green.csv keeps the serial schema but logs the camera {PPG_LEGACY_CHANNEL} channel.",
                "Default path is CameraPpgActivity (screen-on); --screen-off uses CameraPpgService.",
                "Camera PPG is a comparison trace when MAX30101 is available.",
            ],
        },
        "serial_ppg": {
            "enabled": serial_ppg_enabled,
            "port": serial_ppg_port or "auto",
            "baud": SERIAL_PPG_BAUD,
            "csv": SERIAL_PPG_CSV_NAME,
            "configured_sample_rate_hz": opm.PPG_SENSOR_HZ,
            "protocol": "MAX30101 binary (0xAA + red/ir/green uint32)",
            "notes": [
                "Primary reference for live FFT, top-4 CPG correlation, pressure coach, and quality scoring.",
            ],
        },
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def resolve_serial_ppg_port(requested: str) -> str:
    """Return a usable MAX30101 port, or "" if none (never raises)."""
    try:
        return opm.find_ppg_port(requested)
    except FileNotFoundError:
        return ""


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
            "delta map (disables finger-patch detection and per-pixel / CPG popups)"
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
    parser.add_argument("--no-ppg", action="store_true", help="Disable front-camera PPG logging")
    parser.add_argument(
        "--no-serial-ppg",
        action="store_true",
        help="Disable optional MAX30101 USB serial PPG (on by default when a port is found)",
    )
    parser.add_argument(
        "--serial-ppg-port",
        default=SERIAL_PPG_PORT,
        help="Serial port for MAX30101 (default: auto-detect; ignored if none found)",
    )
    parser.add_argument(
        "--no-guide",
        action="store_true",
        help=(
            "Disable the real-time pressure-guidance coach (on by default; guides "
            "you toward the finger pressure that maximises PPG amplitude)"
        ),
    )
    parser.add_argument(
        "--guide-mode",
        choices=opm.GUIDANCE_MODES,
        default=opm.GUIDANCE_MODE_PPG,
        help=(
            "Which coach to start in (switchable live in the viewer): "
            f"'{opm.GUIDANCE_MODE_PPG}' = one global coach on reference-PPG amplitude; "
            f"'{opm.GUIDANCE_MODE_HRBAND}' = a per-finger/region coach on each "
            f"region's own capacitance HR-band amplitude "
            f"(default: {opm.GUIDANCE_MODE_PPG})"
        ),
    )
    parser.add_argument(
        "--port", type=int, default=CAMERA_PORT,
        help=f"TCP port for the camera stream (default: {CAMERA_PORT})",
    )
    parser.add_argument(
        "--roi", type=float, default=CAMERA_ROI,
        help=f"Centre fraction of the frame averaged on-device (default: {CAMERA_ROI})",
    )
    parser.add_argument(
        "--screen-off",
        action="store_true",
        help=(
            "Use the screen-off CameraPpgService (FGS + blank display) instead of "
            "the default screen-on CameraPpgActivity"
        ),
    )
    parser.add_argument(
        "--edge-trim-s",
        type=float,
        default=RECORDING_EDGE_TRIM_S,
        help=(
            "Seconds removed from both the start and end after Stop Recording "
            f"(default: {RECORDING_EDGE_TRIM_S:g})"
        ),
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help=(
            "After the viewer is built, start streaming at t=0, request camera "
            f"AE calibration at {AUTO_CALIBRATE_S:g}s, and start recording at "
            f"{AUTO_RECORD_S:g}s"
        ),
    )
    return parser


def settings_from_cli(parsed: argparse.Namespace) -> opm.Settings:
    if parsed.contact_detect:
        finger_patch_enabled = False
        contact_enabled = True
    else:
        finger_patch_enabled = opm.FINGER_PATCH_AUTO_DETECT_ENABLED
        contact_enabled = opm.CONTACT_DETECT_ENABLED

    return opm.Settings(
        adb=ADB,
        serial=SERIAL,
        name=parsed.name or RUN_NAME,
        rate=opm.SAMPLE_RATE_HZ,
        source=opm.SOURCE,
        read_mode=opm.READ_MODE,
        touch_safe_sleep_ms=opm.TOUCH_SAFE_SLEEP_MS,
        baseline_frames=opm.BASELINE_FRAMES,
        run_viewer=opm.RUN_VIEWER,
        view_invert_delta=opm.VIEW_INVERT_DELTA,
        view_color_max=None if opm.VIEW_COLOR_MAX == 0 else opm.VIEW_COLOR_MAX,
        view_refresh_ms=opm.VIEW_REFRESH_MS,
        ppg_enabled=PPG_ENABLED and not parsed.no_ppg,
        # Serial-only fields, unused by the camera path but required by Settings.
        ppg_port="camera",
        ppg_baud=0,
        ppg_auto_kill_port_owner=False,
        finger_detect_delay_s=opm.FINGER_DETECT_DELAY_S,
        finger_patch_size=opm.FINGER_PATCH_SIZE,
        enable_pixel_stream=opm.ENABLE_PIXEL_STREAM and not parsed.no_pixel_stream,
        finger_patch_auto_detect_enabled=finger_patch_enabled,
        contact_detect_enabled=contact_enabled,
        contact_delta_threshold=opm.CONTACT_DELTA_THRESHOLD,
        contact_z_threshold=opm.CONTACT_Z_THRESHOLD,
        contact_min_blob_size=opm.CONTACT_MIN_BLOB_SIZE,
        contact_log_metrics=contact_enabled and opm.CONTACT_LOG_METRICS and not parsed.no_contact_log,
    )


def run_interactive(
    *,
    adb: Adb,
    args: opm.Settings,
    parsed: argparse.Namespace,
    host_port: int,
    roi: float,
    screen_off: bool,
    guidance_enabled: bool,
    serial_ppg_port: str,
) -> int:
    """Run a disposable preview, then retain samples only after Record is clicked."""
    preview = tempfile.TemporaryDirectory(prefix="oneplus_camera_preview_")
    preview_dir = Path(preview.name)
    stop_event = threading.Event()
    camera_control = CameraStreamControl() if args.ppg_enabled else None
    cap_tailer = opm.CapHeatmapTailer(
        preview_dir / CAP_CSV_NAME, args.view_invert_delta
    )
    camera_ppg_tailer = (
        opm.PpgLogTailer(preview_dir / PPG_CSV_NAME) if args.ppg_enabled else None
    )
    external_ppg_tailer = (
        opm.PpgLogTailer(preview_dir / SERIAL_PPG_CSV_NAME)
        if serial_ppg_port
        else None
    )
    reference_ppg_tailer = external_ppg_tailer or camera_ppg_tailer
    comparison_ppg_tailer = camera_ppg_tailer if external_ppg_tailer else None
    label_panel = opm.ActivityLabelPanel(preview_dir)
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
        device_anchor = get_device_epoch_anchor(adb)
        state["session_t0"] = session_t0
        state["device_anchor"] = device_anchor
        state["streaming"] = True

        if args.ppg_enabled:
            camera_thread = threading.Thread(
                target=record_ppg_camera,
                args=(preview_dir, stop_event, session_t0, adb),
                kwargs={
                    "host_port": host_port,
                    "device_port": host_port,
                    "roi": roi,
                    "device_epoch_anchor_ms": device_anchor,
                    "screen_off": screen_off,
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
                    "ppg_baud": SERIAL_PPG_BAUD,
                    "ppg_auto_kill_port_owner": opm.PPG_AUTO_KILL_PORT_OWNER,
                }
            )
            serial_thread = threading.Thread(
                target=opm.record_ppg_green,
                args=(preview_dir, serial_settings, stop_event, session_t0),
                kwargs={
                    "csv_name": SERIAL_PPG_CSV_NAME,
                    "summary_name": SERIAL_PPG_SUMMARY_NAME,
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
        print("Preview streaming — adjust hand placement before recording.")
        return True

    def start_recording() -> bool:
        if bool(state["recording"]):
            return True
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
        write_metadata(
            run_dir,
            args,
            adb,
            roi,
            screen_off=screen_off,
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

    def calibrate_ae(_event=None) -> bool:
        if camera_control is None:
            return False
        if camera_control.request_calibration():
            print("Requested camera AE calibration (keep finger on the front camera).")
            return True
        if _event is not None:
            print("Camera stream not ready — start streaming and wait for frames.")
        return False

    viewer = opm.LiveCsvViewer(
        run_dir=preview_dir,
        refresh_ms=args.view_refresh_ms,
        cap_tailer=cap_tailer,
        ppg_tailer=reference_ppg_tailer,
        stop_event=stop_event,
        label_panel=label_panel,
        color_max=args.view_color_max,
        finger_detect_delay_s=0.0,
        finger_patch_size=args.finger_patch_size,
        enable_pixel_stream=args.enable_pixel_stream,
        finger_patch_auto_detect_enabled=args.finger_patch_auto_detect_enabled,
        contact_detect_enabled=args.contact_detect_enabled,
        contact_delta_threshold=args.contact_delta_threshold,
        contact_z_threshold=args.contact_z_threshold,
        contact_min_blob_size=args.contact_min_blob_size,
        contact_log_metrics=args.contact_log_metrics,
        guidance_enabled=guidance_enabled,
        guidance_mode=parsed.guide_mode,
        cpg_extraction=opm.CPG_EXTRACTION_TOP4_PPG_CORR,
        serial_ppg_tailer=comparison_ppg_tailer,
        serial_ppg_label="cam PPG",
        ppg_label="MAX30101" if external_ppg_tailer is not None else "cam PPG",
        calibrate_ae_callback=calibrate_ae if camera_control is not None else None,
        start_streaming_callback=start_streaming,
        start_recording_callback=start_recording,
        stop_streaming_callback=stop_streaming,
        stop_recording_callback=stop_recording,
        dynamic_finger_detection=True,
        live_quality_enabled=True,
        auto_calibrate_s=AUTO_CALIBRATE_S if parsed.auto else None,
        auto_record_s=AUTO_RECORD_S if parsed.auto else None,
    )
    if parsed.auto:
        print(
            f"Auto mode: after the viewer is built, stream at t=0; "
            f"camera AE at {AUTO_CALIBRATE_S:g}s; recording at {AUTO_RECORD_S:g}s."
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
    opm.finalize_session_metadata(run_dir, label_panel.labels)
    locked_patches = state["locked_patches"]
    if not isinstance(locked_patches, list) or not save_locked_regions_npz(
        run_dir, locked_patches
    ):
        opm.build_regions_npz(run_dir)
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
        live_source = live_scoring_ppg_source(run_dir)
        quality_report = analyze_recording(
            run_dir,
            ppg_filename=(
                live_source[1]
                if live_source is not None
                else (SERIAL_PPG_CSV_NAME if serial_ppg_port else PPG_CSV_NAME)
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
    # Open the complete saved signals immediately. This is a separate process,
    # so the detailed session viewer and the overall score card can stay open
    # at the same time.
    launch_session_viewer(run_dir)
    # The live viewer closes on Stop Recording and scoring needs the finished
    # files, so the result comes back as its own window.
    show_quality_summary(quality_report, title=run_dir.name, error=quality_error)
    return result.get("status", 0)


def main() -> int:
    if opm.SOURCE not in MATRIX_SOURCES:
        raise SystemExit(f"SOURCE must be one of {', '.join(MATRIX_SOURCES)}")
    if opm.READ_MODE not in ("stream", "poll"):
        raise SystemExit('READ_MODE must be "stream" or "poll"')

    parsed = build_parser().parse_args()
    args = settings_from_cli(parsed)
    host_port = parsed.port
    roi = parsed.roi
    screen_off = parsed.screen_off
    serial_ppg_wanted = SERIAL_PPG_ENABLED and not parsed.no_serial_ppg
    serial_ppg_port = (
        resolve_serial_ppg_port(parsed.serial_ppg_port or SERIAL_PPG_PORT)
        if serial_ppg_wanted
        else ""
    )
    guidance_enabled = bool(serial_ppg_port or args.ppg_enabled) and not parsed.no_guide

    if args.ppg_enabled:
        mode = "screen-off service" if screen_off else "screen-on activity"
        print(
            f"Mode: capacitance (CPG) + front-camera PPG [{mode}] "
            f"(port {host_port}, ROI {roi:.2f}) — cover the front camera with a fingertip"
        )
    else:
        print("Mode: capacitance (CPG) only")

    if serial_ppg_wanted and serial_ppg_port:
        print(
            f"Serial MAX30101 PPG ON ({serial_ppg_port} @ {SERIAL_PPG_BAUD} baud) "
            "— primary reference for live FFT and quality scoring"
        )
    elif serial_ppg_wanted:
        print("Serial MAX30101 PPG: no port found — continuing without it")

    if guidance_enabled and parsed.contact_detect:
        guidance_enabled = False
        print(
            "Note: --contact-detect uses the contact viewer, which has no pressure "
            "coach; run without --contact-detect to get real-time guidance."
        )
    elif guidance_enabled:
        if parsed.guide_mode == opm.GUIDANCE_MODE_HRBAND:
            print(
                "Pressure coach ON [HR-band / finger]: adjust the hand during preview; "
                "recording locks the detected regions and begins coaching immediately. "
                "Switch modes live via the 'Coach mode' selector in the viewer."
            )
        else:
            print(
                "Pressure coach ON [PPG amplitude]: adjust the hand during preview; "
                "recording locks the detected regions with no adjustment delay. "
                "Switch modes live via the 'Coach mode' selector in the viewer."
            )
    if (serial_ppg_port or args.ppg_enabled) and not parsed.contact_detect:
        print(
            "Live CPG extraction: Top-4 PPG-corr mean "
            "(4 pixels per finger patch most correlated with the reference PPG)."
        )

    adb_exe = find_adb(args.adb)
    serial = resolve_adb_serial(adb_exe, args.serial or None)
    adb = Adb(adb_exe, serial)
    if args.run_viewer:
        if parsed.contact_detect:
            raise SystemExit(
                "--contact-detect uses the separate contact viewer and is not "
                "compatible with the finger/palm preview-lock recording controls."
            )
        return run_interactive(
            adb=adb,
            args=args,
            parsed=parsed,
            host_port=host_port,
            roi=roi,
            screen_off=screen_off,
            guidance_enabled=guidance_enabled,
            serial_ppg_port=serial_ppg_port,
        )

    run_dir = make_run_dir(
        args.name,
        output_path=parsed.path,
        exact_name=parsed.name,
    )
    write_metadata(
        run_dir,
        args,
        adb,
        roi,
        screen_off=screen_off,
        serial_ppg_port=serial_ppg_port,
        serial_ppg_enabled=bool(serial_ppg_port),
    )
    print(f"Recording capacitance ({args.source}, {args.read_mode}) to {run_dir}")

    stop_event = threading.Event()
    session_t0 = time.monotonic()
    device_epoch_anchor_ms = get_device_epoch_anchor(adb)
    label_panel = opm.ActivityLabelPanel(run_dir)
    existing_labels = load_activity_labels(labels_path_for_session(run_dir))
    if existing_labels:
        label_panel.labels = list(existing_labels)

    camera_control = CameraStreamControl() if args.ppg_enabled else None
    ppg_thread = None
    if args.ppg_enabled:
        ppg_thread = threading.Thread(
            target=record_ppg_camera,
            args=(run_dir, stop_event, session_t0, adb),
            kwargs={
                "host_port": host_port,
                "device_port": host_port,
                "roi": roi,
                "device_epoch_anchor_ms": device_epoch_anchor_ms,
                "screen_off": screen_off,
                "stream_control": camera_control,
            },
        )
        ppg_thread.start()

    serial_ppg_thread = None
    if serial_ppg_port:
        serial_settings = opm.Settings(
            **{
                **args.__dict__,
                "ppg_enabled": True,
                "ppg_port": serial_ppg_port,
                "ppg_baud": SERIAL_PPG_BAUD,
                "ppg_auto_kill_port_owner": opm.PPG_AUTO_KILL_PORT_OWNER,
            }
        )
        serial_ppg_thread = threading.Thread(
            target=opm.record_ppg_green,
            args=(run_dir, serial_settings, stop_event, session_t0),
            kwargs={
                "csv_name": SERIAL_PPG_CSV_NAME,
                "summary_name": SERIAL_PPG_SUMMARY_NAME,
            },
        )
        serial_ppg_thread.start()

    if args.run_viewer:
        result: dict[str, int] = {}

        def worker() -> None:
            result["status"] = opm.record_capacitance(
                adb, run_dir, args, stop_event, session_t0, device_epoch_anchor_ms
            )

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        cap_tailer = opm.CapHeatmapTailer(run_dir / CAP_CSV_NAME, args.view_invert_delta)
        camera_ppg_tailer = (
            opm.PpgLogTailer(run_dir / PPG_CSV_NAME) if args.ppg_enabled else None
        )
        external_ppg_tailer = (
            opm.PpgLogTailer(run_dir / SERIAL_PPG_CSV_NAME) if serial_ppg_port else None
        )
        reference_ppg_tailer = external_ppg_tailer or camera_ppg_tailer
        comparison_ppg_tailer = camera_ppg_tailer if external_ppg_tailer else None

        def calibrate_ae(_event=None) -> None:
            if camera_control is None:
                return
            if camera_control.request_calibration():
                print("Requested camera AE calibration (keep finger on the front camera).")
            else:
                print("Camera stream not ready — wait for frames, then try Calibrate AE again.")

        viewer = opm.LiveCsvViewer(
            run_dir=run_dir,
            refresh_ms=args.view_refresh_ms,
            cap_tailer=cap_tailer,
            ppg_tailer=reference_ppg_tailer,
            stop_event=stop_event,
            label_panel=label_panel,
            color_max=args.view_color_max,
            finger_detect_delay_s=args.finger_detect_delay_s,
            finger_patch_size=args.finger_patch_size,
            enable_pixel_stream=args.enable_pixel_stream,
            finger_patch_auto_detect_enabled=args.finger_patch_auto_detect_enabled,
            contact_detect_enabled=args.contact_detect_enabled,
            contact_delta_threshold=args.contact_delta_threshold,
            contact_z_threshold=args.contact_z_threshold,
            contact_min_blob_size=args.contact_min_blob_size,
            contact_log_metrics=args.contact_log_metrics,
            guidance_enabled=guidance_enabled,
            guidance_mode=parsed.guide_mode,
            cpg_extraction=opm.CPG_EXTRACTION_TOP4_PPG_CORR,
            serial_ppg_tailer=comparison_ppg_tailer,
            serial_ppg_label="cam PPG",
            ppg_label="MAX30101" if external_ppg_tailer is not None else "cam PPG",
            calibrate_ae_callback=calibrate_ae if camera_control is not None else None,
            live_quality_enabled=True,
        )
        print("Recording… close the viewer window to stop.")
        if camera_control is not None:
            print("Tip: cover the front camera, then click Calibrate AE in the viewer once.")
        viewer.show()
        thread.join()
        if ppg_thread is not None:
            ppg_thread.join()
        if serial_ppg_thread is not None:
            serial_ppg_thread.join()
        opm.finalize_session_metadata(run_dir, label_panel.labels)
        opm.build_regions_npz(run_dir)
        print(f"Wrote {run_dir}")
        return result.get("status", 1)

    print("Recording… press Ctrl+C to stop.")
    try:
        status = opm.record_capacitance(
            adb, run_dir, args, stop_event, session_t0, device_epoch_anchor_ms
        )
    except KeyboardInterrupt:
        stop_event.set()
        status = 0
    if ppg_thread is not None:
        ppg_thread.join()
    if serial_ppg_thread is not None:
        serial_ppg_thread.join()
    label_panel.save()
    opm.finalize_session_metadata(run_dir, label_panel.labels)
    opm.build_regions_npz(run_dir)
    print(f"Wrote {run_dir}")
    return status


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
