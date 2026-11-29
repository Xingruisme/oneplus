#!/usr/bin/env python3
"""Live thermal zone monitor for Android devices via adb.

Modified for OnePlus tablet thermal monitoring.

Flow after Start Recording:
  1. Prompts for trial number
  2. Records 60 s baseline
  3. Prompts APPLY HEAT
  4. Records heating period
  5. Prompts REMOVE HEAT
  6. Records cooldown
  7. Auto-stops and saves CSV/labels/metadata

Keyboard shortcuts:
  R  — start / stop protocol recording
  Q  — quit

Usage:
    python3 thermalzone_monitor_protocol.py --history 600
    python3 thermalzone_monitor_protocol.py --baseline-sec 60 --heat-sec 120 --cooldown-sec 120
"""

from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import os
import queue
import re
import select
import shlex
import shutil
import subprocess
import sys
import threading
import termios
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass
from tkinter import messagebox, simpledialog
from typing import NamedTuple

if not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = os.path.join("/private/tmp", "matplotlib-thermalzone")

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class ThermalZoneReading(NamedTuple):
    """Single thermal zone reading."""
    zone: str
    type_name: str
    temp_mc: int | None


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_ADB = os.path.join(
    SCRIPT_DIR, "..", "..", "..", "archive", "adb"
)


def adb_path() -> str:
    """Return adb from PATH, or the platform-tools-local adb binary."""
    resolved = shutil.which("adb")
    if resolved:
        return resolved
    local = os.path.abspath(LOCAL_ADB)
    if os.path.exists(local):
        return local
    raise SystemExit(
        "adb not found. Add adb to PATH or run from intermediate-temp/platform-tools/oneplus."
    )


def parse_int_list(value: str) -> list[int]:
    values: list[int] = []
    for part in str(value).split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    return values


def parse_float_list(value: str) -> list[float]:
    values: list[float] = []
    for part in str(value).split(","):
        part = part.strip()
        if part:
            values.append(float(part))
    return values


def finite_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def tail_plateau(values: list[float], fraction: float = 0.2) -> float | None:
    finite = [value for value in values if np.isfinite(value)]
    if not finite:
        return None
    tail_count = max(1, int(np.ceil(len(finite) * fraction)))
    return float(np.mean(finite[-tail_count:]))


def arduino_cooldown_plateau_temp(rows: list[dict], zone: str) -> float | None:
    cooldown_values: list[tuple[float, float]] = []
    all_values: list[tuple[float, float]] = []
    for row in rows:
        if row.get("zone") != zone:
            continue
        value = finite_float(row.get("temp_C"))
        elapsed = finite_float(row.get("recording_elapsed_s"))
        if value is None or elapsed is None:
            continue
        all_values.append((elapsed, value))
        if str(row.get("protocol_stage", "")).lower() == "cooldown":
            cooldown_values.append((elapsed, value))

    values = cooldown_values if cooldown_values else all_values
    values = sorted(values, key=lambda item: item[0])
    return tail_plateau([value for _elapsed, value in values])


class PersistentAdbShell:
    """Keep one adb shell open so repeated rooted thermal reads are cheap."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._counter = 0

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def run(self, command: str, timeout_s: float = 15.0) -> tuple[int, str, str]:
        with self._lock:
            self._ensure_started()
            assert self._proc is not None and self._proc.stdin is not None

            self._counter += 1
            marker = f"__THERMAL_MONITOR_DONE_{self._counter}__"
            self._proc.stdin.write(f"{command}\n")
            self._proc.stdin.write(f"echo {marker}:$?\n")
            self._proc.stdin.flush()

            lines: list[str] = []
            deadline = time.monotonic() + timeout_s
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._close_unlocked()
                    return 124, "", "persistent adb shell command timed out"
                try:
                    line = self._lines.get(timeout=remaining)
                except queue.Empty:
                    self._close_unlocked()
                    return 124, "", "persistent adb shell command timed out"
                if line is None:
                    self._close_unlocked()
                    return 1, "", "persistent adb shell exited"
                line = line.rstrip("\r\n")
                if line.startswith(f"{marker}:"):
                    status_text = line.split(":", 1)[1]
                    status = int(status_text) if status_text.isdigit() else 1
                    return status, "\n".join(lines).strip(), ""
                lines.append(line)

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return

        self._lines = queue.Queue()
        self._proc = subprocess.Popen(
            [adb_path(), "shell", "su"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()

    def _close_unlocked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write("exit\n")
                    proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            try:
                proc.terminate()
            except Exception:
                pass

    def _read_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._lines.put(line)
        finally:
            self._lines.put(None)


_THERMAL_SHELL = PersistentAdbShell()
_THERMAL_ZONE_TYPES: dict[str, str] | None = None


def run_adb_command(cmd: list[str]) -> str:
    """Run an adb shell command and return output."""
    try:
        result = subprocess.run(
            [adb_path(), "shell"] + cmd,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode != 0:
            raise SystemExit(f"adb command failed: {' '.join(cmd)}\n{result.stderr}")
        return result.stdout.strip()
    except FileNotFoundError:
        raise SystemExit("adb not found. Please install Android SDK platform tools.")
    except subprocess.TimeoutExpired:
        raise SystemExit("adb command timed out. Check device connection.")


def run_adb_shell(command: str) -> str:
    """Run one complete command string through adb shell."""
    try:
        result = subprocess.run(
            [adb_path(), "shell", command],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            raise SystemExit(f"adb command failed: {command}\n{result.stderr}")
        return result.stdout.strip()
    except FileNotFoundError:
        raise SystemExit("adb not found. Please install Android SDK platform tools.")
    except subprocess.TimeoutExpired:
        raise SystemExit("adb command timed out. Check device connection.")


def run_adb_shell_allow_error(command: str) -> tuple[int, str, str]:
    """Run one adb shell command and return status, stdout, stderr."""
    try:
        result = subprocess.run(
            [adb_path(), "shell", command],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.returncode, result.stdout.strip(), result.stderr.strip()
    except FileNotFoundError:
        raise SystemExit("adb not found. Please install Android SDK platform tools.")
    except subprocess.TimeoutExpired:
        raise SystemExit("adb command timed out. Check device connection.")


def read_thermal_zone_output(script: str) -> str:
    """Read thermal zones from rooted sysfs when needed."""
    persistent_code, persistent_stdout, persistent_stderr = _THERMAL_SHELL.run(
        script, timeout_s=60.0
    )
    if persistent_code == 0 and persistent_stdout:
        return persistent_stdout

    _THERMAL_SHELL.close()
    retry_code, retry_stdout, retry_stderr = _THERMAL_SHELL.run(script, timeout_s=60.0)
    if retry_code == 0 and retry_stdout:
        return retry_stdout

    details = retry_stderr or persistent_stderr or "thermal zone command produced no output"
    raise SystemExit(f"adb command failed: {script}\n{details}")


def discover_thermal_zone_types() -> dict[str, str]:
    global _THERMAL_ZONE_TYPES
    if _THERMAL_ZONE_TYPES is not None:
        return _THERMAL_ZONE_TYPES

    script = (
        "for z in /sys/class/thermal/thermal_zone*; do "
        "[ -d \"$z\" ] || continue; "
        "zone_type=$(cat \"$z/type\" 2>/dev/null || true); "
        "printf '%s\\t%s\\n' \"${z##*/}\" \"$zone_type\"; "
        "done"
    )
    output = read_thermal_zone_output(script)
    zone_types: dict[str, str] = {}
    for line in output.splitlines():
        try:
            zone_name, type_name = line.split("\t", 1)
        except ValueError:
            continue
        zone_types[zone_name] = type_name or "unknown"
    if not zone_types:
        raise SystemExit("Rooted sysfs thermal zone type discovery produced no rows.")
    _THERMAL_ZONE_TYPES = dict(sorted(zone_types.items(), key=lambda item: zone_index(item[0])))
    return _THERMAL_ZONE_TYPES


def parse_dumpsys_thermalservice(output: str) -> list[ThermalZoneReading]:
    """Parse non-root Android thermalservice temperatures."""
    section: list[tuple[str, str]] = []
    current: list[tuple[str, str]] = []
    cached: list[tuple[str, str]] = []
    target = None

    pattern = re.compile(r"Temperature\{mValue=([-\d.]+), .*?mName=([^,}]+)")
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line == "Current temperatures from HAL:":
            target = current
            continue
        if line == "Cached temperatures:":
            target = cached
            continue
        if line.endswith(":") and not line.startswith("Temperature{"):
            target = None
            continue
        if target is None:
            continue
        match = pattern.search(line)
        if match:
            target.append((match.group(2), match.group(1)))

    section = current or cached
    readings: list[ThermalZoneReading] = []
    seen: set[str] = set()
    for i, (name, value) in enumerate(section):
        if name in seen:
            continue
        seen.add(name)
        readings.append(
            ThermalZoneReading(
                zone=f"thermalservice_{i}",
                type_name=name,
                temp_mc=normalize_temp_mc(value),
            )
        )
    return readings


def read_thermalservice_zones() -> list[ThermalZoneReading]:
    code, stdout, stderr = run_adb_shell_allow_error("dumpsys thermalservice")
    if code != 0:
        print(f"Warning: dumpsys thermalservice failed: {stderr}", file=sys.stderr)
        return []
    return parse_dumpsys_thermalservice(stdout)


def normalize_temp_mc(raw_temp: str) -> int:
    """Return a thermal temp as millidegrees Celsius.

    Most Android thermal zones report millidegrees, but some kernels expose
    whole degrees or decimal Celsius values. Normalize them so saved CSVs and
    plots are consistent.
    """
    value = float(raw_temp.strip())
    if abs(value) < 200:
        value *= 1000.0
    return int(round(value))


def read_thermal_zones() -> list[ThermalZoneReading]:
    """Read all thermal zones from connected Android device."""
    zone_types = discover_thermal_zone_types()
    zone_paths = " ".join(f"/sys/class/thermal/{zone}" for zone in zone_types)
    script = (
        f"for z in {zone_paths}; do "
        "temp=$(cat \"$z/temp\" 2>/dev/null || true); "
        "printf '%s\\t%s\\n' \"${z##*/}\" \"$temp\"; "
        "done"
    )
    try:
        output = read_thermal_zone_output(script)
    except SystemExit as exc:
        raise SystemExit(f"Rooted sysfs thermal zones unavailable: {exc}") from exc

    if not output:
        raise SystemExit("Rooted sysfs thermal zone command produced no output.")

    temp_by_zone: dict[str, int | None] = {zone: None for zone in zone_types}
    for line in output.splitlines():
        try:
            zone_name, temp_str = line.split("\t", 1)
            temp_by_zone[zone_name] = normalize_temp_mc(temp_str) if temp_str.strip() else None
        except (ValueError, SystemExit) as e:
            print(f"Warning: Could not parse thermal zone line {line!r}: {e}", file=sys.stderr)
            continue

    readings = [
        ThermalZoneReading(zone=zone, type_name=zone_type, temp_mc=temp_by_zone.get(zone))
        for zone, zone_type in zone_types.items()
    ]
    if not readings:
        raise SystemExit("Rooted sysfs thermal zone command produced no parseable rows.")
    return readings


def zone_index(zone: str) -> int:
    """Extract numeric index from zone name for sorting."""
    match = re.search(r'(\d+)', zone)
    return int(match.group(1)) if match else 999


def collect_samples(num_samples: int, interval_s: float = 0.15) -> tuple[list[dict[str, int | None]], dict[str, str]]:
    """Collect multiple thermal zone samples for baseline calculation."""
    samples = []
    type_names = {}
    
    for i in range(num_samples):
        readings = read_thermal_zones()
        if readings:
            snapshot = {r.zone: r.temp_mc for r in readings}
            samples.append(snapshot)
            type_names.update({r.zone: r.type_name for r in readings})
        if i < num_samples - 1:
            time.sleep(interval_s)
    
    return samples, type_names


def group_exact_duplicates(samples: list[dict[str, int | None]]) -> dict[tuple, list[str]]:
    """Group zones that always report identical temperatures."""
    if not samples:
        return {}
    
    zones = list(samples[0].keys())
    
    # Build signature for each zone (tuple of all its readings)
    signatures = {}
    for zone in zones:
        sig = tuple(s.get(zone, -999999) for s in samples)
        signatures[zone] = sig
    
    # Group zones by signature
    groups = {}
    for zone, sig in signatures.items():
        if sig not in groups:
            groups[sig] = []
        groups[sig].append(zone)
    
    return groups

DEFAULT_UPDATE_INTERVAL_MS = 250
DEFAULT_HISTORY_LENGTH = 600
DEFAULT_BASELINE_SAMPLES = 5
DEFAULT_BASELINE_SEC = 60.0
DEFAULT_HEAT_SEC = 180.0
NUM_THERMISTORS = 1
if NUM_THERMISTORS == 3:
    DEFAULT_COOLDOWN_SEC = 1.0
elif NUM_THERMISTORS == 2:
    DEFAULT_COOLDOWN_SEC = 60.0
elif NUM_THERMISTORS == 1:
    DEFAULT_COOLDOWN_SEC = 1.0
elif NUM_THERMISTORS == 0:
    DEFAULT_COOLDOWN_SEC = 60.0
else:
    raise ValueError(f"NUM_THERMISTORS must be 0, 1, 2, or 3, got {NUM_THERMISTORS}")

TEMP_MIN_C = -10.0
TEMP_MAX_C = 130.0
PLOT_BASELINE_MIN_C = 20.0
PLOT_BASELINE_MAX_C = 80.0
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "thermal_log")

ARDUINO_THERMISTOR_CHANNELS = frozenset({"A0", "A1", "A2"})
ARDUINO_CHANNEL_ORDER = ("A0", "A1", "A2")
ARDUINO_CHANNEL_CSV_INDICES = {"A0": (1, 2), "A1": (3, 4), "A2": (5, 6)}
DEFAULT_ARDUINO_THERMISTOR = "A0"
ARDUINO_TYPE = "ground_truth_thermistor"
ARDUINO_BAUD = 9600
ARDUINO_SAMPLE_STALE_S = 2.0
ARDUINO_AUTO_KILL_PORT_OWNER = True
CAPACITANCE_FILE_SOURCES = {
    "oplus_touchpanel_delta": "/proc/touchpanel/debug_info/delta",
    "oplus_touchpanel_baseline": "/proc/touchpanel/debug_info/baseline",
    "nvt_raw": "/proc/nvt_raw",
    "nvt_baseline": "/proc/nvt_baseline",
    "nvt_diff": "/proc/nvt_diff",
    "nvt_heatmap": "/proc/nvt_heatmap",
}
FTS_CMD = "/sys/devices/platform/soc/890000.spi/spi_master/spi1/spi1.0/stm_fts_cmd"
CAPACITANCE_COMMAND_SOURCES = {
    "fts_mutual_raw": f"echo 13 > {shlex.quote(FTS_CMD)} && cat {shlex.quote(FTS_CMD)}",
}
CAPACITANCE_SOURCES = {
    **CAPACITANCE_COMMAND_SOURCES,
    **CAPACITANCE_FILE_SOURCES,
}
DEFAULT_CAPACITANCE_SOURCE = "oplus_touchpanel_delta"
DEFAULT_CAPACITANCE_RATE_HZ = 5.0
DEFAULT_CAPACITANCE_BASELINE_SAMPLES = 10
DEFAULT_CAPACITANCE_ACTIVE_THRESHOLD = 25.0


@dataclass(frozen=True)
class ResolvedCapacitanceSource:
    name: str
    kind: str
    command: str
    path: str
    probe_notes: list[str]


def _root_shell_status(command: str, timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            [adb_path(), "shell", f"su -c {shlex.quote(command)}"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        raise SystemExit("adb not found. Please install Android SDK platform tools.")
    except subprocess.TimeoutExpired:
        return 124, "", "adb root shell probe timed out"
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def capacitance_data_unavailable_reason(text: str) -> str | None:
    """Return a user-facing reason when a capacitance node is readable but inactive."""
    lowered = str(text).lower()
    if "not in resume over state" in lowered:
        return (
            "Touch panel returned 'Not in resume over state'. "
            "Keep the tablet display on while streaming capacitance maps."
        )
    return None


def acquire_screen_keep_awake() -> None:
    """Wake the display and keep it on so touch-panel debug nodes stay active."""
    try:
        adb = adb_path()
        subprocess.run(
            [adb, "shell", "su", "-c", "sh -c 'echo thermal_monitor > /sys/power/wake_lock'"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        subprocess.run(
            [adb, "shell", "settings", "put", "system", "screen_off_timeout", "2147483647"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        subprocess.run(
            [adb, "shell", "svc", "power", "stayon", "true"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        subprocess.run(
            [adb, "shell", "input", "keyevent", "224"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        subprocess.run(
            [adb, "shell", "wm", "dismiss-keyguard"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        pass


def release_screen_keep_awake() -> None:
    """Restore normal screen timeout after a keep-awake session."""
    try:
        adb = adb_path()
        subprocess.run(
            [adb, "shell", "su", "-c", "sh -c 'echo thermal_monitor > /sys/power/wake_unlock'"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        subprocess.run(
            [adb, "shell", "settings", "put", "system", "screen_off_timeout", "30000"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        subprocess.run(
            [adb, "shell", "svc", "power", "stayon", "false"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        pass


class ScreenWakePulse:
    """Periodically re-wake the display for devices that blank despite stayon."""

    def __init__(self, interval_s: float = 10.0) -> None:
        self.interval_s = max(0.0, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.interval_s <= 0 or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _loop(self) -> None:
        adb = adb_path()
        interval_s = max(2.0, self.interval_s)
        while not self._stop.wait(interval_s):
            for cmd in (
                [adb, "shell", "input", "keyevent", "224"],
                [adb, "shell", "wm", "dismiss-keyguard"],
                [adb, "shell", "svc", "power", "stayon", "true"],
            ):
                try:
                    subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                except Exception:
                    pass


def _probe_capacitance_source(source: str) -> tuple[bool, str]:
    if source in CAPACITANCE_FILE_SOURCES:
        path = CAPACITANCE_FILE_SOURCES[source]
        code, _stdout, stderr = _root_shell_status(f"test -r {shlex.quote(path)}")
        return code == 0, stderr
    if source in CAPACITANCE_COMMAND_SOURCES:
        command = CAPACITANCE_COMMAND_SOURCES[source]
        code, stdout, stderr = _root_shell_status(command, timeout=8.0)
        if code == 0 and re.search(r"-?\d+", stdout):
            return True, ""
        return False, stderr or stdout[:200]
    return False, "unknown source"


def _capacitance_probe_hints() -> str:
    command = (
        "printf 'proc candidates:\\n'; "
        "ls /proc 2>/dev/null | grep -iE 'nvt|touch|tp|goodix|fts|synaptics|himax|novatek' | head -50; "
        "printf '\\nsys candidates:\\n'; "
        "find /sys/devices -maxdepth 8 "
        "\\( -iname '*stm_fts_cmd*' -o -iname '*infoblock_getdata*' -o -iname '*nvt*' "
        "-o -iname '*goodix*' -o -iname '*touch*' \\) 2>/dev/null | head -80"
    )
    code, stdout, stderr = _root_shell_status(command, timeout=10.0)
    if code == 0 and stdout:
        return stdout
    return stderr or "no touch-controller-looking paths found by quick probe"


def resolve_capacitance_source(source: str, custom_path: str = "") -> ResolvedCapacitanceSource:
    if custom_path:
        return ResolvedCapacitanceSource(
            name="custom_file",
            kind="file",
            command=f"cat {shlex.quote(custom_path)}",
            path=custom_path,
            probe_notes=["custom path supplied"],
        )

    if source in CAPACITANCE_FILE_SOURCES:
        path = CAPACITANCE_FILE_SOURCES[source]
        return ResolvedCapacitanceSource(
            name=source,
            kind="file",
            command=f"cat {shlex.quote(path)}",
            path=path,
            probe_notes=["static source mapping"],
        )
    if source in CAPACITANCE_COMMAND_SOURCES:
        return ResolvedCapacitanceSource(
            name=source,
            kind="command",
            command=CAPACITANCE_COMMAND_SOURCES[source],
            path=FTS_CMD,
            probe_notes=["static source mapping"],
        )
    raise SystemExit(f"Unknown capacitance source: {source}")


def arduino_channels_for_count(num_thermistors: int) -> tuple[str, ...]:
    if num_thermistors not in (0, 1, 2, 3):
        raise ValueError(f"NUM_THERMISTORS must be 0, 1, 2, or 3, got {num_thermistors}")
    return ARDUINO_CHANNEL_ORDER[:num_thermistors]


def parse_arduino_channels(value: str) -> tuple[str, ...]:
    """Parse comma-separated Arduino channels, e.g. 'A1,A2'."""
    channels: list[str] = []
    seen: set[str] = set()
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        normalized = part.upper()
        if normalized not in ARDUINO_THERMISTOR_CHANNELS:
            raise ValueError(
                f"Arduino thermistor channel must be one of {sorted(ARDUINO_THERMISTOR_CHANNELS)}, "
                f"got {part!r}"
            )
        if normalized in seen:
            raise ValueError(f"Duplicate Arduino thermistor channel: {normalized}")
        seen.add(normalized)
        channels.append(normalized)
    if not channels:
        raise ValueError("Arduino channel list must include at least one of A0, A1, A2")
    if len(channels) > 3:
        raise ValueError("Arduino channel list supports at most 3 channels")
    return tuple(channels)


def arduino_zone_name(channel: str) -> str:
    normalized = channel.strip().upper()
    if normalized not in ARDUINO_THERMISTOR_CHANNELS:
        raise ValueError(
            f"Arduino thermistor channel must be one of {sorted(ARDUINO_THERMISTOR_CHANNELS)}, "
            f"got {channel!r}"
        )
    return f"arduino_thermistor_{normalized}"


# Backward-compatible default zone name for callers that import this module constant.
ARDUINO_ZONE = arduino_zone_name(DEFAULT_ARDUINO_THERMISTOR)

# Thermal zone types found on the OnePlus tablet. Default recording tracks all
# zones; this set is only used when --target-only is explicitly passed.
TARGET_TYPES = {
    "soc_max", "cpu_big1", "cpu_big2", "cpu_big3", "cpu_big4", "cpu_big5",
    "cpu_bigbig1", "cpu_big6", "cpu_bigbig2", "cpu_little1", "cpu_little2",
    "cpu_little3", "cpu_little4", "gpu1", "gpu2", "apu1", "apu2", "apu3",
    "apu4", "dram_ch2", "dram_ch0", "soc_top", "dram_ch3", "dram_ch1",
    "soc_mm", "md1", "md2", "md3", "ap_ntc", "ltepa_ntc", "nrpa_ntc",
    "quiet_ntc", "pmic6363_vio18", "pmic6363_vs1_vs3", "pmic6363_bk3_bk7",
    "pmic6363_vs2", "pmic6373_bk0", "pmic6373_ldo", "pmic6373_bk3_bk7",
    "pmic6373_bk4_bk8", "pmic6338_ts", "consys", "flashlight_ntc",
    "mtk-battery", "battery", "mtk-master-charger", "mtk-slave-charger",
    "mtk-mst-div-charger", "mtk-slv-div-charger", "charge_pump_temp",
    "sub_batt_temp", "shell_front", "shell_frame", "shell_back",
}

C = {
    "bg": "#ffffff",
    "panel": "#f2f2f2",
    "card": "#f8f8f8",
    "accent": "#dddddd",
    "green": "#1a7a4a",
    "blue": "#1a6abf",
    "yellow": "#b36b00",
    "red": "#c0392b",
    "text": "#111111",
    "subtext": "#555555",
    "plot_bg": "#ffffff",
}


def is_plausible_temp_c(temp_c: float | str | None) -> bool:
    if temp_c is None or temp_c == "":
        return False
    try:
        value = float(temp_c)
    except (TypeError, ValueError):
        return False
    return TEMP_MIN_C <= value <= TEMP_MAX_C


def sanitize_temps_c(temps_c: np.ndarray) -> np.ndarray:
    out = temps_c.copy()
    out[(out < TEMP_MIN_C) | (out > TEMP_MAX_C)] = np.nan
    return out


def pick_unique_zones(samples: list[dict[str, int]]) -> list[str]:
    groups = group_exact_duplicates(samples)
    representatives = [min(zones, key=zone_index) for zones in groups.values()]
    representatives.sort(key=zone_index)
    return representatives


def snapshot_to_vector(
    snapshot: dict[str, int | None], zones: list[str], delta_from: np.ndarray | None
) -> np.ndarray:
    temps_c = np.array(
        [
            (snapshot.get(z) / 1000.0) if snapshot.get(z) is not None else np.nan
            for z in zones
        ],
        dtype=float,
    )
    temps_c = sanitize_temps_c(temps_c)
    if delta_from is not None:
        with np.errstate(invalid="ignore"):
            temps_c = temps_c - delta_from
    return temps_c


def compute_baseline_c(samples: list[dict[str, int | None]], zones: list[str]) -> np.ndarray:
    baseline = np.full(len(zones), np.nan)
    for i, zone in enumerate(zones):
        vals = [
            s[zone] / 1000.0
            for s in samples
            if zone in s
            and s[zone] is not None
            and is_plausible_temp_c(s[zone] / 1000.0)
        ]
        if vals:
            baseline[i] = float(np.mean(vals))
    return baseline


def safe_name(text: str) -> str:
    text = str(text).strip().replace(" ", "_")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "", text)
    return text or "unknown"


def find_arduino_port(requested: str) -> str:
    if requested:
        return requested
    candidates: list[str] = []
    for pattern in ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.SLAB_USBtoUART*"):
        candidates.extend(sorted(glob.glob(pattern)))
    if not candidates:
        raise FileNotFoundError("No Arduino serial port found")
    return candidates[0]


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
    pids: list[int] = []
    for line in result.stdout.splitlines():
        try:
            pids.append(int(line.strip()))
        except ValueError:
            continue
    return pids


def kill_port_owners(port: str) -> str:
    pids = [pid for pid in port_owner_pids(port) if pid != os.getpid()]
    for pid in pids:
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


def open_serial_port(port: str, auto_kill_port_owner: bool) -> int:
    try:
        return os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == 16 and auto_kill_port_owner:
            owner_text = port_owner_details(port)
            killed = kill_port_owners(port)
            try:
                return os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            except OSError as retry_exc:
                details = f"{retry_exc.strerror}; auto-killed port owner PID(s): {killed or 'none'}"
                if owner_text:
                    details += f"\n{owner_text}"
                raise OSError(retry_exc.errno, details, retry_exc.filename) from retry_exc
        raise


@dataclass(frozen=True)
class ArduinoSample:
    host_time_s: float
    arduino_elapsed_s: float | None
    raw_adc: float | None
    temp_c: float


class ArduinoThermistorReader:
    def __init__(
        self,
        port: str,
        baud: int,
        auto_kill_port_owner: bool,
        channels: tuple[str, ...] | None = None,
        channel: str | None = None,
    ) -> None:
        self.requested_port = port
        self.baud = baud
        self.auto_kill_port_owner = auto_kill_port_owner
        if channels is None:
            if channel is None:
                channels = arduino_channels_for_count(NUM_THERMISTORS)
            else:
                channels = (arduino_zone_name(channel).rsplit("_", 1)[-1],)
        self.channels = tuple(
            arduino_zone_name(ch).rsplit("_", 1)[-1] for ch in channels
        )
        if not self.channels:
            raise ValueError("ArduinoThermistorReader requires at least one channel")
        self.channel = self.channels[0]
        self.port = ""
        self.error = ""
        self.samples = 0
        self._lock = threading.Lock()
        self._latest_by_channel: dict[str, ArduinoSample] = {}
        self._running = False
        self._thread: threading.Thread | None = None
        self._fd: int | None = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def latest(
        self,
        channel: str | None = None,
        max_age_s: float = ARDUINO_SAMPLE_STALE_S,
    ) -> ArduinoSample | None:
        normalized = arduino_zone_name(channel or self.channels[0]).rsplit("_", 1)[-1]
        with self._lock:
            sample = self._latest_by_channel.get(normalized)
        if sample is None or time.time() - sample.host_time_s > max_age_s:
            return None
        return sample

    def _read_loop(self) -> None:
        pending_time_s: float | None = None
        pending_raw: float | None = None
        try:
            self.port = find_arduino_port(self.requested_port)
            self._fd = open_serial_port(self.port, self.auto_kill_port_owner)
            configure_serial(self._fd, self.baud)
            channel_text = ", ".join(self.channels)
            print(
                f"✓ Arduino thermistor(s) {channel_text} connected: "
                f"{self.port} @ {self.baud} baud"
            )
            buffer = bytearray()
            while self._running:
                readable, _, _ = select.select([self._fd], [], [], 0.1)
                if not readable:
                    continue
                chunk = os.read(self._fd, 4096)
                if not chunk:
                    continue
                buffer.extend(chunk)
                while b"\n" in buffer:
                    raw_line, _, buffer = buffer.partition(b"\n")
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if (
                        not line
                        or line.startswith("=")
                        or line.startswith("T2 ")
                        or line.lower().startswith("time_s")
                    ):
                        continue
                    pending_time_s, pending_raw = self._accept_line(
                        line, pending_time_s, pending_raw
                    )
        except Exception as exc:
            self.error = str(exc)
            print(f"Arduino thermistor unavailable: {exc}", file=sys.stderr)

    def _accept_line(
        self,
        line: str,
        pending_time_s: float | None,
        pending_raw: float | None,
    ) -> tuple[float | None, float | None]:
        if line.startswith("Time:"):
            match = re.search(r"([-+]?\d+(?:\.\d+)?)", line)
            return (float(match.group(1)) if match else None), pending_raw
        if line.startswith("Raw ADC:"):
            match = re.search(r"([-+]?\d+(?:\.\d+)?)", line)
            return pending_time_s, (float(match.group(1)) if match else None)
        if line.startswith("Temperature:"):
            match = re.search(r"([-+]?\d+(?:\.\d+)?)", line)
            if match:
                self._store_sample(
                    self.channels[0],
                    float(match.group(1)),
                    pending_time_s,
                    pending_raw,
                )
            return pending_time_s, pending_raw

        parts = [part.strip() for part in line.split(",")]
        if len(parts) in (6, 10):
            try:
                elapsed_s = float(parts[0])
                for channel in self.channels:
                    raw_idx, temp_idx = ARDUINO_CHANNEL_CSV_INDICES[channel]
                    if temp_idx >= len(parts):
                        continue
                    self._store_sample(
                        channel,
                        float(parts[temp_idx]),
                        elapsed_s,
                        float(parts[raw_idx]),
                    )
            except ValueError:
                pass
            return pending_time_s, pending_raw
        if len(parts) >= 3:
            try:
                self._store_sample(
                    self.channels[0],
                    float(parts[2]),
                    float(parts[0]) / 1000.0,
                    float(parts[1]),
                )
            except ValueError:
                pass
        return pending_time_s, pending_raw

    def _store_sample(
        self,
        channel: str,
        temp_c: float,
        arduino_elapsed_s: float | None,
        raw_adc: float | None,
    ) -> None:
        sample = ArduinoSample(
            host_time_s=time.time(),
            arduino_elapsed_s=arduino_elapsed_s,
            raw_adc=raw_adc,
            temp_c=temp_c,
        )
        with self._lock:
            self._latest_by_channel[channel] = sample
            self.samples += 1


def parse_capacitance_matrix(lines: list[str]) -> np.ndarray:
    labelled_rows: list[list[int]] = []
    for line in lines:
        match = re.match(r"^\s*\[\s*\d+\]\s*(.*)$", line)
        if not match:
            continue
        row_values = [int(value) for value in re.findall(r"-?\d+", match.group(1))]
        if row_values:
            labelled_rows.append(row_values)
    if labelled_rows:
        widths = {len(row) for row in labelled_rows}
        if len(widths) != 1:
            raise ValueError(f"capacitance labelled rows had inconsistent widths: {sorted(widths)}")
        return np.asarray(labelled_rows, dtype=float)

    text = "\n".join(lines).strip()
    cleaned = text.strip("{} \r\n\t")
    parts = re.split(r"\s+", cleaned) if cleaned else []
    if len(parts) >= 4:
        try:
            err = int(parts[0], 16) if re.search(r"[A-Fa-f]", parts[0]) else int(parts[0], 0)
            rows = int(parts[1], 0)
            cols = int(parts[2], 0)
            values = [int(value, 0) for value in parts[3:]]
        except ValueError:
            err = -1
            rows = cols = 0
            values = []
        if err == 0 and rows > 0 and cols > 0 and len(values) == rows * cols:
            return np.asarray(values, dtype=float).reshape(rows, cols)

    values: list[int] = []
    for line in lines:
        values.extend(int(value) for value in re.findall(r"-?\d+", line))
    if not values:
        inactive = capacitance_data_unavailable_reason("\n".join(lines))
        if inactive:
            raise ValueError(inactive)
        raise ValueError("capacitance frame contained no numeric values")
    if len(values) >= 1600:
        values = values[-1600:]
        return np.asarray(values, dtype=float).reshape(50, 32)
    return np.asarray(values, dtype=float).reshape(1, len(values))


def write_np_matrix_csv(path: str, matrix: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savetxt(path, matrix, delimiter=",", fmt="%.6g")


def capacitance_summary(matrix: np.ndarray, prefix: str) -> dict[str, float | int]:
    flat = matrix.ravel()
    return {
        f"{prefix}_min": float(np.min(flat)),
        f"{prefix}_max": float(np.max(flat)),
        f"{prefix}_mean": float(np.mean(flat)),
        f"{prefix}_median": float(np.median(flat)),
        f"{prefix}_std": float(np.std(flat)),
        f"{prefix}_sum": float(np.sum(flat)),
        f"{prefix}_abs_sum": float(np.sum(np.abs(flat))),
        f"{prefix}_nonzero": int(np.count_nonzero(flat)),
    }


class CapacitanceMapRecorder:
    """Background Novatek capacitance matrix logger aligned to protocol time."""

    def __init__(
        self,
        *,
        output_dir: str,
        source: ResolvedCapacitanceSource,
        rate_hz: float,
        baseline_samples: int,
        active_threshold: float,
        save_matrices: bool,
        recording_start_time: float,
        protocol_stage_fn,
    ) -> None:
        self.output_dir = output_dir
        self.source = source.name
        self.source_kind = source.kind
        self.source_command = source.command
        self.source_path = source.path
        self.probe_notes = source.probe_notes
        self.rate_hz = rate_hz
        self.baseline_samples = baseline_samples
        self.active_threshold = active_threshold
        self.save_matrices = save_matrices
        self.recording_start_time = recording_start_time
        self.protocol_stage_fn = protocol_stage_fn

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._summary_rows: list[dict[str, object]] = []
        self._active_rows: list[dict[str, object]] = []
        self._baseline_frames: list[np.ndarray] = []
        self._baseline: np.ndarray | None = None
        self._noise: np.ndarray | None = None
        self._raw_lines: list[str] = []
        self._parse_errors = 0
        self._error = ""
        self._started = time.time()
        self._completed: float | None = None

    def start(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        if self.save_matrices:
            os.makedirs(os.path.join(self.output_dir, "matrices", self.source), exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, "signed_delta_matrices"), exist_ok=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, object]:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=4.0)
        self._completed = time.time()
        self._write_outputs()
        return self.metadata()

    def metadata(self) -> dict[str, object]:
        duration = (self._completed or time.time()) - self._started
        return {
            "enabled": True,
            "output_dir": self.output_dir,
            "source": self.source,
            "source_kind": self.source_kind,
            "source_path": self.source_path,
            "probe_notes": self.probe_notes,
            "rate_hz": self.rate_hz,
            "baseline_samples": self.baseline_samples,
            "active_threshold_abs_delta": self.active_threshold,
            "save_matrices": self.save_matrices,
            "frames": len(self._summary_rows),
            "active_pixel_rows": len(self._active_rows),
            "parse_errors": self._parse_errors,
            "error": self._error,
            "duration_s": duration,
            "achieved_rate_hz": len(self._summary_rows) / duration if duration > 0 else 0.0,
            "files": {
                "summary_csv": os.path.join(self.output_dir, "summary.csv"),
                "active_pixels_csv": os.path.join(self.output_dir, "active_pixels.csv"),
                "baseline_csv": os.path.join(self.output_dir, "baseline.csv"),
                "baseline_noise_csv": os.path.join(self.output_dir, "baseline_noise.csv"),
                "raw_stream_txt": os.path.join(self.output_dir, "raw_stream.txt"),
                "metadata_json": os.path.join(self.output_dir, "metadata.json"),
            },
        }

    def _run(self) -> None:
        sleep_clause = "" if self.rate_hz <= 0 else f" sleep {1.0 / self.rate_hz:.9f};"
        remote_loop = (
            "while true; do "
            "date +%s%N; "
            f"{self.source_command}; "
            "status=$?; "
            "[ \"$status\" -eq 0 ] || { echo CAPACITANCE_SOURCE_ERROR:$status; exit \"$status\"; }; "
            "echo FRAME_END;"
            f"{sleep_clause} "
            "done"
        )
        command = f"su -c {shlex.quote(remote_loop)}"
        try:
            self._proc = subprocess.Popen(
                [adb_path(), "shell", command],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
            )
            if self._proc.stdout is None:
                self._error = "failed to open adb capacitance stream"
                return
            self._read_stream(self._proc.stdout)
        except Exception as exc:
            self._error = str(exc)
        finally:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass

    def _read_stream(self, stdout) -> None:
        frame_lines: list[str] = []
        device_timestamp_ns = ""
        sample = 0
        while not self._stop.is_set():
            readable, _, _ = select.select([stdout], [], [], 0.25)
            if not readable:
                if self._proc is not None and self._proc.poll() is not None:
                    break
                continue
            line = stdout.readline()
            if not line:
                if self._proc is not None and self._proc.poll() is not None:
                    break
                continue
            self._raw_lines.append(line)
            stripped = line.strip()
            if stripped == "FRAME_END":
                try:
                    matrix = parse_capacitance_matrix(frame_lines)
                    self._handle_matrix(sample, matrix, device_timestamp_ns)
                    sample += 1
                except Exception as exc:
                    self._parse_errors += 1
                    self._error = str(exc)
                frame_lines = []
                device_timestamp_ns = ""
                continue
            if stripped.startswith("CAPACITANCE_SOURCE_ERROR:") or "No such file or directory" in stripped:
                self._error = stripped
                break
            if re.fullmatch(r"\d{13,}", stripped):
                device_timestamp_ns = stripped
                frame_lines = []
                continue
            frame_lines.append(line)

    def _handle_matrix(self, sample: int, matrix: np.ndarray, device_timestamp_ns: str) -> None:
        now = time.time()
        rec_elapsed = now - self.recording_start_time
        stage = self.protocol_stage_fn()
        baseline_ready = self._baseline is not None
        row: dict[str, object] = {
            "sample": sample,
            "timestamp_ms": int(now * 1000),
            "timestamp_readable": datetime.datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
            "recording_elapsed_s": rec_elapsed,
            "protocol_stage": stage,
            "device_timestamp_ns": device_timestamp_ns,
            "baseline_ready": int(baseline_ready),
            "rows": matrix.shape[0],
            "cols": matrix.shape[1],
        }
        row.update(capacitance_summary(matrix, self.source))

        if self._baseline is None:
            self._baseline_frames.append(matrix)
            if len(self._baseline_frames) >= self.baseline_samples:
                stack = np.stack(self._baseline_frames)
                self._baseline = np.median(stack, axis=0)
                self._noise = np.median(np.abs(stack - self._baseline), axis=0)
            with self._lock:
                self._summary_rows.append(row)
            return

        signed_delta = matrix - self._baseline
        abs_delta = np.abs(signed_delta)
        active_mask = abs_delta >= self.active_threshold
        active_pixels = int(np.count_nonzero(active_mask))
        peak_y, peak_x = np.unravel_index(int(np.argmax(abs_delta)), abs_delta.shape)
        active_values = abs_delta[active_mask]
        total_abs = float(active_values.sum()) if active_values.size else 0.0
        if total_abs > 0:
            yy, xx = np.mgrid[: abs_delta.shape[0], : abs_delta.shape[1]]
            center_x: float | str = float((abs_delta * active_mask * xx).sum() / total_abs)
            center_y: float | str = float((abs_delta * active_mask * yy).sum() / total_abs)
            mean_active: float | str = float(total_abs / max(active_pixels, 1))
        else:
            center_x = center_y = mean_active = ""

        row.update(capacitance_summary(signed_delta, "signed_delta"))
        row.update({
            "active_pixels": active_pixels,
            "active_fraction": active_pixels / abs_delta.size,
            "active_abs_sum": total_abs,
            "active_mean_abs_delta": mean_active,
            "active_center_x": center_x,
            "active_center_y": center_y,
            "peak_x": int(peak_x),
            "peak_y": int(peak_y),
            "peak_signed_delta": float(signed_delta[peak_y, peak_x]),
            "peak_abs_delta": float(abs_delta[peak_y, peak_x]),
        })

        if self.save_matrices:
            matrix_file = os.path.join("matrices", self.source, f"{sample:06d}.csv")
            delta_file = os.path.join("signed_delta_matrices", f"{sample:06d}.csv")
            write_np_matrix_csv(os.path.join(self.output_dir, matrix_file), matrix)
            write_np_matrix_csv(os.path.join(self.output_dir, delta_file), signed_delta)
            row["matrix_file"] = matrix_file
            row["signed_delta_matrix_file"] = delta_file

        active_indices = np.argwhere(active_mask)
        active_rows = [
            {
                "sample": sample,
                "recording_elapsed_s": rec_elapsed,
                "protocol_stage": stage,
                "row": int(y),
                "col": int(x),
                "signed_delta": float(signed_delta[y, x]),
                "abs_delta": float(abs_delta[y, x]),
                "raw_value": float(matrix[y, x]),
                "baseline_value": float(self._baseline[y, x]),
            }
            for y, x in active_indices
        ]

        with self._lock:
            self._summary_rows.append(row)
            self._active_rows.extend(active_rows)

    def _write_outputs(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        with self._lock:
            summary_rows = list(self._summary_rows)
            active_rows = list(self._active_rows)
        self._write_rows_csv(os.path.join(self.output_dir, "summary.csv"), summary_rows)
        self._write_rows_csv(os.path.join(self.output_dir, "active_pixels.csv"), active_rows)
        if self._baseline is not None:
            write_np_matrix_csv(os.path.join(self.output_dir, "baseline.csv"), self._baseline)
        if self._noise is not None:
            write_np_matrix_csv(os.path.join(self.output_dir, "baseline_noise.csv"), self._noise)
        with open(os.path.join(self.output_dir, "raw_stream.txt"), "w") as fh:
            fh.write("".join(self._raw_lines))
        with open(os.path.join(self.output_dir, "metadata.json"), "w") as fh:
            json.dump(self.metadata(), fh, indent=2)

    @staticmethod
    def _write_rows_csv(path: str, rows: list[dict[str, object]]) -> None:
        if not rows:
            with open(path, "w") as fh:
                fh.write("")
            return
        fieldnames = list(rows[0])
        extras = sorted({key for row in rows for key in row} - set(fieldnames))
        fieldnames.extend(extras)
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


class ThermalZoneMonitor:
    def __init__(
        self,
        root: tk.Tk,
        *,
        update_interval_ms: int,
        history_length: int,
        unique_only: bool,
        target_only: bool,
        show_delta: bool,
        baseline_samples: int,
        data_dir: str,
        baseline_sec: float,
        heat_sec: float,
        cooldown_sec: float,
        arduino_enabled: bool,
        arduino_port: str,
        arduino_baud: int,
        arduino_auto_kill_port_owner: bool,
        num_thermistors: int,
        arduino_channels: tuple[str, ...] | None = None,
        keep_screen_on: bool,
        keep_screen_on_pulse_sec: float,
        freeze_screen_input: bool,
        screen_off_during_recording: bool,
        contact_calibration: bool,
        contact_regions: list[int],
        contact_temps_c: list[float],
        contact_temp_source: str,
        contact_label_source: str,
        contact_notes: str,
        capacitance_map_enabled: bool,
        capacitance_source: str,
        capacitance_path: str,
        capacitance_rate_hz: float,
        capacitance_baseline_samples: int,
        capacitance_active_threshold: float,
        capacitance_save_matrices: bool,
    ) -> None:
        self.root = root
        self.update_interval_ms = update_interval_ms
        self.history_length = history_length
        self.unique_only = unique_only
        self.target_only = target_only
        self.show_delta = show_delta
        self.baseline_samples = baseline_samples
        self.data_dir = data_dir
        self.baseline_sec = baseline_sec
        self.heat_sec = heat_sec
        self.cooldown_sec = cooldown_sec
        # An explicit --arduino-channels selection (for example, A1) must win
        # over the count-based default.  Previously this always rebuilt the
        # first N channels, silently changing --arduino-channels A1 to A0.
        if arduino_channels is not None:
            self.arduino_channels = tuple(arduino_channels)
            self.num_thermistors = len(self.arduino_channels)
        else:
            self.num_thermistors = max(0, int(num_thermistors))
            self.arduino_channels = arduino_channels_for_count(self.num_thermistors)
        self.arduino_zones = [arduino_zone_name(channel) for channel in self.arduino_channels]
        # 0 thermistors means Arduino GT is fully off (same as --no-arduino).
        self.arduino_enabled = bool(arduino_enabled) and self.num_thermistors > 0
        self.arduino_zone = self.arduino_zones[0] if self.arduino_zones else ""
        self.arduino_channel = self.arduino_channels[0] if self.arduino_channels else ""
        self.keep_screen_on = keep_screen_on
        self.keep_screen_on_pulse_sec = keep_screen_on_pulse_sec
        self.freeze_screen_input = freeze_screen_input
        self.screen_off_during_recording = screen_off_during_recording
        self.contact_calibration = contact_calibration
        self.contact_regions = contact_regions
        self.contact_temps_c = contact_temps_c
        self.contact_temp_source = contact_temp_source
        self.contact_label_source = contact_label_source
        self.contact_notes = contact_notes
        self.capacitance_map_enabled = capacitance_map_enabled
        self.capacitance_source = capacitance_source
        self.capacitance_path = capacitance_path
        self.resolved_capacitance_source: ResolvedCapacitanceSource | None = None
        if self.capacitance_map_enabled:
            self.resolved_capacitance_source = resolve_capacitance_source(
                self.capacitance_source,
                self.capacitance_path,
            )
            print(
                "✓ Capacitance source: "
                f"{self.resolved_capacitance_source.name} "
                f"({self.resolved_capacitance_source.kind}, {self.resolved_capacitance_source.path})"
            )
        self.capacitance_rate_hz = capacitance_rate_hz
        self.capacitance_baseline_samples = capacitance_baseline_samples
        self.capacitance_active_threshold = capacitance_active_threshold
        self.capacitance_save_matrices = capacitance_save_matrices
        self._capacitance_recorder: CapacitanceMapRecorder | None = None
        self._last_capacitance_metadata: dict[str, object] | None = None
        self.arduino = (
            ArduinoThermistorReader(
                arduino_port,
                arduino_baud,
                arduino_auto_kill_port_owner,
                channels=self.arduino_channels,
            )
            if self.arduino_enabled
            else None
        )

        self.zones: list[str] = []
        self.type_names: dict[str, str] = {}
        self.baseline: np.ndarray | None = None
        self.plot_zone_indices: list[int] = []

        self.running = False
        self._screen_guard_stop = threading.Event()
        self._screen_guard_thread: threading.Thread | None = None
        self._screen_input_frozen = False
        self._rx_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._start_t = 0.0
        self._t_buf: deque[float] = deque(maxlen=history_length)
        self._history: deque[np.ndarray] = deque(maxlen=history_length)
        self._frame_count = 0
        self._last_hz = 0.0

        self.recording = False
        self._rec_rows: list[dict] = []
        self._rec_start = 0.0
        self._protocol_after_ids: list[str] = []
        self._protocol_stage = "idle"

        self._trial_number = ""
        self._recording_name = ""

        self._live_labels: list[tuple[float, str]] = []
        self._label_artists: list = []

        os.makedirs(self.data_dir, exist_ok=True)

        title = "OnePlus Tablet Contact Calibration Monitor" if self.contact_calibration else "OnePlus Tablet Thermal Zone Monitor"
        self.root.title(title)
        self.root.geometry("1280x800")
        self.root.minsize(1000, 680)
        self.root.configure(bg=C["bg"])

        if not self._initialize_zones():
            self.root.after(100, self.root.destroy)
            return
        if self.arduino is not None:
            for arduino_zone in self.arduino_zones:
                self.type_names[arduino_zone] = ARDUINO_TYPE
                self.zones.append(arduino_zone)
                if self.baseline is not None:
                    self.baseline = np.append(self.baseline, np.nan)
                self.plot_zone_indices.append(len(self.zones) - 1)
            self.arduino.start()
            channel_text = ", ".join(self.arduino_channels)
            print(f"Arduino thermistor(s) {channel_text} enabled; waiting for serial samples...")

        self._build_ui()
        self._setup_shortcuts()
        if self.keep_screen_on:
            self._acquire_wake_lock()
            if self.freeze_screen_input:
                self._freeze_screen_input()
            self._start_screen_guard()

        self.running = True
        self._start_t = time.time()
        self._rx_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._rx_thread.start()

        self._anim = FuncAnimation(
            self._fig,
            self._animate,
            interval=self.update_interval_ms,
            blit=False,
            cache_frame_data=False,
        )
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _acquire_wake_lock(self) -> None:
        """Acquire a wake lock to keep the screen on during thermal monitoring."""
        try:
            adb = adb_path()
            # Try multiple methods to keep screen on
            
            # Method 1: Wake lock (may not be supported on all devices)
            cmd = [adb, "shell", "su", "-c", "sh -c 'echo thermal_monitor > /sys/power/wake_lock'"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            
            # Method 2: Set screen timeout to maximum and keep screen on
            subprocess.run(
                [adb, "shell", "settings", "put", "system", "screen_off_timeout", "2147483647"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            # Method 3: Disable screen sleep
            subprocess.run(
                [adb, "shell", "svc", "power", "stayon", "true"],
                capture_output=True,
                text=True,
                timeout=5
            )

            # Wake immediately in case the display was already blanked.
            subprocess.run(
                [adb, "shell", "input", "keyevent", "224"],
                capture_output=True,
                text=True,
                timeout=5
            )
            subprocess.run(
                [adb, "shell", "wm", "dismiss-keyguard"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            print("✓ Screen keep-awake enabled during monitoring")
            
        except Exception as e:
            # Silently continue if wake lock fails
            pass

    def _freeze_screen_input(self) -> None:
        """Best-effort Android UI/touch freeze while keeping the display awake."""
        adb = adb_path()
        blocked_anything = False

        # Non-root: block status/nav affordances where supported. This does not
        # disable all touch input, but prevents common accidental system gestures.
        for cmd in (
            [adb, "shell", "cmd", "statusbar", "disable", "expand,notifications,quick_settings,home,recent,back"],
            [adb, "shell", "settings", "put", "global", "policy_control", "immersive.full=*"],
        ):
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                blocked_anything = blocked_anything or result.returncode == 0
            except Exception:
                pass

        # Root path: disable touchscreen-like input devices. Prefer kernel
        # enabled switches when present, then fall back to hiding matching
        # /dev/input/event* nodes from Android's input stack. Original modes are
        # saved on-device so cleanup can restore them exactly.
        script = r"""
state=/data/local/tmp/thermal_monitor_input_freeze_modes.txt
: > "$state"
enabled_state=/data/local/tmp/thermal_monitor_input_enabled_paths.txt
: > "$enabled_state"
driver_state=/data/local/tmp/thermal_monitor_input_driver_unbinds.txt
: > "$driver_state"

for f in /sys/class/input/input*/name; do
  [ -f "$f" ] || continue
  name="$(cat "$f" 2>/dev/null | tr '[:upper:]' '[:lower:]')"
  case "$name" in
    *touch*|*touchscreen*|*touchpad*|*tp*|*fts*|*goodix*|*synaptics*|*himax*)
      enabled="${f%/name}/enabled"
      if [ -w "$enabled" ]; then
        echo 0 > "$enabled"
        echo "$enabled" >> "$enabled_state"
        echo "$enabled"
      fi
      ;;
  esac
done

awk '
  /^N: Name=/ {
    line=tolower($0)
    matched=(line ~ /(touch|touchscreen|touchpad|tp|fts|goodix|synaptics|himax)/)
  }
  /^H: Handlers=/ && matched {
    for (i=1; i<=NF; i++) {
      handler=$i
      sub(/^Handlers=/, "", handler)
      if (handler ~ /^event[0-9]+$/) {
        print "/dev/input/" handler
      }
    }
  }
' /proc/bus/input/devices 2>/dev/null | sort -u | while read dev; do
  [ -e "$dev" ] || continue
  mode="$(stat -c '%a' "$dev" 2>/dev/null || true)"
  [ -n "$mode" ] && echo "$mode $dev" >> "$state"
  if chmod 000 "$dev" 2>/dev/null; then
    echo "$dev"
  fi
done

for devpath in \
  /sys/devices/platform/11016000.spi6/spi_master/spi6/spi6.0 \
  /sys/devices/platform/11d04000.i2c/i2c-7/7-0060/0018:22D9:3869.0002
do
  [ -e "$devpath/driver" ] || continue
  driver="$(cd "$devpath/driver" 2>/dev/null && pwd -P)"
  dev="${devpath##*/}"
  if [ -n "$driver" ] && [ -w "$driver/unbind" ]; then
    echo "$driver $dev" >> "$driver_state"
    if echo "$dev" > "$driver/unbind" 2>/dev/null; then
      echo "$driver/unbind:$dev"
    fi
  fi
done
"""
        try:
            result = subprocess.run(
                [adb, "shell", "su", "-c", script],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.stdout.strip():
                self._screen_input_frozen = True
                blocked_anything = True
                nodes = ", ".join(result.stdout.strip().splitlines())
                print(f"✓ Touchscreen input frozen while keep-screen-on is active: {nodes}")
            elif blocked_anything:
                print("✓ Screen UI affordances disabled while keep-screen-on is active")
            else:
                print("Warning: screen input freeze was not supported on this device", file=sys.stderr)
        except Exception as exc:
            if blocked_anything:
                print("✓ Screen UI affordances disabled while keep-screen-on is active")
            else:
                print(f"Warning: could not freeze screen input: {exc}", file=sys.stderr)

    def _unfreeze_screen_input(self) -> None:
        """Restore Android UI/touch input after a best-effort freeze."""
        adb = adb_path()
        script = r"""
enabled_state=/data/local/tmp/thermal_monitor_input_enabled_paths.txt
if [ -f "$enabled_state" ]; then
  while read enabled; do
    [ -w "$enabled" ] && echo 1 > "$enabled"
  done < "$enabled_state"
  rm -f "$enabled_state"
fi

driver_state=/data/local/tmp/thermal_monitor_input_driver_unbinds.txt
if [ -f "$driver_state" ]; then
  while read driver dev; do
    [ -w "$driver/bind" ] && echo "$dev" > "$driver/bind" 2>/dev/null
  done < "$driver_state"
  rm -f "$driver_state"
fi

state=/data/local/tmp/thermal_monitor_input_freeze_modes.txt
if [ -f "$state" ]; then
  while read mode dev; do
    [ -e "$dev" ] && chmod "$mode" "$dev" 2>/dev/null
  done < "$state"
  rm -f "$state"
fi
"""
        try:
            subprocess.run(
                [adb, "shell", "su", "-c", script],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except Exception:
            pass

        for cmd in (
            [adb, "shell", "cmd", "statusbar", "disable", "none"],
            [adb, "shell", "settings", "delete", "global", "policy_control"],
        ):
            try:
                subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            except Exception:
                pass
        if self._screen_input_frozen:
            print("✓ Touchscreen input restored")
        self._screen_input_frozen = False

    def _start_screen_guard(self) -> None:
        """Periodically wake the display for devices with face-down/pocket sleep."""
        if self.keep_screen_on_pulse_sec <= 0:
            return
        self._screen_guard_stop.clear()
        self._screen_guard_thread = threading.Thread(
            target=self._screen_guard_loop,
            daemon=True,
        )
        self._screen_guard_thread.start()
        print(f"✓ Screen wake pulse enabled every {self.keep_screen_on_pulse_sec:g}s")

    def _screen_guard_loop(self) -> None:
        adb = adb_path()
        interval_s = max(2.0, float(self.keep_screen_on_pulse_sec))
        while not self._screen_guard_stop.wait(interval_s):
            for cmd in (
                [adb, "shell", "input", "keyevent", "224"],  # KEYCODE_WAKEUP
                [adb, "shell", "wm", "dismiss-keyguard"],
                [adb, "shell", "svc", "power", "stayon", "true"],
            ):
                try:
                    subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                except Exception:
                    pass

    def _release_wake_lock(self) -> None:
        """Release the wake lock and restore normal screen timeout."""
        self._screen_guard_stop.set()
        if self._screen_guard_thread is not None:
            self._screen_guard_thread.join(timeout=2.0)
            self._screen_guard_thread = None
        try:
            adb = adb_path()
            if self.freeze_screen_input:
                self._unfreeze_screen_input()
            
            # Release wake lock
            subprocess.run(
                [adb, "shell", "su", "-c", "sh -c 'echo thermal_monitor > /sys/power/wake_unlock'"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            # Restore default screen timeout (30 seconds)
            subprocess.run(
                [adb, "shell", "settings", "put", "system", "screen_off_timeout", "30000"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            # Disable stay-on
            subprocess.run(
                [adb, "shell", "svc", "power", "stayon", "false"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            print("✓ Screen settings restored")
            
        except Exception:
            # Silently ignore errors on cleanup
            pass

    def _turn_device_screen_off(self) -> None:
        """Turn off the Android device screen without stopping adb collection."""
        try:
            adb = adb_path()
            subprocess.run(
                [adb, "shell", "input", "keyevent", "223"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            print("✓ Device screen-off requested for recording")
        except Exception as exc:
            print(f"Warning: could not turn device screen off: {exc}", file=sys.stderr)

    def _initialize_zones(self) -> bool:
        print("Checking adb connection and reading thermal zones...")
        try:
            if self.unique_only:
                samples, type_names = collect_samples(self.baseline_samples, interval_s=0.15)
                if not samples or not samples[0]:
                    messagebox.showerror("No zones", "No thermal zones found on device.")
                    return False
                self.zones = pick_unique_zones(samples)
                self.type_names = type_names
            else:
                readings = read_thermal_zones()
                if not readings:
                    messagebox.showerror("No zones", "No thermal zones found on device.")
                    return False
                self.type_names = {r.zone: r.type_name for r in readings}
                self.zones = sorted(self.type_names, key=zone_index)

            if self.target_only:
                self.zones = [
                    z for z in self.zones if self.type_names.get(z) in TARGET_TYPES
                ]
                if not self.zones:
                    messagebox.showerror(
                        "No target zones",
                        "No common physical thermistor zones were found. Try without --target-only.",
                    )
                    return False

            samples, _ = collect_samples(self.baseline_samples, interval_s=0.15)
            baseline_for_plot = compute_baseline_c(samples, self.zones)
            self.plot_zone_indices = [
                i
                for i, value in enumerate(baseline_for_plot)
                if np.isfinite(value)
                and PLOT_BASELINE_MIN_C <= value <= PLOT_BASELINE_MAX_C
            ]
            if self.show_delta:
                self.baseline = baseline_for_plot

            print(
                f"Tracking {len(self.zones)} zones; plotting "
                f"{len(self.plot_zone_indices)} with baseline "
                f"{PLOT_BASELINE_MIN_C:.0f}-{PLOT_BASELINE_MAX_C:.0f} C."
            )
            return True
        except SystemExit as exc:
            messagebox.showerror("adb error", str(exc))
            return False
        except Exception as exc:
            messagebox.showerror("Init error", str(exc))
            return False

    def _build_ui(self) -> None:
        bar = tk.Frame(self.root, bg=C["panel"], pady=8)
        bar.pack(fill="x", padx=10, pady=(10, 0))

        mode = "ΔT" if self.show_delta else "°C"
        zone_note = f"{len(self.zones)} zones, plotting {len(self.plot_zone_indices)}"
        if self.unique_only:
            zone_note += " (unique)"
        if self.target_only:
            zone_note += " (target-only)"
        if self.arduino is not None:
            zone_note += f" + Arduino ({', '.join(self.arduino_channels)} GT)"

        tk.Label(
            bar,
            text=(
                f"● adb connected  |  {zone_note}  |  plot baseline "
                f"{PLOT_BASELINE_MIN_C:.0f}–{PLOT_BASELINE_MAX_C:.0f} °C  |  {mode}"
            ),
            bg=C["panel"],
            fg=C["green"],
            font=("Helvetica", 10, "bold"),
        ).pack(side="left", padx=12)

        self._status_lbl = tk.Label(
            bar,
            text="Waiting for data…",
            bg=C["panel"],
            fg=C["subtext"],
            font=("Helvetica", 10),
        )
        self._status_lbl.pack(side="left", padx=8)

        self._arduino_status_lbl = tk.Label(
            bar,
            text="",
            bg=C["panel"],
            fg=C["subtext"],
            font=("Helvetica", 10),
        )
        self._arduino_status_lbl.pack(side="left", padx=8)

        self._rec_badge = tk.Label(
            bar,
            text="",
            bg=C["panel"],
            fg=C["red"],
            font=("Helvetica", 10, "bold"),
        )
        self._rec_badge.pack(side="right", padx=18)

        prompt_host = tk.Frame(self.root, bg=C["bg"])
        prompt_host.pack(fill="x", padx=10, pady=(8, 0))

        self._prompt_lbl = tk.Label(
            prompt_host,
            text="Protocol idle. Press Start Recording.",
            bg=C["card"],
            fg=C["blue"],
            font=("Helvetica", 18, "bold"),
            padx=14,
            pady=10,
            anchor="w",
        )
        self._prompt_lbl.pack(fill="x")

        self._trial_lbl = tk.Label(
            prompt_host,
            text="No active trial.",
            bg=C["bg"],
            fg=C["subtext"],
            font=("Helvetica", 10),
            anchor="w",
        )
        self._trial_lbl.pack(fill="x", pady=(3, 0))

        chart_host = tk.Frame(self.root, bg=C["bg"])
        chart_host.pack(fill="both", expand=True, padx=10, pady=8)
        self._build_chart(chart_host)

        lp = tk.Frame(self.root, bg=C["bg"])
        lp.pack(fill="x", padx=10, pady=(0, 4))

        tk.Label(
            lp,
            text="Extra label:",
            bg=C["bg"],
            fg=C["subtext"],
            font=("Helvetica", 9),
        ).pack(side="left", padx=(4, 6))

        self._label_entry = tk.Entry(
            lp,
            font=("Helvetica", 10),
            width=36,
            bg=C["panel"],
            fg=C["text"],
            insertbackground=C["text"],
            relief="flat",
            bd=1,
            highlightthickness=1,
            highlightcolor=C["blue"],
            highlightbackground=C["accent"],
        )
        self._label_entry.pack(side="left", ipady=3, padx=(0, 6))
        self._label_entry.bind("<Return>", lambda _e: self._add_label_from_entry())

        tk.Button(
            lp,
            text="Add Label",
            command=self._add_label_from_entry,
            bg=C["blue"],
            fg="black",
            relief="flat",
            font=("Helvetica", 9, "bold"),
            padx=10,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=(0, 12))

        self._recent_lbl = tk.Label(
            lp,
            text="—",
            bg=C["bg"],
            fg=C["subtext"],
            font=("Helvetica", 9),
            anchor="w",
        )
        self._recent_lbl.pack(side="left", fill="x", expand=True)

        ctrl = tk.Frame(self.root, bg=C["panel"])
        ctrl.pack(fill="x", padx=10, pady=(0, 12))

        mf = self._card(ctrl, "Protocol Recording")
        mf.pack(side="left", padx=10, pady=8, fill="y")
        self._rec_btn = tk.Button(
            mf,
            text="▶  Start Recording   [R]",
            command=self._toggle_record,
            bg=C["green"],
            fg=C["text"],
            font=("Helvetica", 10, "bold"),
            relief="flat",
            padx=12,
            pady=6,
            width=24,
        )
        self._rec_btn.pack(pady=4)
        self._clear_btn = tk.Button(
            mf,
            text="Clear View",
            command=self._clear_view,
            bg=C["accent"],
            fg=C["text"],
            font=("Helvetica", 10),
            relief="flat",
            padx=12,
            pady=6,
            width=24,
        )
        self._clear_btn.pack(pady=(0, 4))
        self._median_btn = tk.Button(
            mf,
            text="Median Zonal Temp",
            command=self._show_median_zonal_temp,
            bg=C["blue"],
            fg="black",
            font=("Helvetica", 10, "bold"),
            relief="flat",
            padx=12,
            pady=6,
            width=24,
        )
        self._median_btn.pack(pady=(0, 4))

        pf = self._card(ctrl, "Protocol Timing")
        pf.pack(side="left", padx=10, pady=8, fill="y")
        timing = (
            f"Baseline: {self.baseline_sec:.0f}s\n"
            f"Heat: {self.heat_sec:.0f}s\n"
            f"Cooldown: {self.cooldown_sec:.0f}s\n"
            f"Total: {self.baseline_sec + self.heat_sec + self.cooldown_sec:.0f}s"
        )
        tk.Label(
            pf,
            text=timing,
            bg=C["card"],
            fg=C["subtext"],
            font=("Helvetica", 10),
            justify="left",
        ).pack(anchor="w")

        rf = self._card(ctrl, "Last Recording")
        rf.pack(side="left", padx=10, pady=8, fill="both", expand=True)
        self._result_lbl = tk.Label(
            rf,
            text="No recording yet.",
            bg=C["card"],
            fg=C["subtext"],
            font=("Helvetica", 10),
            justify="left",
            anchor="nw",
        )
        self._result_lbl.pack(fill="both", expand=True)

    def _card(self, parent: tk.Misc, title: str) -> tk.LabelFrame:
        return tk.LabelFrame(
            parent,
            text=f"  {title}  ",
            bg=C["card"],
            fg=C["subtext"],
            font=("Helvetica", 9),
            padx=10,
            pady=6,
            relief="flat",
            bd=1,
            highlightbackground=C["accent"],
        )

    def _build_chart(self, host: tk.Frame) -> None:
        self._fig = plt.Figure(figsize=(9, 5), facecolor=C["bg"])
        self._ax = self._fig.add_subplot(111)
        ax = self._ax
        ax.set_facecolor(C["plot_bg"])
        for spine in ax.spines.values():
            spine.set_color("#aaaaaa")
        ax.tick_params(colors=C["text"], labelsize=8)
        ylabel = "ΔT (°C)" if self.show_delta else "Temperature (°C)"
        ax.set_ylabel(ylabel, color=C["subtext"], fontsize=9)
        ax.set_xlabel("elapsed (s)", color=C["subtext"], fontsize=9)
        ax.grid(True, color="#e8e8e8", linewidth=0.6, linestyle="--")

        cmap = plt.get_cmap("tab20")
        arduino_gt_styles = {
            "A0": {"color": "#000000", "label": "ground truth A0"},
            "A1": {"color": C["red"], "label": "ground truth A1"},
            "A2": {"color": C["blue"], "label": "ground truth A2"},
        }
        self._lines = []
        for i, zone_index_for_plot in enumerate(self.plot_zone_indices):
            zone = self.zones[zone_index_for_plot]
            channel = zone.rsplit("_", 1)[-1] if zone.startswith("arduino_thermistor_") else ""
            if channel in arduino_gt_styles:
                style = arduino_gt_styles[channel]
                color = style["color"]
                linewidth = 2.4
                alpha = 0.95
                zorder = 5
                label = style["label"]
            else:
                color = cmap(i % 20)
                linewidth = 1.0
                alpha = 0.7
                zorder = 2
                label = zone
            line, = ax.plot(
                [],
                [],
                color=color,
                linewidth=linewidth,
                alpha=alpha,
                antialiased=True,
                zorder=zorder,
            )
            line.set_label(label)
            self._lines.append(line)

        if self.show_delta:
            ax.set_ylim(-5, 5)
        else:
            ax.set_ylim(PLOT_BASELINE_MIN_C, PLOT_BASELINE_MAX_C)

        canvas = FigureCanvasTkAgg(self._fig, master=host)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._canvas = canvas

    def _setup_shortcuts(self) -> None:
        def _guard(fn):
            def _inner(_e):
                if isinstance(self.root.focus_get(), tk.Entry):
                    return
                fn()
            return _inner

        for key in ("<r>", "<R>"):
            self.root.bind(key, _guard(self._toggle_record))
        for key in ("<q>", "<Q>"):
            self.root.bind(key, _guard(self._on_close))

    def _read_loop(self) -> None:
        last_read = time.time()
        while self.running:
            try:
                readings = read_thermal_zones()
                if not readings:
                    time.sleep(0.5)
                    continue

                snapshot = {r.zone: r.temp_mc for r in readings if r.zone in self.zones}
                if self.arduino is not None:
                    for channel, arduino_zone in zip(self.arduino_channels, self.arduino_zones):
                        arduino_sample = self.arduino.latest(channel)
                        if arduino_sample is None:
                            continue
                        snapshot[arduino_zone] = int(round(arduino_sample.temp_c * 1000.0))
                        arduino_index = self.zones.index(arduino_zone)
                        if (
                            self.baseline is not None
                            and arduino_index < len(self.baseline)
                            and not np.isfinite(self.baseline[arduino_index])
                        ):
                            self.baseline[arduino_index] = arduino_sample.temp_c
                for zone in self.zones:
                    snapshot.setdefault(zone, None)

                now = time.time()
                elapsed = now - self._start_t
                vector = snapshot_to_vector(snapshot, self.zones, self.baseline)
                hz = 1.0 / (now - last_read) if now > last_read else 0.0
                last_read = now

                with self._lock:
                    self._t_buf.append(elapsed)
                    self._history.append(vector)
                    self._frame_count += 1
                    self._last_hz = hz

                    if self.recording:
                        ts_ms = int(now * 1000)
                        ts_readable = datetime.datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S")
                        rec_elapsed = now - self._rec_start
                        for zone, temp_mc in snapshot.items():
                            channel = (
                                zone.rsplit("_", 1)[-1]
                                if zone.startswith("arduino_thermistor_")
                                else ""
                            )
                            arduino_sample = (
                                self.arduino.latest(channel)
                                if self.arduino is not None and channel in self.arduino_channels
                                else None
                            )
                            self._rec_rows.append(
                                {
                                    "timestamp_ms": ts_ms,
                                    "timestamp_readable": ts_readable,
                                    "elapsed_s": elapsed,
                                    "recording_elapsed_s": rec_elapsed,
                                    "frame": self._frame_count,
                                    "trial_number": self._trial_number,
                                    "recording_name": self._recording_name,
                                    "protocol_stage": self._protocol_stage,
                                    "zone": zone,
                                    "type": self.type_names[zone],
                                    "temp_mC": "" if temp_mc is None else temp_mc,
                                    "temp_C": "" if temp_mc is None else temp_mc / 1000.0,
                                    "arduino_raw_adc": (
                                        arduino_sample.raw_adc
                                        if arduino_sample is not None
                                        else ""
                                    ),
                                    "arduino_elapsed_s": (
                                        arduino_sample.arduino_elapsed_s
                                        if arduino_sample is not None
                                        else ""
                                    ),
                                }
                            )
            except Exception as exc:
                print(f"Read error: {exc}", file=sys.stderr)
                time.sleep(1.0)

    def _animate(self, _frame: int) -> tuple:
        with self._lock:
            xs = list(self._t_buf)
            history = list(self._history)
            frame_count = self._frame_count
            hz = self._last_hz
            is_rec = self.recording
            rec_el = (time.time() - self._rec_start) if is_rec else 0.0
            stage = self._protocol_stage

        if not xs or not history:
            return tuple(self._lines)
        if not self.plot_zone_indices:
            self._status_lbl.config(
                text=(
                    f"Frame {frame_count}  |  {hz:.2f} Hz  |  "
                    f"no plotted zones in {PLOT_BASELINE_MIN_C:.0f}–"
                    f"{PLOT_BASELINE_MAX_C:.0f} °C baseline range"
                )
            )
            return tuple(self._lines)

        data_array = np.array(history)
        plot_data = data_array[:, self.plot_zone_indices]
        for i, line in enumerate(self._lines):
            if i < plot_data.shape[1]:
                line.set_data(xs, plot_data[:, i])

        self._ax.set_xlim(xs[0], max(xs[-1], xs[0] + 5))

        if self.show_delta:
            valid = plot_data[~np.isnan(plot_data)]
            if len(valid) > 0:
                vmin, vmax = np.min(valid), np.max(valid)
                pad = max(0.1, 0.05 * (vmax - vmin))
                self._ax.set_ylim(vmin - pad, vmax + pad)
        else:
            valid = plot_data[~np.isnan(plot_data)]
            if len(valid) > 0:
                vmin, vmax = np.min(valid), np.max(valid)
                pad = max(1.0, 0.08 * (vmax - vmin))
                self._ax.set_ylim(vmin - pad, vmax + pad)

        valid = plot_data[~np.isnan(plot_data)]
        if len(valid) > 0:
            self._status_lbl.config(
                text=f"Frame {frame_count}  |  {hz:.2f} Hz  |  {np.nanmin(valid):.1f}–{np.nanmax(valid):.1f} °C"
            )

        if is_rec:
            self._rec_badge.config(text=f"● REC  {rec_el:.1f}s  |  {stage}")
            self._update_prompt_countdown(rec_el)
        else:
            self._rec_badge.config(text="")

        self._update_arduino_status()

        if self._live_labels:
            self._draw_label_markers()

        return tuple(self._lines)

    def _update_arduino_status(self) -> None:
        if self.arduino is None:
            self._arduino_status_lbl.config(text="Arduino disabled", fg=C["subtext"])
            return
        parts: list[str] = []
        for channel in self.arduino_channels:
            sample = self.arduino.latest(channel, max_age_s=10.0)
            if sample is not None:
                age = time.time() - sample.host_time_s
                parts.append(f"{channel} {sample.temp_c:.2f} °C (age {age:.1f}s)")
        if parts:
            self._arduino_status_lbl.config(
                text=f"Arduino {' | '.join(parts)}  |  {self.arduino.samples} samples",
                fg=C["green"],
            )
            return
        if self.arduino.error:
            self._arduino_status_lbl.config(
                text=f"Arduino error: {self.arduino.error}",
                fg=C["red"],
            )
        else:
            self._arduino_status_lbl.config(
                text=f"Arduino waiting... {self.arduino.samples} samples",
                fg=C["yellow"],
            )

    def _update_prompt_countdown(self, rec_elapsed: float) -> None:
        if self._protocol_stage == "baseline":
            remaining = max(0.0, self.baseline_sec - rec_elapsed)
            if self.contact_calibration:
                text = f"BASELINE — no contact source yet. Apply contact in {remaining:.0f}s"
            else:
                text = f"BASELINE — do not heat yet. Apply heat in {remaining:.0f}s"
            self._prompt_lbl.config(text=text, fg=C["blue"])
        elif self._protocol_stage == "heating":
            remaining = max(0.0, self.baseline_sec + self.heat_sec - rec_elapsed)
            if self.contact_calibration:
                text = f"CONTACT SOURCE APPLIED — hold steady. Remove in {remaining:.0f}s"
            else:
                text = f"APPLY HEAT NOW — keep heating. Remove in {remaining:.0f}s"
            self._prompt_lbl.config(text=text, fg=C["red"])
        elif self._protocol_stage == "cooldown":
            total_heat_end = self.baseline_sec + self.heat_sec
            remaining = max(0.0, total_heat_end + self.cooldown_sec - rec_elapsed)
            if self.contact_calibration:
                text = f"REMOVE CONTACT SOURCE NOW — cooldown. Auto-stop in {remaining:.0f}s"
            else:
                text = f"REMOVE HEAT NOW — cooldown. Auto-stop in {remaining:.0f}s"
            self._prompt_lbl.config(text=text, fg=C["yellow"])
        elif self._protocol_stage == "done":
            self._prompt_lbl.config(text="DONE — saving recording…", fg=C["green"])

    def _draw_label_markers(self) -> None:
        for artist in self._label_artists:
            try:
                artist.remove()
            except ValueError:
                pass
        self._label_artists = []

        for t, text in self._live_labels:
            ymax = self._ax.get_ylim()[1]
            vl = self._ax.axvline(
                x=t,
                color="#999999",
                linewidth=1.0,
                linestyle=":",
                alpha=0.85,
                zorder=3,
            )
            txt = self._ax.text(
                t,
                ymax,
                f" {text}",
                rotation=90,
                fontsize=7,
                color="#555555",
                va="top",
                ha="right",
                zorder=4,
                clip_on=True,
            )
            self._label_artists.extend([vl, txt])

    def _add_label_from_entry(self) -> None:
        text = self._label_entry.get().strip()
        if text:
            self._add_label(text)
            self._label_entry.delete(0, "end")

    def _add_label(self, text: str) -> None:
        if not self.recording:
            self._recent_lbl.config(text="⚠ Start recording first", fg=C["red"])
            self.root.after(2000, lambda: self._recent_lbl.config(text="—", fg=C["subtext"]))
            return

        t_session = time.time() - self._start_t
        t_rec = time.time() - self._rec_start
        self._live_labels.append((t_session, text))
        self._recent_lbl.config(text=f"+{t_rec:.1f}s  “{text}”", fg=C["subtext"])

    def _toggle_record(self) -> None:
        if self.recording:
            self._stop_record(manual=True)
        else:
            self._start_record()

    def _ask_trial(self) -> bool:
        trial = simpledialog.askstring("Trial number", "Enter trial number:", parent=self.root)
        if trial is None:
            return False

        trial = safe_name(trial)
        self._trial_number = trial
        self._recording_name = f"trial{trial}"

        if self.contact_calibration:
            if not self.contact_regions:
                regions_text = simpledialog.askstring(
                    "Contact regions",
                    "Touched region(s), comma-separated (example: 16,18):",
                    parent=self.root,
                )
                if regions_text is None:
                    return False
                self.contact_regions = parse_int_list(regions_text)
            if self.contact_temp_source == "manual" and not self.contact_temps_c:
                temps_text = simpledialog.askstring(
                    "Contact temperatures",
                    "Contact temp(s) in C, matching regions (example: 26.4,26.6):",
                    parent=self.root,
                )
                if temps_text is None:
                    return False
                self.contact_temps_c = parse_float_list(temps_text)
            if self.contact_temp_source == "manual" and len(self.contact_regions) != len(self.contact_temps_c):
                messagebox.showerror(
                    "Contact labels mismatch",
                    "Contact regions and temperatures must have the same count.",
                )
                return False
            regions = "_".join(str(region) for region in self.contact_regions)
            if self.contact_temp_source == "manual":
                temps = "_".join(f"{temp:g}C".replace(".", "p") for temp in self.contact_temps_c)
            else:
                temps = "arduino_cooldown_plateau"
            self._recording_name = f"contact_trial{trial}_regions_{regions}_{temps}"
        return True

    def _start_record(self) -> None:
        if self.recording:
            return
        if not self._ask_trial():
            return

        self.recording = True
        self._protocol_stage = "baseline"
        self._rec_rows = []
        self._rec_start = time.time()
        self._last_capacitance_metadata = None
        if self.capacitance_map_enabled:
            if self.resolved_capacitance_source is None:
                self.resolved_capacitance_source = resolve_capacitance_source(
                    self.capacitance_source,
                    self.capacitance_path,
                )
            cap_ts = datetime.datetime.fromtimestamp(self._rec_start).strftime("%Y%m%d_%H%M%S")
            cap_dir = os.path.join(
                self.data_dir,
                f"{safe_name(self._recording_name)}_{cap_ts}_capacitance",
            )
            self._capacitance_recorder = CapacitanceMapRecorder(
                output_dir=cap_dir,
                source=self.resolved_capacitance_source,
                rate_hz=self.capacitance_rate_hz,
                baseline_samples=self.capacitance_baseline_samples,
                active_threshold=self.capacitance_active_threshold,
                save_matrices=self.capacitance_save_matrices,
                recording_start_time=self._rec_start,
                protocol_stage_fn=lambda: self._protocol_stage,
            )
            self._capacitance_recorder.start()
            print(f"✓ Capacitance map recording started: {cap_dir}")
        self._rec_btn.config(text="■  Stop Recording   [R]", bg=C["red"])
        self._clear_btn.config(state="disabled")
        self._trial_lbl.config(
            text=f"Active: trial {self._trial_number}  |  file prefix: {self._recording_name}"
        )
        if self.contact_calibration:
            self._prompt_lbl.config(text="BASELINE — no contact source yet.", fg=C["blue"])
        else:
            self._prompt_lbl.config(text="BASELINE — do not heat yet.", fg=C["blue"])

        self._live_labels = []
        for artist in self._label_artists:
            try:
                artist.remove()
            except ValueError:
                pass
        self._label_artists = []
        self._recent_lbl.config(text="—", fg=C["subtext"])

        self._cancel_protocol_timers()
        self._add_label("baseline_start")
        if self.screen_off_during_recording:
            self._turn_device_screen_off()
        self._schedule_protocol()

    def _schedule_protocol(self) -> None:
        self._protocol_after_ids.append(
            self.root.after(int(self.baseline_sec * 1000), self._prompt_apply_heat)
        )
        self._protocol_after_ids.append(
            self.root.after(int((self.baseline_sec + self.heat_sec) * 1000), self._prompt_remove_heat)
        )
        total_ms = int((self.baseline_sec + self.heat_sec + self.cooldown_sec) * 1000)
        self._protocol_after_ids.append(self.root.after(total_ms, self._finish_protocol))

    def _prompt_apply_heat(self) -> None:
        if not self.recording:
            return
        self._protocol_stage = "heating"
        self.root.bell()
        label = "contact_start" if self.contact_calibration else "heat_start"
        self._add_label(label)
        if self.contact_calibration:
            text = "APPLY CONTACT SOURCE NOW"
            if self.contact_temp_source == "manual":
                temp_text = f"Temps: {', '.join(f'{t:.2f}C' for t in self.contact_temps_c)}"
            else:
                temp_text = "Temp label: Arduino thermistor cooldown plateau"
            detail = (
                "Apply the heatpad/contact source to the labeled region(s) now.\n\n"
                f"Regions: {', '.join(str(r) for r in self.contact_regions)}\n"
                f"{temp_text}"
            )
        else:
            text = "APPLY HEAT NOW"
            detail = "Apply heat now."
        self._prompt_lbl.config(text=text, fg=C["red"])
        messagebox.showinfo(text.title(), detail)

    def _prompt_remove_heat(self) -> None:
        if not self.recording:
            return
        self._protocol_stage = "cooldown"
        self.root.bell()
        label = "contact_stop_remove_source" if self.contact_calibration else "heat_stop_remove_heat"
        self._add_label(label)
        if self.contact_calibration:
            text = "REMOVE CONTACT SOURCE NOW — cooldown started"
            detail = "Remove the heatpad/contact source now. Cooldown recording continues."
        else:
            text = "REMOVE HEAT NOW — cooldown started"
            detail = "Remove the heat source now. Cooldown recording continues."
        self._prompt_lbl.config(text=text, fg=C["yellow"])
        messagebox.showinfo("Remove source", detail)

    def _finish_protocol(self) -> None:
        if not self.recording:
            return
        self._protocol_stage = "done"
        self.root.bell()
        self._add_label("cooldown_end_auto_stop")
        self._stop_record(manual=False)

    def _cancel_protocol_timers(self) -> None:
        for after_id in self._protocol_after_ids:
            try:
                self.root.after_cancel(after_id)
            except Exception:
                pass
        self._protocol_after_ids = []

    def _stop_record(self, manual: bool = False) -> None:
        if not self.recording:
            return
        self.recording = False
        rows = list(self._rec_rows)
        labels = list(self._live_labels)
        duration = time.time() - self._rec_start
        final_stage = self._protocol_stage
        rec_start_offset = self._rec_start - self._start_t
        if self._capacitance_recorder is not None:
            self._last_capacitance_metadata = self._capacitance_recorder.stop()
            self._capacitance_recorder = None

        self._cancel_protocol_timers()
        self._rec_btn.config(text="▶  Start Recording   [R]", bg=C["green"])
        self._clear_btn.config(state="normal")
        self._rec_badge.config(text="")
        self._protocol_stage = "idle"
        if manual:
            self._prompt_lbl.config(text="Recording stopped manually.", fg=C["red"])
        else:
            self._prompt_lbl.config(text="Protocol complete. Recording saved.", fg=C["green"])

        self.root.after(
            0,
            self._save_and_show,
            rows,
            duration,
            labels,
            final_stage,
            manual,
            rec_start_offset,
        )

    def _show_median_zonal_temp(self) -> None:
        """Popup median of the latest device thermal-zone temperatures."""
        with self._lock:
            if not self._history:
                messagebox.showinfo("Median Zonal Temp", "No thermal zone samples yet.")
                return
            latest = np.asarray(self._history[-1], dtype=float).copy()
            baseline = None if self.baseline is None else np.asarray(self.baseline, dtype=float).copy()
            zones = list(self.zones)
            arduino_zones = set(self.arduino_zones)

        # History stores ΔT when --delta is enabled; restore absolute °C for the median.
        if self.show_delta and baseline is not None and baseline.shape == latest.shape:
            with np.errstate(invalid="ignore"):
                latest = latest + baseline

        values: list[float] = []
        for zone, temp_c in zip(zones, latest):
            if zone in arduino_zones:
                continue
            if is_plausible_temp_c(temp_c):
                values.append(float(temp_c))

        if not values:
            messagebox.showinfo(
                "Median Zonal Temp",
                "No plausible device-zone temperatures in the latest sample.",
            )
            return

        median_c = float(np.median(values))
        messagebox.showinfo(
            "Median Zonal Temp",
            (
                f"Median zonal temperature: {median_c:.2f} °C\n"
                f"Zones used: {len(values)} / {len(zones) - len(arduino_zones)} device zones\n"
                f"(Arduino ground-truth channels excluded)"
            ),
        )

    def _clear_view(self) -> None:
        if self.recording:
            return
        with self._lock:
            self._t_buf.clear()
            self._history.clear()
            self._frame_count = 0
            if self.running:
                self._start_t = time.time()
        self._live_labels = []
        for artist in self._label_artists:
            try:
                artist.remove()
            except ValueError:
                pass
        self._label_artists = []
        for line in self._lines:
            line.set_data([], [])
        self._ax.set_xlim(0, 10)
        self._trial_lbl.config(text="No active trial.")
        try:
            self._canvas.draw_idle()
        except Exception:
            pass

    def _save_and_show(
        self,
        rows: list[dict],
        duration: float,
        labels: list[tuple[float, str]],
        final_stage: str,
        manual_stop: bool,
        rec_start_offset: float,
    ) -> None:
        if not rows:
            self._result_lbl.config(text="Recording produced no data.", fg=C["red"])
            return

        derived_contact_temp_c = None
        contact_temps_for_output = list(self.contact_temps_c)
        contact_label_source = self.contact_label_source
        if (
            self.contact_calibration
            and self.contact_temp_source == "arduino-cooldown-plateau"
            and self.arduino_zone
        ):
            derived_contact_temp_c = arduino_cooldown_plateau_temp(rows, self.arduino_zone)
            if derived_contact_temp_c is not None:
                contact_temps_for_output = [derived_contact_temp_c for _region in self.contact_regions]
                contact_label_source = "arduino_cooldown_plateau"
            else:
                contact_temps_for_output = []
                contact_label_source = "arduino_cooldown_plateau_unavailable"

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = safe_name(self._recording_name)
        filename = os.path.join(self.data_dir, f"{prefix}_{ts}.csv")
        fieldnames = [
            "timestamp_ms",
            "timestamp_readable",
            "elapsed_s",
            "recording_elapsed_s",
            "frame",
            "trial_number",
            "recording_name",
            "protocol_stage",
            "zone",
            "type",
            "temp_mC",
            "temp_C",
            "arduino_raw_adc",
            "arduino_elapsed_s",
        ]
        with open(filename, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        labels_path = filename.replace(".csv", "_labels.csv")
        if labels:
            with open(labels_path, "w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["session_elapsed_s", "recording_elapsed_s", "label"])
                for t_session, lbl in labels:
                    t_rec = t_session - rec_start_offset
                    writer.writerow([f"{t_session:.4f}", f"{t_rec:.4f}", lbl])

        contact_labels_path = filename.replace(".csv", "_contact_temperature_labels.csv")
        if self.contact_calibration:
            with open(contact_labels_path, "w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["region", "contact_temp_C", "label_source"])
                for region, temp_c in zip(self.contact_regions, contact_temps_for_output):
                    writer.writerow([region, f"{temp_c:.6f}", contact_label_source])

        frames = sorted({row["frame"] for row in rows})
        plausible = [row["temp_C"] for row in rows if is_plausible_temp_c(row["temp_C"])]

        metadata = {
            "recording_name": self._recording_name,
            "trial_number": self._trial_number,
            "start_time": rows[0]["timestamp_readable"],
            "end_time": rows[-1]["timestamp_readable"],
            "duration_seconds": duration,
            "baseline_sec": self.baseline_sec,
            "heat_sec": self.heat_sec,
            "cooldown_sec": self.cooldown_sec,
            "manual_stop": manual_stop,
            "final_stage": final_stage,
            "num_frames": len(frames),
            "num_zones": len(self.zones),
            "zones": self.zones,
            "type_names": self.type_names,
            "unique_only": self.unique_only,
            "target_only": self.target_only,
            "show_delta": self.show_delta,
            "arduino": {
                "enabled": self.arduino is not None,
                "num_thermistors": self.num_thermistors,
                "channels": list(self.arduino_channels),
                "zones": list(self.arduino_zones),
                "primary_channel": self.arduino_channel,
                "primary_zone": self.arduino_zone,
                "type": ARDUINO_TYPE,
                "port": self.arduino.port if self.arduino is not None else "",
                "requested_port": self.arduino.requested_port if self.arduino is not None else "",
                "baud": self.arduino.baud if self.arduino is not None else None,
                "auto_kill_port_owner": (
                    self.arduino.auto_kill_port_owner if self.arduino is not None else False
                ),
                "samples": self.arduino.samples if self.arduino is not None else 0,
                "error": self.arduino.error if self.arduino is not None else "",
            },
            "contact_calibration": {
                "enabled": self.contact_calibration,
                "regions": self.contact_regions,
                "contact_temp_source": self.contact_temp_source,
                "contact_temps_C": contact_temps_for_output,
                "derived_arduino_cooldown_plateau_C": derived_contact_temp_c,
                "label_source": contact_label_source,
                "notes": self.contact_notes,
                "labels_csv": contact_labels_path if self.contact_calibration else "",
            },
            "capacitance_map": (
                self._last_capacitance_metadata
                if self._last_capacitance_metadata is not None
                else {
                    "enabled": self.capacitance_map_enabled,
                    "frames": 0,
                    "output_dir": "",
                }
            ),
            "activity_labels": [
                {
                    "session_elapsed_s": t,
                    "recording_elapsed_s": t - rec_start_offset,
                    "label": lbl,
                }
                for t, lbl in labels
            ],
        }
        meta_path = filename.replace(".csv", "_metadata.json")
        with open(meta_path, "w") as fh:
            json.dump(metadata, fh, indent=2)

        lines = [
            f"Saved: {os.path.basename(filename)}",
            f"Trial {self._trial_number}",
            f"Duration: {duration:.1f}s     Frames: {len(frames)}",
            f"Rows: {len(rows)}  ({len(self.zones)} zones × frames)",
        ]
        if plausible:
            lines.append(
                f"Temp range: {min(plausible):.2f}–{max(plausible):.2f} °C "
                f"(plausible {TEMP_MIN_C:.0f}–{TEMP_MAX_C:.0f} °C only)"
            )
        if labels:
            lines.append(f"Labels saved: {len(labels)}")
        if self.contact_calibration:
            if contact_temps_for_output:
                lines.append(
                    "Contact labels: "
                    + ", ".join(
                        f"region {region}={temp_c:.2f}C"
                        for region, temp_c in zip(self.contact_regions, contact_temps_for_output)
                    )
                )
            else:
                lines.append("Contact labels: Arduino cooldown plateau unavailable")
        if self._last_capacitance_metadata is not None:
            lines.append(
                "Capacitance frames: "
                f"{self._last_capacitance_metadata.get('frames', 0)}  "
                f"active-pixel rows: {self._last_capacitance_metadata.get('active_pixel_rows', 0)}"
            )
        if manual_stop:
            lines.append("Note: stopped manually before protocol completed.")

        self._result_lbl.config(text="\n".join(lines), fg=C["green"])

    def _on_close(self) -> None:
        if self.recording:
            self._stop_record(manual=True)
        self.running = False
        self._cancel_protocol_timers()
        try:
            self._anim.event_source.stop()
        except Exception:
            pass
        if self.keep_screen_on:
            self._release_wake_lock()
        _THERMAL_SHELL.close()
        if self.arduino is not None:
            self.arduino.stop()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live thermal zone monitor with guided heating protocol."
    )
    parser.add_argument("--interval", type=int, default=DEFAULT_UPDATE_INTERVAL_MS, help=argparse.SUPPRESS)
    parser.add_argument("--history", type=int, default=DEFAULT_HISTORY_LENGTH, help=f"rolling plot window in frames (default: {DEFAULT_HISTORY_LENGTH})")
    parser.add_argument("--unique-only", action="store_true", help="track only one zone per exact-duplicate group")
    parser.add_argument("--target-only", action="store_true", help="track only common physical thermistor zones (battery, CPU, GPU, display, etc.)")
    parser.add_argument("--delta", action="store_true", help="plot temperature change relative to averaged baseline")
    parser.add_argument("--baseline-samples", type=int, default=DEFAULT_BASELINE_SAMPLES, help=f"baseline / unique-detection samples (default: {DEFAULT_BASELINE_SAMPLES})")
    parser.add_argument("--baseline-sec", type=float, default=DEFAULT_BASELINE_SEC, help="baseline duration before heat prompt")
    parser.add_argument("--heat-sec", type=float, default=DEFAULT_HEAT_SEC, help="duration to keep heat applied")
    parser.add_argument("--cooldown-sec", type=float, default=DEFAULT_COOLDOWN_SEC, help="cooldown duration after remove-heat prompt")
    parser.add_argument("--no-arduino", action="store_true", help="disable Arduino thermistor ground-truth logging")
    parser.add_argument(
        "--num-thermistors",
        type=int,
        choices=[0, 1, 2, 3],
        default=NUM_THERMISTORS,
        help=(
            "number of Arduino thermistors to log and plot "
            f"(0=disabled, 1=A0, 2=A0+A1, 3=A0+A1+A2; default: {NUM_THERMISTORS}; "
            "ignored when --arduino-channels is set)"
        ),
    )
    parser.add_argument(
        "--arduino-channels",
        type=str,
        default="",
        help=(
            "comma-separated Arduino thermistor channels to log/plot "
            "(e.g. A1,A2); overrides --num-thermistors"
        ),
    )
    parser.add_argument("--arduino-port", type=str, default="", help="Arduino serial port; empty auto-detects /dev/cu.usbmodem* and similar")
    parser.add_argument("--arduino-baud", type=int, default=ARDUINO_BAUD, help=f"Arduino serial baud rate (default: {ARDUINO_BAUD})")
    parser.add_argument(
        "--no-arduino-auto-kill",
        action="store_true",
        help="do not auto-kill processes holding the Arduino serial port",
    )
    parser.add_argument("--data-dir", type=str, default=LOG_DIR, help=f"directory for saved recordings (default: {LOG_DIR})")
    parser.add_argument("--keep-screen-on", action="store_true", help="prevent device screen from turning off during monitoring")
    parser.add_argument(
        "--keep-screen-on-pulse-sec",
        type=float,
        default=10.0,
        help="when --keep-screen-on is set, periodically wake/dismiss keyguard every N seconds; use 0 to disable pulse (default: 10)",
    )
    parser.add_argument(
        "--no-freeze-screen-input",
        action="store_false",
        dest="freeze_screen_input",
        default=True,
        help="with --keep-screen-on, do not attempt to freeze touch/UI input",
    )
    parser.add_argument(
        "--contact-calibration",
        action="store_true",
        help="use prompts and metadata for known-region contact-temperature calibration",
    )
    parser.add_argument(
        "--contact-regions",
        type=str,
        default="",
        help="comma-separated contacted regions for --contact-calibration, e.g. 16,18",
    )
    parser.add_argument(
        "--contact-temps",
        type=str,
        default="",
        help="manual comma-separated contact temperatures in C matching --contact-regions",
    )
    parser.add_argument(
        "--contact-temp-source",
        choices=["arduino-cooldown-plateau", "manual"],
        default="arduino-cooldown-plateau",
        help="contact temperature label source for --contact-calibration (default: Arduino cooldown plateau)",
    )
    parser.add_argument(
        "--contact-label-source",
        type=str,
        default="manual",
        help="source of contact temperature labels (default: manual)",
    )
    parser.add_argument(
        "--contact-notes",
        type=str,
        default="",
        help="free-form notes saved in contact calibration metadata",
    )
    parser.add_argument(
        "--screen-off-during-recording",
        action="store_true",
        help="turn the Android device screen off when recording starts",
    )
    parser.add_argument(
        "--capacitance-map",
        dest="capacitance_map",
        action="store_true",
        default=True,
        help="record touch-controller capacitance maps during protocol recording (default: enabled)",
    )
    parser.add_argument(
        "--no-capacitance-map",
        dest="capacitance_map",
        action="store_false",
        help="do not record touch-controller capacitance maps during protocol recording",
    )
    parser.add_argument(
        "--capacitance-source",
        choices=sorted(CAPACITANCE_SOURCES),
        default=DEFAULT_CAPACITANCE_SOURCE,
        help=f"capacitance matrix source to stream (default: {DEFAULT_CAPACITANCE_SOURCE})",
    )
    parser.add_argument(
        "--capacitance-path",
        default="",
        help="custom readable device path for a capacitance matrix source; overrides --capacitance-source",
    )
    parser.add_argument(
        "--capacitance-rate",
        type=float,
        default=DEFAULT_CAPACITANCE_RATE_HZ,
        help=f"capacitance stream target rate in Hz; 0 means uncapped (default: {DEFAULT_CAPACITANCE_RATE_HZ:g})",
    )
    parser.add_argument(
        "--capacitance-baseline-samples",
        type=int,
        default=DEFAULT_CAPACITANCE_BASELINE_SAMPLES,
        help=f"startup capacitance frames used for median baseline (default: {DEFAULT_CAPACITANCE_BASELINE_SAMPLES})",
    )
    parser.add_argument(
        "--capacitance-active-threshold",
        type=float,
        default=DEFAULT_CAPACITANCE_ACTIVE_THRESHOLD,
        help=f"active pixel threshold on abs(matrix-baseline) (default: {DEFAULT_CAPACITANCE_ACTIVE_THRESHOLD:g})",
    )
    parser.add_argument(
        "--capacitance-save-matrices",
        action="store_true",
        help="save every raw and signed-delta capacitance matrix CSV, not just summaries/active pixels",
    )
    args = parser.parse_args()

    if args.history < 2:
        raise SystemExit("--history must be >= 2")
    if args.baseline_samples < 1:
        raise SystemExit("--baseline-samples must be >= 1")
    if args.baseline_sec <= 0 or args.heat_sec <= 0 or args.cooldown_sec <= 0:
        raise SystemExit("--baseline-sec, --heat-sec, and --cooldown-sec must all be positive")
    if args.capacitance_rate < 0:
        raise SystemExit("--capacitance-rate must be >= 0")
    if args.capacitance_baseline_samples < 1:
        raise SystemExit("--capacitance-baseline-samples must be >= 1")
    if args.capacitance_active_threshold < 0:
        raise SystemExit("--capacitance-active-threshold must be >= 0")
    contact_regions = parse_int_list(args.contact_regions) if args.contact_regions else []
    contact_temps_c = parse_float_list(args.contact_temps) if args.contact_temps else []
    if args.contact_calibration and args.contact_temp_source == "manual":
        if contact_regions and contact_temps_c and len(contact_regions) != len(contact_temps_c):
            raise SystemExit("--contact-regions and --contact-temps must have the same count")
    arduino_channels: tuple[str, ...] | None = None
    num_thermistors = args.num_thermistors
    if args.arduino_channels.strip():
        try:
            arduino_channels = parse_arduino_channels(args.arduino_channels)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        num_thermistors = len(arduino_channels)
    arduino_enabled = (not args.no_arduino) and num_thermistors > 0
    if (
        args.contact_calibration
        and args.contact_temp_source == "arduino-cooldown-plateau"
        and not arduino_enabled
    ):
        raise SystemExit(
            "--contact-temp-source arduino-cooldown-plateau requires Arduino logging "
            "(use --num-thermistors 1-3 or --arduino-channels, and do not pass --no-arduino)"
        )
    if args.keep_screen_on and args.screen_off_during_recording:
        raise SystemExit("--keep-screen-on conflicts with --screen-off-during-recording")

    root = tk.Tk()
    ThermalZoneMonitor(
        root,
        update_interval_ms=args.interval,
        history_length=args.history,
        unique_only=args.unique_only,
        target_only=args.target_only,
        show_delta=args.delta,
        baseline_samples=args.baseline_samples,
        data_dir=args.data_dir,
        baseline_sec=args.baseline_sec,
        heat_sec=args.heat_sec,
        cooldown_sec=args.cooldown_sec,
        arduino_enabled=arduino_enabled,
        arduino_port=args.arduino_port,
        arduino_baud=args.arduino_baud,
        arduino_auto_kill_port_owner=not args.no_arduino_auto_kill,
        num_thermistors=num_thermistors,
        arduino_channels=arduino_channels,
        keep_screen_on=args.keep_screen_on,
        keep_screen_on_pulse_sec=args.keep_screen_on_pulse_sec,
        freeze_screen_input=args.freeze_screen_input,
        screen_off_during_recording=args.screen_off_during_recording,
        contact_calibration=args.contact_calibration,
        contact_regions=contact_regions,
        contact_temps_c=contact_temps_c,
        contact_temp_source=args.contact_temp_source,
        contact_label_source=args.contact_label_source,
        contact_notes=args.contact_notes,
        capacitance_map_enabled=args.capacitance_map,
        capacitance_source=args.capacitance_source,
        capacitance_path=args.capacitance_path,
        capacitance_rate_hz=args.capacitance_rate,
        capacitance_baseline_samples=args.capacitance_baseline_samples,
        capacitance_active_threshold=args.capacitance_active_threshold,
        capacitance_save_matrices=args.capacitance_save_matrices,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
