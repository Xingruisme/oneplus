#!/usr/bin/env python3
"""OnePlus thermal protocol monitor for Ginger's multi-NTC Arduino firmware.

Same tablet / capacitance / guided protocol as thermalzone_monitor_protocol.py,
but the Arduino ground-truth reader matches thermistor.ino (multi-channel NTC):

  Time(s),NTC1_Temp(C),NTC2_Temp(C),NTC3_Temp(C),NTC4_Temp(C),INA333_dT(C),Comment

Channel mapping (firmware still emits all four; this script only logs NTC4):
  A0 ← NTC1 (upstream, pin A0) — not logged
  A1 ← NTC2 (downstream, pin A1) — not logged
  A2 ← NTC3 (reference, pin A2) — not logged
  A4 ← NTC4 (environmental, pin A4) — logged
  INA333 ← amplified ΔT (°C); off by default (use --ina333 to include)

Protocol (open-ended, manual labels):
  1. Baseline starts automatically (label: baseline_start)
  2. Add pad / stage labels yourself in the label entry (no timed popups)
  3. Press Stop Recording [R] when done

UI option:
  * "Camera PPG stream" checkbox — launches oneplus-cap-monitor CameraPpgService
    (screen-off-capable front-camera PPG) so you can see camera self-heating on
    the thermal traces even with the display off. While a recording is active,
    the host also logs the PPG TCP stream into ``<trial>_camera/``.

Defaults differ from the colleague script:
  --arduino-baud 115200
  --num-thermistors 1  (NTC4 / A4 only)
  manual labels instead of timed heat→cooldown / pad popups

Usage:
    python3 thermalzone_monitor_protocol_ntc.py
    python3 thermalzone_monitor_protocol_ntc.py --pad-sec 60

Keyboard shortcuts:
  R  — start / stop protocol recording
  Q  — quit
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import serial
import serial.tools.list_ports

import thermalzone_monitor_protocol as base

# Camera PPG helpers live in the parent screen-bloodflow repo.
_SCREEN_BLOODFLOW_ROOT = Path(__file__).resolve().parents[5]
if str(_SCREEN_BLOODFLOW_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCREEN_BLOODFLOW_ROOT))

from oneplus_capacitance import Adb, device_epoch_ms, find_adb, resolve_adb_serial  # noqa: E402
import oneplus_camera_ppg_monitor as cam  # noqa: E402

# ══════════════════════════════════════════════════════════════════════════════
# Edit these defaults (CLI flags still override when passed)
# ══════════════════════════════════════════════════════════════════════════════
# Where trial CSVs / metadata / capacitance folders are written.
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "thermal_sq_log",
)
# Serial port for the NTC Arduino. Leave "" to auto-pick the non-SN usbmodem port
# (skips /dev/cu.usbmodemSN* — that interface is not the logger).
ARDUINO_PORT = ""
# Protocol timing: baseline, then each successive pad stage (open-ended).
BASELINE_SEC = 60.0
PAD_SEC = 60.0
# Front-camera PPG (oneplus-cap-monitor CameraPpgService, screen-off) — UI toggle.
CAMERA_PPG_PORT = cam.CAMERA_PORT
CAMERA_PPG_ROI = cam.CAMERA_ROI
CAMERA_PPG_SCREEN_OFF = True
# ══════════════════════════════════════════════════════════════════════════════

# ── Firmware-specific Arduino defaults ────────────────────────────────────────
NTC_BAUD = 115200
# Firmware CSV still has NTC1..NTC4. Standalone protocol defaults to NTC4 (A4);
# callers (e.g. multimodal monitor) may request A0/A1 for NTC1/NTC2 ground truth.
NTC_NUM_THERMISTORS = 1
NTC_CHANNEL_ORDER = ("A4",)
NTC_TEMP_INDICES = {"A0": 1, "A1": 2, "A2": 3, "A4": 4}
NTC_CHANNELS = frozenset(NTC_TEMP_INDICES)
INA333_TEMP_INDEX = 5
INA333_CHANNEL = "INA333"
MIN_NTC_CSV_PARTS = 6  # time + 4 NTC + INA333 (+ optional comment)

# Set by main() before constructing the monitor. Off by default — not recorded.
INCLUDE_INA333 = False

base.ARDUINO_BAUD = NTC_BAUD
base.NUM_THERMISTORS = NTC_NUM_THERMISTORS
base.ARDUINO_CHANNEL_ORDER = NTC_CHANNEL_ORDER
base.ARDUINO_THERMISTOR_CHANNELS = NTC_CHANNELS | {INA333_CHANNEL}
base.DEFAULT_ARDUINO_THERMISTOR = "A4"
base.DEFAULT_BASELINE_SEC = BASELINE_SEC
base.DEFAULT_HEAT_SEC = PAD_SEC  # reused as per-pad stage duration
base.DEFAULT_COOLDOWN_SEC = PAD_SEC  # unused by sequential protocol; keep CLI happy
base.LOG_DIR = DATA_DIR


def ntc_channels_for_count(num_thermistors: int) -> tuple[str, ...]:
    if num_thermistors not in (0, 1):
        raise ValueError(f"NUM_THERMISTORS must be 0 or 1 (NTC4 only), got {num_thermistors}")
    channels = NTC_CHANNEL_ORDER[:num_thermistors]
    if INCLUDE_INA333 and num_thermistors > 0:
        channels = channels + (INA333_CHANNEL,)
    return channels


def ntc_zone_name(channel: str) -> str:
    normalized = str(channel).strip().upper()
    if normalized == INA333_CHANNEL:
        return f"arduino_thermistor_{INA333_CHANNEL}"
    if normalized not in NTC_CHANNELS:
        raise ValueError(
            f"Arduino thermistor channel must be one of {sorted(NTC_CHANNELS)} "
            f"or {INA333_CHANNEL}, got {channel!r}"
        )
    return f"arduino_thermistor_{normalized}"


base.arduino_channels_for_count = ntc_channels_for_count  # type: ignore[assignment]
base.arduino_zone_name = ntc_zone_name  # type: ignore[assignment]
base.ARDUINO_ZONE = ntc_zone_name("A4")


def _is_sn_debug_port(port: str) -> bool:
    """Uno R4 often also exposes /dev/cu.usbmodemSN* — not the NTC logger."""
    name = os.path.basename(port)
    return "usbmodemSN" in name or name.startswith("cu.usbmodemSN") or name.startswith("tty.usbmodemSN")


def _candidate_serial_ports() -> list[str]:
    ports = [p.device for p in serial.tools.list_ports.comports()]
    if not ports:
        for pattern in ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.SLAB_USBtoUART*"):
            ports.extend(sorted(glob.glob(pattern)))
    # Prefer callout devices; drop duplicates while preserving order.
    seen: set[str] = set()
    ordered: list[str] = []
    for port in ports:
        if port in seen:
            continue
        seen.add(port)
        ordered.append(port)
    return ordered


def find_ntc_arduino_port(requested: str) -> str:
    """Auto-pick the Arduino CDC port, skipping usbmodemSN* debug interfaces.

    Returns "" when no suitable port is present so callers can soft-fallback
    to tablet thermal zones only (no error).
    """
    if requested:
        return requested

    candidates = _candidate_serial_ports()
    serial_like = [
        p
        for p in candidates
        if any(k in p for k in ("usbmodem", "usbserial", "ttyUSB", "COM", "SLAB_USBtoUART"))
    ]
    non_sn = [p for p in serial_like if not _is_sn_debug_port(p)]
    if non_sn:
        return non_sn[0]
    if serial_like:
        # Last resort if only the SN port is present.
        return serial_like[0]
    return ""


class NtcArduinoThermistorReader(base.ArduinoThermistorReader):
    """Serial reader for thermistor.ino CSV rows (temps only; no raw ADC).

    Uses pyserial like thermistor_monitor_multi.py, not the colleague termios path.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._ser: serial.Serial | None = None

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def _read_loop(self) -> None:
        try:
            port = find_ntc_arduino_port(self.requested_port)
            if not port:
                # Soft fallback: keep recording tablet thermal zones only.
                return
            if self.auto_kill_port_owner:
                # Best-effort: free the port if Serial Monitor / another logger holds it.
                try:
                    base.kill_port_owners(port)
                except Exception:
                    pass
            self._ser = serial.Serial(port, self.baud, timeout=1)
            self.port = port
            channel_text = ", ".join(self.channels)
            print(
                f"✓ Arduino NTC thermistor(s) {channel_text} connected: "
                f"{self.port} @ {self.baud} baud "
                f"(firmware: Time,NTC1..NTC4,INA333_dT,Comment)"
            )
            while self._running:
                assert self._ser is not None
                raw = self._ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._accept_ntc_line(line)
        except Exception:
            # Soft fallback: do not surface Arduino absence/open failures as errors.
            self.error = ""
            self.port = ""
        finally:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None

    def _accept_ntc_line(self, line: str) -> None:
        lower = line.lower()
        if lower.startswith("time(s)") or lower.startswith("type a comment"):
            return
        if line.startswith("=") or line.startswith("Time:"):
            return

        parts = [part.strip() for part in line.split(",")]
        if len(parts) < MIN_NTC_CSV_PARTS:
            return
        try:
            elapsed_s = float(parts[0])
        except ValueError:
            return

        for channel in self.channels:
            if channel == INA333_CHANNEL:
                if len(parts) <= INA333_TEMP_INDEX:
                    continue
                try:
                    temp_c = float(parts[INA333_TEMP_INDEX])
                except ValueError:
                    continue
                self._store_sample(channel, temp_c, elapsed_s, None)
                continue

            temp_idx = NTC_TEMP_INDICES.get(channel)
            if temp_idx is None or temp_idx >= len(parts):
                continue
            try:
                temp_c = float(parts[temp_idx])
            except ValueError:
                continue
            self._store_sample(channel, temp_c, elapsed_s, None)


base.ArduinoThermistorReader = NtcArduinoThermistorReader  # type: ignore[misc,assignment]


# Display labels / colors match thermistor_monitor_multi.py (NTC4 only logged).
NTC_READOUT_SPEC = (
    ("A4", "NTC4", "#8b44ac"),
)
INA333_COLOR = "#c0392b"


class NtcThermalZoneMonitor(base.ThermalZoneMonitor):
    """Colleague monitor UI + large NTC cards + open-ended manual-label protocol."""

    def _build_ui(self) -> None:
        # heat_sec kept as pad_sec for CLI/metadata compatibility; unused for auto-prompts.
        self.pad_sec = float(self.heat_sec)

        # Camera PPG streaming state (oneplus-cap-monitor CameraPpgActivity).
        self._camera_ppg_var = tk.BooleanVar(master=self.root, value=False)
        self._camera_ppg_active = False
        self._camera_stop: threading.Event | None = None
        self._camera_thread: threading.Thread | None = None
        self._camera_dir = ""
        self._last_camera_metadata: dict | None = None
        self._camera_adb: Adb | None = None

        super()._build_ui()
        self.root.geometry("1280x900")
        self._rewrite_protocol_timing_card()
        self._prompt_lbl.config(
            text="Manual labels: type pad/stage labels below. Stop [R] when done.",
            fg=base.C["blue"],
        )

        self._ntc_temp_lbls: dict[str, tk.Label] = {}
        self._ntc_stats_lbls: dict[str, tuple[tk.Label, tk.Label, tk.Label]] = {}
        self._ntc_sess_temps: dict[str, list[float]] = {}
        self._dt_temp_lbl: tk.Label | None = None
        self._dt_stats_lbls: tuple[tk.Label, tk.Label, tk.Label] | None = None
        self._dt_sess_temps: list[float] = []

        slaves = list(self.root.pack_slaves())
        # Parent packs: bar, prompt_host, chart_host, label row, controls.
        # After we insert nothing yet; chart is still index 2. NTC cards go before chart.
        chart_host = slaves[2] if len(slaves) >= 3 else None

        C = base.C
        cards_row = tk.Frame(self.root, bg=C["bg"])
        if chart_host is not None:
            cards_row.pack(fill="x", padx=10, pady=(12, 0), before=chart_host)
        else:
            cards_row.pack(fill="x", padx=10, pady=(12, 0))

        configured_ntc = set(NTC_CHANNEL_ORDER[: max(0, self.num_thermistors)])
        active_channels = set(self.arduino_channels) if self.arduino is not None else set()
        self._ntc_last_host_s: dict[str, float] = {}
        self._dt_last_host_s: float | None = None

        for channel, label, color in NTC_READOUT_SPEC:
            if channel not in configured_ntc:
                continue
            card = tk.Frame(
                cards_row,
                bg=C["card"],
                padx=14,
                pady=10,
                highlightbackground=C["accent"],
                highlightthickness=1,
            )
            card.pack(side="left", fill="both", expand=True, padx=6)

            tk.Label(
                card,
                text=f"{label}  ({channel})",
                bg=C["card"],
                fg=color,
                font=("Helvetica", 11, "bold"),
                anchor="w",
            ).pack(anchor="w")

            t_lbl = tk.Label(
                card,
                text="-- °C",
                bg=C["card"],
                fg=color,
                font=("Helvetica", 34, "bold"),
            )
            t_lbl.pack(anchor="w")

            min_lbl = tk.Label(card, text="Min  —", bg=C["card"], fg=C["subtext"], font=("Helvetica", 9))
            min_lbl.pack(anchor="w")
            max_lbl = tk.Label(card, text="Max  —", bg=C["card"], fg=C["subtext"], font=("Helvetica", 9))
            max_lbl.pack(anchor="w")
            avg_lbl = tk.Label(card, text="Avg  —", bg=C["card"], fg=C["subtext"], font=("Helvetica", 9))
            avg_lbl.pack(anchor="w")

            self._ntc_temp_lbls[channel] = t_lbl
            self._ntc_stats_lbls[channel] = (min_lbl, max_lbl, avg_lbl)
            self._ntc_sess_temps[channel] = []

        if INA333_CHANNEL in active_channels:
            dt_card = tk.Frame(
                cards_row,
                bg=C["card"],
                padx=14,
                pady=10,
                highlightbackground=C["accent"],
                highlightthickness=1,
            )
            dt_card.pack(side="left", fill="both", expand=True, padx=6)
            tk.Label(
                dt_card,
                text="INA333 ΔT",
                bg=C["card"],
                fg=INA333_COLOR,
                font=("Helvetica", 11, "bold"),
                anchor="w",
            ).pack(anchor="w")
            self._dt_temp_lbl = tk.Label(
                dt_card,
                text="-- °C",
                bg=C["card"],
                fg=INA333_COLOR,
                font=("Helvetica", 34, "bold"),
            )
            self._dt_temp_lbl.pack(anchor="w")
            min_lbl = tk.Label(dt_card, text="Min  —", bg=C["card"], fg=C["subtext"], font=("Helvetica", 9))
            min_lbl.pack(anchor="w")
            max_lbl = tk.Label(dt_card, text="Max  —", bg=C["card"], fg=C["subtext"], font=("Helvetica", 9))
            max_lbl.pack(anchor="w")
            avg_lbl = tk.Label(dt_card, text="Avg  —", bg=C["card"], fg=C["subtext"], font=("Helvetica", 9))
            avg_lbl.pack(anchor="w")
            self._dt_stats_lbls = (min_lbl, max_lbl, avg_lbl)

        # Camera PPG toggle — packed just above the bottom control cards.
        slaves = list(self.root.pack_slaves())
        ctrl = slaves[-1] if slaves else None
        cam_row = tk.Frame(self.root, bg=C["bg"])
        if ctrl is not None:
            cam_row.pack(fill="x", padx=10, pady=(0, 4), before=ctrl)
        else:
            cam_row.pack(fill="x", padx=10, pady=(0, 4))

        self._camera_ppg_chk = tk.Checkbutton(
            cam_row,
            text="Camera PPG stream  (screen-off CameraPpgService)",
            variable=self._camera_ppg_var,
            command=self._on_camera_ppg_toggle,
            bg=C["bg"],
            fg=C["text"],
            activebackground=C["bg"],
            activeforeground=C["text"],
            selectcolor=C["panel"],
            font=("Helvetica", 10, "bold"),
            anchor="w",
            cursor="hand2",
        )
        self._camera_ppg_chk.pack(side="left", padx=(4, 10))

        self._camera_status_lbl = tk.Label(
            cam_row,
            text="Camera PPG: off",
            bg=C["bg"],
            fg=C["subtext"],
            font=("Helvetica", 9),
            anchor="w",
        )
        self._camera_status_lbl.pack(side="left", fill="x", expand=True)

    def _make_camera_adb(self) -> Adb:
        if self._camera_adb is None:
            adb_exec = find_adb(None)
            serial = resolve_adb_serial(adb_exec, None)
            self._camera_adb = Adb(adb_exec, serial)
        return self._camera_adb

    def _set_camera_status(self, text: str, *, ok: bool | None = None) -> None:
        if ok is True:
            color = base.C["green"]
        elif ok is False:
            color = base.C["red"]
        else:
            color = base.C["subtext"]
        self._camera_status_lbl.config(text=text, fg=color)

    def _on_camera_ppg_toggle(self) -> None:
        want = bool(self._camera_ppg_var.get())
        if want:
            self._start_camera_ppg(reason="checkbox")
        else:
            self._stop_camera_ppg(reason="checkbox")

    def _start_camera_ppg(self, *, reason: str) -> None:
        """Launch CameraPpgService (screen-off); while recording, also log PPG."""
        if self._camera_ppg_active and self._camera_thread is not None and self._camera_thread.is_alive():
            self._set_camera_status("Camera PPG: streaming", ok=True)
            return

        adb = self._make_camera_adb()
        try:
            cam.grant_camera_permission(adb)
            cam.adb_forward(adb, CAMERA_PPG_PORT, CAMERA_PPG_PORT)
            cam.launch_camera_ppg(
                adb,
                CAMERA_PPG_PORT,
                CAMERA_PPG_ROI,
                screen_off=CAMERA_PPG_SCREEN_OFF,
            )
            self._camera_ppg_active = True
            self._camera_ppg_var.set(True)
            if self.recording:
                self._add_label("camera_ppg_start")
            component = (
                f"{cam.CAMERA_PACKAGE}/{cam.CAMERA_SERVICE_LAUNCHER}"
                if CAMERA_PPG_SCREEN_OFF
                else f"{cam.CAMERA_PACKAGE}/{cam.CAMERA_ACTIVITY}"
            )
            print(
                f"✓ Camera PPG launched "
                f"({component}, screen_off={CAMERA_PPG_SCREEN_OFF}, "
                f"port {CAMERA_PPG_PORT}, ROI {CAMERA_PPG_ROI:.2f}) [{reason}]"
            )
            # If the thermal protocol wants the display off, re-blank after the
            # brief wake needed to start the camera FGS.
            if getattr(self, "screen_off_during_recording", False) and self.recording:
                cam.turn_device_screen_off(adb)
        except Exception as exc:
            self._camera_ppg_active = False
            self._camera_ppg_var.set(False)
            self._set_camera_status(f"Camera PPG: launch failed — {exc}", ok=False)
            print(f"Camera PPG launch failed: {exc}", file=sys.stderr)
            return

        if not self.recording:
            self._set_camera_status(
                f"Camera PPG: service on (port {CAMERA_PPG_PORT}) — will log when recording",
                ok=True,
            )
            return

        self._start_camera_ppg_logger(adb)

    def _start_camera_ppg_logger(self, adb: Adb | None = None) -> None:
        """Host-side TCP logger into <recording>_camera/ (only while recording)."""
        if not self.recording:
            return
        if self._camera_thread is not None and self._camera_thread.is_alive():
            return
        adb = adb or self._make_camera_adb()
        prefix = base.safe_name(self._recording_name or "camera_ppg")
        self._camera_dir = os.path.join(self.data_dir, f"{prefix}_camera")
        os.makedirs(self._camera_dir, exist_ok=True)
        self._camera_stop = threading.Event()
        try:
            anchor = device_epoch_ms(adb)
        except Exception:
            anchor = None
        session_t0 = time.monotonic()
        stop_event = self._camera_stop
        run_dir = Path(self._camera_dir)
        # Service already launched by _start_camera_ppg; don't relaunch / don't
        # force-stop it when the host logger thread ends (checkbox may stay on).
        already_launched = self._camera_ppg_active

        def _worker() -> None:
            cam.record_ppg_camera(
                run_dir,
                stop_event,
                session_t0,
                adb,
                host_port=CAMERA_PPG_PORT,
                device_port=CAMERA_PPG_PORT,
                roi=CAMERA_PPG_ROI,
                device_epoch_anchor_ms=anchor,
                screen_off=CAMERA_PPG_SCREEN_OFF,
                launch=not already_launched,
                stop_device=False,
            )

        self._camera_thread = threading.Thread(
            target=_worker, name="ntc-camera-ppg", daemon=True
        )
        self._camera_thread.start()
        self._set_camera_status(
            f"Camera PPG: streaming → {os.path.basename(self._camera_dir)}",
            ok=True,
        )
        print(f"✓ Camera PPG host logger → {self._camera_dir}")

    def _stop_camera_ppg(self, *, reason: str, keep_app: bool = False) -> None:
        """Stop host logger; force-stop the camera app unless keep_app=True."""
        if self._camera_stop is not None:
            self._camera_stop.set()
        if self._camera_thread is not None:
            self._camera_thread.join(timeout=8.0)
            self._camera_thread = None
        self._camera_stop = None

        summary_path = Path(self._camera_dir) / "camera_ppg_summary.json" if self._camera_dir else None
        if summary_path is not None and summary_path.is_file():
            try:
                self._last_camera_metadata = json.loads(summary_path.read_text())
            except Exception:
                self._last_camera_metadata = {
                    "enabled": True,
                    "output_dir": self._camera_dir,
                    "summary_path": str(summary_path),
                }

        if keep_app and self._camera_ppg_active:
            self._set_camera_status(
                f"Camera PPG: app on (logging stopped) [{reason}]",
                ok=True,
            )
            print(f"✓ Camera PPG host logger stopped [{reason}] (app left running)")
            return

        try:
            cam.stop_camera_activity(self._make_camera_adb())
        except Exception:
            pass
        try:
            cam.adb_remove_forward(self._make_camera_adb(), CAMERA_PPG_PORT)
        except Exception:
            pass

        was_active = self._camera_ppg_active
        self._camera_ppg_active = False
        self._camera_ppg_var.set(False)
        if was_active and self.recording:
            self._add_label("camera_ppg_stop")
        self._set_camera_status("Camera PPG: off", ok=None)
        print(f"✓ Camera PPG stopped [{reason}]")

    def _update_arduino_status(self) -> None:
        if self.arduino is None:
            self._arduino_status_lbl.config(text="Arduino disabled", fg=base.C["subtext"])
            return

        have_live = False
        for channel, t_lbl in self._ntc_temp_lbls.items():
            sample = self.arduino.latest(channel, max_age_s=10.0)
            if sample is None:
                continue
            have_live = True
            temp_c = sample.temp_c
            t_lbl.config(text=f"{temp_c:.2f} °C")
            sess = self._ntc_sess_temps.setdefault(channel, [])
            if self._ntc_last_host_s.get(channel) != sample.host_time_s:
                sess.append(temp_c)
                self._ntc_last_host_s[channel] = sample.host_time_s
            if sess:
                min_lbl, max_lbl, avg_lbl = self._ntc_stats_lbls[channel]
                min_lbl.config(text=f"Min  {min(sess):.2f} °C")
                max_lbl.config(text=f"Max  {max(sess):.2f} °C")
                avg_lbl.config(text=f"Avg  {sum(sess) / len(sess):.2f} °C")

        if self._dt_temp_lbl is not None:
            sample = self.arduino.latest(INA333_CHANNEL, max_age_s=10.0)
            if sample is not None:
                have_live = True
                temp_c = sample.temp_c
                self._dt_temp_lbl.config(text=f"{temp_c:.3f} °C")
                if self._dt_last_host_s != sample.host_time_s:
                    self._dt_sess_temps.append(temp_c)
                    self._dt_last_host_s = sample.host_time_s
                if self._dt_stats_lbls is not None and self._dt_sess_temps:
                    min_lbl, max_lbl, avg_lbl = self._dt_stats_lbls
                    min_lbl.config(text=f"Min  {min(self._dt_sess_temps):.3f} °C")
                    max_lbl.config(text=f"Max  {max(self._dt_sess_temps):.3f} °C")
                    avg_lbl.config(
                        text=f"Avg  {sum(self._dt_sess_temps) / len(self._dt_sess_temps):.3f} °C"
                    )

        if have_live:
            self._arduino_status_lbl.config(
                text=f"Arduino OK  |  {self.arduino.samples} samples",
                fg=base.C["green"],
            )
            return
        # No live Arduino samples: either still waiting, or soft-fallback (tablet only).
        if self.arduino.port or self.arduino.samples > 0:
            self._arduino_status_lbl.config(
                text=f"Arduino waiting... {self.arduino.samples} samples",
                fg=base.C["yellow"],
            )
        else:
            self._arduino_status_lbl.config(
                text="Arduino not connected — tablet zones only",
                fg=base.C["subtext"],
            )

    def _rewrite_protocol_timing_card(self) -> None:
        """Replace colleague heat/cooldown card with manual-label timing."""

        def walk(widget: tk.Misc) -> bool:
            if isinstance(widget, tk.LabelFrame) and "Protocol" in str(widget.cget("text")):
                for child in widget.winfo_children():
                    if isinstance(child, tk.Label):
                        child.config(
                            text=(
                                "Labels: manual entry\n"
                                "No timed pad popups\n"
                                "Stop [R] when done"
                            )
                        )
                        return True
            for child in widget.winfo_children():
                if walk(child):
                    return True
            return False

        walk(self.root)

    def _start_record(self) -> None:
        self.pad_sec = float(self.heat_sec)
        self._last_camera_metadata = None
        super()._start_record()
        if self.recording:
            self._protocol_stage = "recording"
            self._prompt_lbl.config(
                text="Recording — add labels manually. Stop [R] when done.",
                fg=base.C["blue"],
            )
            # If the camera checkbox is already on, start host-side PPG logging now.
            if self._camera_ppg_var.get():
                if not self._camera_ppg_active:
                    self._start_camera_ppg(reason="record_start")
                else:
                    self._start_camera_ppg_logger()
                    if not any(lbl == "camera_ppg_start" for _, lbl in self._live_labels):
                        self._add_label("camera_ppg_start")

    def _stop_record(self, manual: bool = False) -> None:
        # Host logger uses stop_device=False, so the FGS survives recording stop
        # when the checkbox stays on — no relaunch needed.
        keep_app = bool(self._camera_ppg_var.get()) and self._camera_ppg_active
        if self._camera_thread is not None or self._camera_ppg_active:
            if keep_app:
                self._stop_camera_ppg(reason="record_stop", keep_app=True)
            else:
                self._stop_camera_ppg(reason="record_stop", keep_app=False)
        super()._stop_record(manual=manual)

    def _save_and_show(
        self,
        rows: list[dict],
        duration: float,
        labels: list[tuple[float, str]],
        final_stage: str,
        manual_stop: bool,
        rec_start_offset: float,
    ) -> None:
        super()._save_and_show(
            rows, duration, labels, final_stage, manual_stop, rec_start_offset
        )
        if not rows:
            return
        prefix = base.safe_name(self._recording_name)
        meta_path = os.path.join(self.data_dir, f"{prefix}_metadata.json")
        if not os.path.isfile(meta_path):
            return
        try:
            with open(meta_path) as fh:
                metadata = json.load(fh)
        except Exception:
            return
        metadata["camera_ppg"] = self._last_camera_metadata or {
            "enabled": bool(self._camera_ppg_var.get() or self._camera_ppg_active),
            "package": cam.CAMERA_PACKAGE,
            "activity": cam.CAMERA_ACTIVITY,
            "port": CAMERA_PPG_PORT,
            "roi_fraction": CAMERA_PPG_ROI,
            "output_dir": self._camera_dir or "",
            "note": "toggled via Camera PPG checkbox in NTC protocol UI",
        }
        with open(meta_path, "w") as fh:
            json.dump(metadata, fh, indent=2)
        if self._last_camera_metadata is not None:
            samples = self._last_camera_metadata.get("samples", 0)
            current = self._result_lbl.cget("text")
            self._result_lbl.config(
                text=f"{current}\nCamera PPG samples: {samples}",
                fg=base.C["green"],
            )

    def _on_close(self) -> None:
        self._stop_camera_ppg(reason="window_close", keep_app=False)
        super()._on_close()

    def _schedule_protocol(self) -> None:
        """No timed pad popups; user adds labels manually and stops with [R]."""
        self._cancel_protocol_timers()

    def _update_prompt_countdown(self, rec_elapsed: float) -> None:
        if not self.recording:
            return
        if self._protocol_stage == "done":
            self._prompt_lbl.config(text="DONE — saving recording…", fg=base.C["green"])
            return
        cam_note = "  |  Camera PPG ON" if self._camera_ppg_active else ""
        self._prompt_lbl.config(
            text=(
                f"Recording {rec_elapsed:.0f}s — add labels manually. "
                f"Stop [R] when done.{cam_note}"
            ),
            fg=base.C["blue"],
        )


def main() -> None:
    global INCLUDE_INA333

    parser = argparse.ArgumentParser(
        description=(
            "Live thermal zone monitor with guided heating protocol "
            "(Ginger NTC Arduino firmware)."
        )
    )
    parser.add_argument("--interval", type=int, default=base.DEFAULT_UPDATE_INTERVAL_MS, help=argparse.SUPPRESS)
    parser.add_argument(
        "--history",
        type=int,
        default=base.DEFAULT_HISTORY_LENGTH,
        help=f"rolling plot window in frames (default: {base.DEFAULT_HISTORY_LENGTH})",
    )
    parser.add_argument("--unique-only", action="store_true", help="track only one zone per exact-duplicate group")
    parser.add_argument(
        "--target-only",
        action="store_true",
        help="track only common physical thermistor zones (battery, CPU, GPU, display, etc.)",
    )
    parser.add_argument("--delta", action="store_true", help="plot temperature change relative to averaged baseline")
    parser.add_argument(
        "--baseline-samples",
        type=int,
        default=base.DEFAULT_BASELINE_SAMPLES,
        help=f"baseline / unique-detection samples (default: {base.DEFAULT_BASELINE_SAMPLES})",
    )
    parser.add_argument(
        "--baseline-sec",
        type=float,
        default=BASELINE_SEC,
        help=f"baseline duration before first pad prompt (default: {BASELINE_SEC:g})",
    )
    parser.add_argument(
        "--pad-sec",
        type=float,
        default=PAD_SEC,
        help=f"duration of each pad stage before prompting for the next pad (default: {PAD_SEC:g})",
    )
    parser.add_argument(
        "--heat-sec",
        type=float,
        default=None,
        help="alias for --pad-sec (deprecated name from colleague script)",
    )
    parser.add_argument(
        "--cooldown-sec",
        type=float,
        default=PAD_SEC,
        help="unused for sequential-pad protocol (kept for CLI compatibility)",
    )
    parser.add_argument("--no-arduino", action="store_true", help="disable Arduino thermistor ground-truth logging")
    parser.add_argument(
        "--num-thermistors",
        type=int,
        choices=[0, 1],
        default=NTC_NUM_THERMISTORS,
        help=(
            "NTC logging: 0=disabled, 1=NTC4/A4 only "
            f"(default: {NTC_NUM_THERMISTORS}; NTC1–NTC3 are not logged)"
        ),
    )
    parser.add_argument(
        "--ina333",
        action="store_true",
        help="also log/plot the INA333 differential ΔT channel (off by default)",
    )
    parser.add_argument(
        "--arduino-port",
        type=str,
        default=ARDUINO_PORT,
        help=(
            "Arduino serial port; empty auto-detects the non-SN usbmodem port "
            f"(script default: {ARDUINO_PORT!r} → auto)"
        ),
    )
    parser.add_argument(
        "--arduino-baud",
        type=int,
        default=NTC_BAUD,
        help=f"Arduino serial baud rate (default: {NTC_BAUD} for thermistor.ino)",
    )
    parser.add_argument(
        "--no-arduino-auto-kill",
        action="store_true",
        help="do not auto-kill processes holding the Arduino serial port",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DATA_DIR,
        help=f"directory for saved recordings (default from script top: {DATA_DIR})",
    )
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
        choices=sorted(base.CAPACITANCE_SOURCES),
        default=base.DEFAULT_CAPACITANCE_SOURCE,
        help=f"capacitance matrix source to stream (default: {base.DEFAULT_CAPACITANCE_SOURCE})",
    )
    parser.add_argument(
        "--capacitance-path",
        default="",
        help="custom readable device path for a capacitance matrix source; overrides --capacitance-source",
    )
    parser.add_argument(
        "--capacitance-rate",
        type=float,
        default=base.DEFAULT_CAPACITANCE_RATE_HZ,
        help=f"capacitance stream target rate in Hz; 0 means uncapped (default: {base.DEFAULT_CAPACITANCE_RATE_HZ:g})",
    )
    parser.add_argument(
        "--capacitance-baseline-samples",
        type=int,
        default=base.DEFAULT_CAPACITANCE_BASELINE_SAMPLES,
        help=f"startup capacitance frames used for median baseline (default: {base.DEFAULT_CAPACITANCE_BASELINE_SAMPLES})",
    )
    parser.add_argument(
        "--capacitance-active-threshold",
        type=float,
        default=base.DEFAULT_CAPACITANCE_ACTIVE_THRESHOLD,
        help=f"active pixel threshold on abs(matrix-baseline) (default: {base.DEFAULT_CAPACITANCE_ACTIVE_THRESHOLD:g})",
    )
    parser.add_argument(
        "--capacitance-save-matrices",
        action="store_true",
        help="save every raw and signed-delta capacitance matrix CSV, not just summaries/active pixels",
    )
    args = parser.parse_args()

    pad_sec = float(args.heat_sec) if args.heat_sec is not None else float(args.pad_sec)

    if args.history < 2:
        raise SystemExit("--history must be >= 2")
    if args.baseline_samples < 1:
        raise SystemExit("--baseline-samples must be >= 1")
    if args.baseline_sec <= 0 or pad_sec <= 0:
        raise SystemExit("--baseline-sec and --pad-sec must both be positive")
    if args.capacitance_rate < 0:
        raise SystemExit("--capacitance-rate must be >= 0")
    if args.capacitance_baseline_samples < 1:
        raise SystemExit("--capacitance-baseline-samples must be >= 1")
    if args.capacitance_active_threshold < 0:
        raise SystemExit("--capacitance-active-threshold must be >= 0")

    contact_regions = base.parse_int_list(args.contact_regions) if args.contact_regions else []
    contact_temps_c = base.parse_float_list(args.contact_temps) if args.contact_temps else []
    if args.contact_calibration and args.contact_temp_source == "manual":
        if contact_regions and contact_temps_c and len(contact_regions) != len(contact_temps_c):
            raise SystemExit("--contact-regions and --contact-temps must have the same count")

    INCLUDE_INA333 = bool(args.ina333)
    arduino_enabled = (not args.no_arduino) and args.num_thermistors > 0
    num_thermistors = int(args.num_thermistors)
    arduino_port = args.arduino_port
    if arduino_enabled:
        # Soft-fallback when no Arduino is attached: tablet thermal zones only.
        arduino_port = find_ntc_arduino_port(args.arduino_port)
        if not arduino_port:
            arduino_enabled = False
            num_thermistors = 0
    if (
        args.contact_calibration
        and args.contact_temp_source == "arduino-cooldown-plateau"
        and not arduino_enabled
    ):
        raise SystemExit(
            "--contact-temp-source arduino-cooldown-plateau requires Arduino logging "
            "(use --num-thermistors 1 and do not pass --no-arduino)"
        )
    if args.keep_screen_on and args.screen_off_during_recording:
        raise SystemExit("--keep-screen-on conflicts with --screen-off-during-recording")

    root = tk.Tk()
    NtcThermalZoneMonitor(
        root,
        update_interval_ms=args.interval,
        history_length=args.history,
        unique_only=args.unique_only,
        target_only=args.target_only,
        show_delta=args.delta,
        baseline_samples=args.baseline_samples,
        data_dir=args.data_dir,
        baseline_sec=args.baseline_sec,
        heat_sec=pad_sec,
        cooldown_sec=pad_sec,
        arduino_enabled=arduino_enabled,
        arduino_port=arduino_port,
        arduino_baud=args.arduino_baud,
        arduino_auto_kill_port_owner=not args.no_arduino_auto_kill,
        num_thermistors=num_thermistors,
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
