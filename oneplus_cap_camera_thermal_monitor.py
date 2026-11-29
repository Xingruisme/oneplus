#!/usr/bin/env python3
"""Synchronized OnePlus raw capacitance, camera PPG, and thermal recorder.

Selected traces first stream into a disposable preview so the rolling tablet
shell baseline can be checked without saving samples. Starting a recording
keeps those streams alive; when recording stops, the preview prefix is removed
and the remaining samples are moved into the permanent session directory.
Checkboxes can also start or stop traces during preview and recording. Every
enabled recorded stream uses the same host monotonic session clock:

    capacitance.csv        raw + baseline-relative 38x54 capacitance frames
    camera_ppg.csv         red/green/blue front-camera ROI means
    ppg_green.csv          camera green channel in the legacy PPG schema
    thermal.csv            tablet thermal zones plus Arduino NTC1–NTC4, when present
    metadata.json          common timing, configuration, and output summaries

The first activation of each modality writes in the session directory.
Reactivations write under ``segments/<modality>_NN/`` so earlier data is never
overwritten; metadata.json records every segment's start and stop offset.

The widescreen dashboard places thermal traces on the left and the capacitance
map plus high-pass camera PPG on the right.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from tkinter import messagebox
import tkinter as tk

import matplotlib

matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

import oneplus_camera_ppg_monitor as camera
import oneplus_ppg_monitor as opm
from oneplus_capacitance import (
    COLS,
    DATA_ONEPLUS,
    DEFAULT_MATRIX_SOURCE,
    MATRIX_SOURCES,
    ROWS,
    Adb,
    find_adb,
    resolve_adb_serial,
)
DATA_ROOT = DATA_ONEPLUS / "cap_thermal_log"


ROOT = Path(__file__).resolve().parent
THERMAL_LOGGING_DIR = (
    ROOT / "intermediate-temp" / "platform-tools" / "oneplus" / "thermal" / "logging"
)
if str(THERMAL_LOGGING_DIR) not in sys.path:
    sys.path.insert(0, str(THERMAL_LOGGING_DIR))

import thermalzone_monitor_protocol as thermal_base  # noqa: E402
import thermalzone_monitor_protocol_ntc as thermal_ntc  # noqa: E402


THERMAL_CSV_NAME = "thermal.csv"
THERMAL_FIELDS = (
    "timestamp_ms",
    "t_s",
    "source",
    "zone",
    "type",
    "temp_mC",
    "temp_C",
    "arduino_elapsed_s",
    "arduino_raw_adc",
)
# Arduino ground-truth thermistors (thermistor.ino CSV columns).
# A0 ← NTC1, A1 ← NTC2, A2 ← NTC3, A4 ← NTC4.
NTC_GROUND_TRUTH_CHANNELS = ("A0", "A1", "A2", "A4")
NTC_GROUND_TRUTH_LABELS = {
    "A0": "NTC1",
    "A1": "NTC2",
    "A2": "NTC3",
    "A4": "NTC4",
}
NTC_PRINT_COLORS = {
    "A0": "#f1c40f",  # NTC1 — yellow
    "A1": "#27ae60",  # NTC2 — green
    "A2": "#2980b9",  # NTC3 — blue
    "A4": "#e74c3c",  # NTC4 — red
}
# These three tablet sensors are constant/invalid on this OnePlus device.
# Filtering by both sysfs ID and type keeps the exclusion robust to either
# stable zone numbering or a future kernel that renumbers the same sensors.
BAD_THERMAL_ZONE_IDS = frozenset(
    {"thermal_zone29", "thermal_zone30", "thermal_zone50"}
)
BAD_THERMAL_ZONE_TYPES = frozenset(
    {"ltepa_ntc", "nrpa_ntc", "sub_batt_temp"}
)
PLOT_WINDOW_S = 120.0
UI_REFRESH_MS = 200
MAX_THERMAL_POINTS = 2400
SHELL_BASELINE_TYPES = ("shell_front", "shell_frame", "shell_back")
BASELINE_TARGET_C = 30.8
BASELINE_MIN_C = 30.5
BASELINE_MAX_C = 31.0
BASELINE_WINDOW_S = 90.0
BASELINE_MAX_SLOPE_C_PER_MIN = 0.20
BASELINE_MAX_DRIFT_C = 0.20

BG = "#FFFFFF"
PANEL = "#ffffff"
TEXT = "#172033"
MUTED = "#667085"
GREEN = "#16855b"
RED = "#c0392b"
BLUE = "#2867b2"

# Same family palette / grouping as plot_wholepad_stabilized_temp.py.
FAMILY_COLORS = {
    "cpu_big": "#1f77b4",
    "cpu_bigbig": "#00a6c9",
    "cpu_little": "#9ecae1",
    "gpu": "#2ca02c",
    "apu": "#8fd175",
    "dram": "#ff7f0e",
    "soc": "#d62728",
    "md": "#e377c2",
    "ntc": "#9467bd",
    "pmic6363": "#8c564b",
    "pmic6373": "#c49c94",
    "pmic6338": "#4d4d4d",
    "battery": "#b8860b",
    "charger": "#006d77",
    "shell": "#7f7f7f",
    "consys": "#ff9896",
    "other": "#333333",
}


def zone_family(zone_type: str) -> str:
    """Map a thermal zone type name to a thermistor family."""
    t = (zone_type or "").strip()
    if t.startswith("cpu_bigbig"):
        return "cpu_bigbig"
    if t.startswith("cpu_big"):
        return "cpu_big"
    if t.startswith("cpu_little"):
        return "cpu_little"
    if t.startswith("gpu"):
        return "gpu"
    if t.startswith("apu"):
        return "apu"
    if t.startswith("dram"):
        return "dram"
    if t.startswith("soc"):
        return "soc"
    if re.fullmatch(r"md\d+", t):
        return "md"
    if t.endswith("_ntc") or t.endswith("ntc"):
        return "ntc"
    if t.startswith("pmic6363"):
        return "pmic6363"
    if t.startswith("pmic6373"):
        return "pmic6373"
    if t.startswith("pmic6338"):
        return "pmic6338"
    if t in {"battery", "mtk-battery", "sub_batt_temp"} or "batt" in t:
        return "battery"
    if "charger" in t or t == "charge_pump_temp":
        return "charger"
    if t.startswith("shell"):
        return "shell"
    if t == "consys":
        return "consys"
    return "other"


def family_color(zone: str, type_name: str) -> str:
    if zone.startswith("arduino_thermistor_"):
        channel = zone.rsplit("_", 1)[-1]
        return NTC_PRINT_COLORS.get(channel, FAMILY_COLORS["ntc"])
    return FAMILY_COLORS.get(zone_family(type_name), FAMILY_COLORS["other"])


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
    return cleaned or "multimodal"


def baseline_metrics(
    points: list[tuple[float, float]],
    *,
    window_s: float,
    min_c: float,
    max_c: float,
    max_slope_c_per_min: float,
    max_drift_c: float,
) -> dict[str, float | bool] | None:
    """Return rolling shell metrics; readiness uses only the fitted slope."""
    finite = [
        (float(t_s), float(temp_c))
        for t_s, temp_c in points
        if np.isfinite(t_s) and np.isfinite(temp_c)
    ]
    if len(finite) < 3:
        return None
    latest_s = finite[-1][0]
    window = [(t_s, temp_c) for t_s, temp_c in finite if t_s >= latest_s - window_s]
    if len(window) < 3:
        return None
    covered_s = window[-1][0] - window[0][0]
    times = np.asarray([item[0] for item in window], dtype=float)
    temperatures = np.asarray([item[1] for item in window], dtype=float)
    slope_c_per_min = float(np.polyfit(times, temperatures, 1)[0] * 60.0)
    endpoint_window_s = min(15.0, max(1.0, window_s / 4.0))
    start_values = temperatures[times <= times[0] + endpoint_window_s]
    end_values = temperatures[times >= times[-1] - endpoint_window_s]
    start_c = float(np.mean(start_values))
    current_c = float(np.mean(end_values))
    drift_c = current_c - start_c
    average_c = float(np.mean(temperatures))
    has_full_window = covered_s >= max(0.0, window_s - 2.0)
    temperature_ready = min_c <= current_c <= max_c
    slope_ready = abs(slope_c_per_min) <= max_slope_c_per_min
    drift_ready = abs(drift_c) <= max_drift_c
    return {
        "covered_s": covered_s,
        "average_c": average_c,
        "current_c": current_c,
        "slope_c_per_min": slope_c_per_min,
        "drift_c": drift_c,
        "temperature_ready": temperature_ready,
        "slope_ready": slope_ready,
        "drift_ready": drift_ready,
        "ready": has_full_window and slope_ready,
    }


def make_session_dir(name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    base = DATA_ROOT / f"session_{stamp}_{safe_name(name)}"
    candidate = base
    suffix = 2
    while candidate.exists():
        candidate = Path(f"{base}_{suffix}")
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


class CapturingNtcReader(thermal_ntc.NtcArduinoThermistorReader):
    """NTC reader that forwards every parsed sample to the session logger."""

    def __init__(self, *args, sample_callback, **kwargs) -> None:
        self._sample_callback = sample_callback
        super().__init__(*args, **kwargs)

    def _store_sample(
        self,
        channel: str,
        temp_c: float,
        arduino_elapsed_s: float | None,
        raw_adc: float | None,
    ) -> None:
        super()._store_sample(channel, temp_c, arduino_elapsed_s, raw_adc)
        self._sample_callback(channel, temp_c, arduino_elapsed_s, raw_adc)


class MultimodalMonitor:
    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root = root
        self.args = args
        self.streaming = False
        self.recording = False
        self.transitioning = False
        self.closing = False
        self.session_t0 = 0.0
        self.session_dir: Path | None = None
        self.output_root: Path | None = None
        self.preview_tempdir: tempfile.TemporaryDirectory[str] | None = None
        self.adb: Adb | None = None
        self.adb_serial: str | None = None
        self.threads: list[threading.Thread] = []
        self.modality_threads: dict[str, threading.Thread] = {}
        self.modality_events: dict[str, threading.Event] = {}
        self.modality_counts: dict[str, int] = defaultdict(int)
        self.modality_segments: list[dict[str, object]] = []
        self.modality_segment_states: dict[str, dict[str, object]] = {}
        self.recording_start_offset_s: float | None = None
        self.label_panel: opm.ActivityLabelPanel | None = None
        self.activity_labels: list[dict[str, object]] = []
        self.cap_settings: opm.Settings | None = None
        self.device_anchor: int | None = None
        self.device_info: dict[str, object] | None = None
        self.worker_errors: list[str] = []
        self.state_lock = threading.Lock()

        self.cap_tailer: opm.CapHeatmapTailer | None = None
        self.ppg_tailer: opm.PpgLogTailer | None = None
        self.camera_control: camera.CameraStreamControl | None = None
        self.thermal_traces: dict[str, tuple[deque[float], deque[float]]] = {}
        self.thermal_types: dict[str, str] = {}
        self.thermal_lines: dict[str, object] = {}
        self.label_artists: list[object] = []
        self.last_cap_frame = 0
        self.last_ppg_samples = 0
        self.thermal_samples = 0
        self.ntc_latest: dict[str, float] = {}
        self.ntc_arduino_elapsed_s: float | None = None
        self.shell_baseline_points: deque[tuple[float, float]] = deque(
            maxlen=MAX_THERMAL_POINTS
        )
        self.baseline_ready = False
        self.last_baseline_metrics: dict[str, float | bool] | None = None

        self.cap_enabled = tk.BooleanVar(value=True)
        self.camera_enabled = tk.BooleanVar(value=False)
        self.thermal_enabled = tk.BooleanVar(value=True)
        self.name_var = tk.StringVar(value=args.name)
        self.status_var = tk.StringVar(
            value="Select traces, then start streaming to check the thermal baseline."
        )
        self.elapsed_var = tk.StringVar(value="00:00.0")
        self.baseline_var = tk.StringVar(
            value="BASELINE  ·  Start streaming to evaluate shell temperature"
        )
        self.ntc_value_vars = {
            ch: tk.StringVar(value="— °C") for ch in NTC_GROUND_TRUTH_CHANNELS
        }

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(UI_REFRESH_MS, self._refresh)

    def _build_ui(self) -> None:
        self.root.title("OnePlus Multimodal Recorder")
        self.root.geometry(self.args.geometry)
        self.root.minsize(1200, 720)
        self.root.configure(bg=BG)

        controls = tk.Frame(self.root, bg=PANEL, padx=14, pady=10)
        controls.pack(fill="x", padx=10, pady=(10, 6))

        tk.Label(
            controls,
            text="ONEPLUS MULTIMODAL RECORDER",
            bg=PANEL,
            fg=TEXT,
            font=("Helvetica", 13, "bold"),
        ).pack(side="left", padx=(0, 18))

        tk.Label(controls, text="Session:", bg=PANEL, fg=MUTED).pack(side="left")
        self.name_entry = tk.Entry(
            controls,
            textvariable=self.name_var,
            width=22,
            bg="#f8fafc",
            fg=TEXT,
            relief="solid",
            bd=1,
        )
        self.name_entry.pack(side="left", padx=(5, 16), ipady=3)

        self.checkbuttons: dict[str, tk.Checkbutton] = {}
        for name, text, variable in (
            ("capacitance", "Raw cap frames", self.cap_enabled),
            ("camera_ppg", "Camera PPG", self.camera_enabled),
            ("thermal", "Thermal + NTC1–4", self.thermal_enabled),
        ):
            check = tk.Checkbutton(
                controls,
                text=text,
                variable=variable,
                command=lambda modality=name: self._on_modality_toggle(modality),
                bg=PANEL,
                fg=TEXT,
                activebackground=PANEL,
                selectcolor=PANEL,
                font=("Helvetica", 10, "bold"),
            )
            check.pack(side="left", padx=7)
            self.checkbuttons[name] = check

        self.record_button = tk.Button(
            controls,
            text="●  Start Recording",
            command=self.toggle_recording,
            bg=MUTED,
            fg="black",
            activebackground="#116b49",
            activeforeground="black",
            relief="flat",
            padx=16,
            pady=7,
            state="disabled",
            font=("Helvetica", 10, "bold"),
        )
        self.record_button.pack(side="right")

        self.stream_button = tk.Button(
            controls,
            text="▶  Start Streaming",
            command=self.toggle_streaming,
            bg=BLUE,
            fg="black",
            activebackground="#1f5597",
            activeforeground="black",
            relief="flat",
            padx=16,
            pady=7,
            font=("Helvetica", 10, "bold"),
        )
        self.stream_button.pack(side="right", padx=(0, 8))

        tk.Label(
            controls,
            textvariable=self.elapsed_var,
            bg=PANEL,
            fg=RED,
            font=("Menlo", 12, "bold"),
        ).pack(side="right", padx=16)

        status = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg=BG,
            fg=MUTED,
            anchor="w",
            font=("Helvetica", 9),
        )
        status.pack(fill="x", padx=14, pady=(0, 4))

        self.baseline_label = tk.Label(
            self.root,
            textvariable=self.baseline_var,
            bg=PANEL,
            fg=MUTED,
            anchor="w",
            padx=12,
            pady=8,
            relief="solid",
            bd=1,
            font=("Menlo", 10, "bold"),
        )
        self.baseline_label.pack(fill="x", padx=10, pady=(0, 4))

        ntc_bar = tk.Frame(self.root, bg=PANEL, padx=12, pady=8)
        ntc_bar.pack(fill="x", padx=10, pady=(0, 4))
        tk.Label(
            ntc_bar,
            text="NTC GT",
            bg=PANEL,
            fg=TEXT,
            font=("Helvetica", 10, "bold"),
        ).pack(side="left", padx=(0, 14))
        self.ntc_value_labels: dict[str, tk.Label] = {}
        for ch in NTC_GROUND_TRUTH_CHANNELS:
            color = NTC_PRINT_COLORS[ch]
            card = tk.Frame(ntc_bar, bg=PANEL)
            card.pack(side="left", padx=(0, 18))
            tk.Label(
                card,
                text=f"{NTC_GROUND_TRUTH_LABELS[ch]} ({ch})",
                bg=PANEL,
                fg=color,
                font=("Helvetica", 9, "bold"),
            ).pack(anchor="w")
            value_lbl = tk.Label(
                card,
                textvariable=self.ntc_value_vars[ch],
                bg=PANEL,
                fg=color,
                font=("Menlo", 18, "bold"),
            )
            value_lbl.pack(anchor="w")
            self.ntc_value_labels[ch] = value_lbl

        labels = tk.Frame(self.root, bg=BG, padx=4, pady=3)
        labels.pack(fill="x", padx=10, pady=(0, 4))
        tk.Label(
            labels,
            text="Activity label:",
            bg=BG,
            fg=MUTED,
            font=("Helvetica", 9, "bold"),
        ).pack(side="left", padx=(0, 6))
        self.label_entry = tk.Entry(
            labels,
            width=34,
            bg=PANEL,
            fg=TEXT,
            insertbackground=TEXT,
            relief="solid",
            bd=1,
            state="disabled",
        )
        self.label_entry.pack(side="left", ipady=3)
        self.label_entry.bind("<Return>", lambda _event: self._add_activity_label())
        self.label_button = tk.Button(
            labels,
            text="Add Label",
            command=self._add_activity_label,
            bg=BLUE,
            fg="black",
            activebackground="#1f5597",
            activeforeground="black",
            relief="flat",
            padx=12,
            pady=4,
            state="disabled",
            font=("Helvetica", 9, "bold"),
        )
        self.label_button.pack(side="left", padx=7)
        self.calibrate_button = tk.Button(
            labels,
            text="Calibrate AE",
            command=self._calibrate_camera_ae,
            bg=BLUE,
            fg="black",
            activebackground="#1f5597",
            activeforeground="black",
            relief="flat",
            padx=12,
            pady=4,
            state="disabled",
            font=("Helvetica", 9, "bold"),
        )
        self.calibrate_button.pack(side="left", padx=7)
        self.recent_label_var = tk.StringVar(value="No labels yet.")
        tk.Label(
            labels,
            textvariable=self.recent_label_var,
            bg=BG,
            fg=MUTED,
            anchor="w",
            font=("Helvetica", 9),
        ).pack(side="left", fill="x", expand=True, padx=(8, 0))

        figure = Figure(figsize=(16, 8.0), dpi=100, facecolor=BG)
        grid = GridSpec(
            2,
            2,
            figure=figure,
            width_ratios=(1.0, 1.0),
            height_ratios=(1.15, 0.85),
            wspace=0.22,
            hspace=0.32,
            left=0.055,
            right=0.97,
            top=0.94,
            bottom=0.08,
        )
        self.figure = figure
        self.thermal_ax = figure.add_subplot(grid[:, 0])
        self.cap_ax = figure.add_subplot(grid[0, 1])
        self.ppg_ax = figure.add_subplot(grid[1, 1])

        self._style_axis(self.thermal_ax, "Thermal zones + NTC1–4", "Elapsed time (s)", "°C")
        self._style_axis(self.cap_ax, "Raw capacitance Δ map", "X channel", "Y channel")
        self._style_axis(
            self.ppg_ax,
            "High-pass camera PPG",
            "Elapsed time (s)",
            "Normalised AC",
        )

        empty = np.zeros((ROWS, COLS), dtype=float)
        self.cap_image = self.cap_ax.imshow(
            empty,
            cmap=opm.build_rwgb_colormap(),
            vmin=-1,
            vmax=1,
            origin="upper",
            interpolation="nearest",
            aspect="auto",
        )
        self.cap_colorbar = figure.colorbar(
            self.cap_image, ax=self.cap_ax, fraction=0.035, pad=0.02
        )
        self.cap_colorbar.set_label("Δ vs baseline", color=MUTED, fontsize=8)
        (self.ppg_line,) = self.ppg_ax.plot(
            [], [], color=opm.PPG_COLOR, lw=1.7, label="Camera PPG (high-pass)"
        )

        self.canvas = FigureCanvasTkAgg(figure, master=self.root)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.root.bind("<r>", self._on_hotkey_toggle_recording)
        self.root.bind("<R>", self._on_hotkey_toggle_recording)
        self.root.bind("<q>", self._on_hotkey_close)
        self.root.bind("<Q>", self._on_hotkey_close)

    def _typing_in_entry(self) -> bool:
        focused = self.root.focus_get()
        return isinstance(focused, (tk.Entry, tk.Text))

    def _on_hotkey_toggle_recording(self, _event=None) -> str | None:
        if self._typing_in_entry():
            return None
        self.toggle_recording()
        return "break"

    def _on_hotkey_close(self, _event=None) -> str | None:
        if self._typing_in_entry():
            return None
        self.close()
        return "break"

    @staticmethod
    def _style_axis(axis, title: str, xlabel: str, ylabel: str) -> None:
        axis.set_facecolor(PANEL)
        axis.set_title(title, color=TEXT, fontsize=11, fontweight="bold")
        axis.set_xlabel(xlabel, color=MUTED, fontsize=9)
        axis.set_ylabel(ylabel, color=MUTED, fontsize=9)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.grid(True, alpha=0.18)

    def _selected(self) -> dict[str, bool]:
        return {
            "capacitance": bool(self.cap_enabled.get()),
            "camera_ppg": bool(self.camera_enabled.get()),
            "thermal": bool(self.thermal_enabled.get()),
        }

    def toggle_streaming(self) -> None:
        if self.transitioning or self.recording:
            return
        if self.streaming:
            self.stop_streaming()
        else:
            self.start_streaming()

    def toggle_recording(self) -> None:
        if self.transitioning:
            return
        if self.recording:
            self.stop_recording()
        else:
            self.start_recording()

    def _reset_stream_runtime(self, *, preserve_baseline: bool = False) -> None:
        preserved_baseline: list[tuple[float, float]] = []
        if preserve_baseline:
            with self.state_lock:
                previous = list(self.shell_baseline_points)
            if previous:
                record_start_offset = previous[-1][0]
                preserved_baseline = [
                    (t_s - record_start_offset, temp_c)
                    for t_s, temp_c in previous
                ]
        self.worker_errors = []
        self.threads = []
        self.modality_threads = {}
        self.modality_events = {}
        self.modality_counts = defaultdict(int)
        self.modality_segments = []
        self.modality_segment_states = {}
        self.recording_start_offset_s = None
        self.thermal_samples = 0
        self.last_cap_frame = 0
        self.last_ppg_samples = 0
        self.cap_tailer = None
        self.ppg_tailer = None
        self.camera_control = None
        self.thermal_traces.clear()
        self.thermal_types.clear()
        with self.state_lock:
            self.shell_baseline_points.clear()
            self.shell_baseline_points.extend(preserved_baseline)
            self.ntc_latest.clear()
            self.ntc_arduino_elapsed_s = None
        if not preserve_baseline:
            self.baseline_ready = False
        for var in self.ntc_value_vars.values():
            var.set("— °C")
        self._clear_artists()

    def start_streaming(self) -> None:
        selected = self._selected()
        if not any(selected.values()):
            messagebox.showinfo(
                "No traces selected",
                "Select at least one trace before starting the preview stream.",
            )
            return
        try:
            adb_exe = find_adb(self.args.adb)
            serial = resolve_adb_serial(adb_exe, self.args.serial or None)
            self.adb = Adb(adb_exe, serial)
            self.adb_serial = serial or self.adb.run("get-serialno").strip() or None
            self.preview_tempdir = tempfile.TemporaryDirectory(
                prefix="oneplus_multimodal_preview_"
            )
            self.output_root = Path(self.preview_tempdir.name)
            self.session_t0 = time.monotonic()
            self.device_anchor = camera.get_device_epoch_anchor(self.adb)
            try:
                self.device_info = opm.device_properties(self.adb)
            except Exception as exc:
                self.device_info = {"error": str(exc)}
            self.cap_settings = self._cap_settings(selected["camera_ppg"])
        except Exception as exc:
            self._cleanup_preview()
            messagebox.showerror("Could not start streaming", str(exc))
            return

        self._reset_stream_runtime()
        self.last_baseline_metrics = None
        self.session_dir = None
        self.label_panel = None
        self.activity_labels = []
        self.streaming = True
        self.stream_button.configure(text="■  Stop Streaming", bg=RED)
        self.record_button.configure(state="normal", bg=BLUE)
        self.elapsed_var.set("00:00.0")
        for name, enabled in selected.items():
            if enabled:
                self._start_modality(name)
        self._update_streaming_status()

    def stop_streaming(self) -> None:
        if not self.streaming or self.recording or self.transitioning:
            return
        self.transitioning = True
        self.streaming = False
        for event in self.modality_events.values():
            event.set()
        for check in self.checkbuttons.values():
            check.configure(state="disabled")
        self.stream_button.configure(state="disabled", text="Stopping…", bg=MUTED)
        self.record_button.configure(state="disabled", bg=MUTED)
        self.status_var.set("Stopping preview streams…")
        threading.Thread(target=self._finish_preview_stop, daemon=True).start()

    def _finish_preview_stop(self) -> None:
        for thread in self.threads:
            thread.join(timeout=15.0)
        self.root.after(0, self._preview_stopped)

    def _preview_stopped(self) -> None:
        self._cleanup_preview()
        self.transitioning = False
        for check in self.checkbuttons.values():
            check.configure(state="normal")
        self.stream_button.configure(
            state="normal", text="▶  Start Streaming", bg=BLUE
        )
        self.record_button.configure(
            state="disabled", text="●  Start Recording", bg=MUTED
        )
        self.elapsed_var.set("00:00.0")
        self.baseline_ready = False
        self.baseline_var.set(
            "BASELINE  ·  Start streaming to evaluate shell temperature"
        )
        self.baseline_label.configure(bg=PANEL, fg=MUTED)
        self.status_var.set("Preview stopped. Select traces, then start streaming.")
        self._sync_calibrate_button()
        if self.closing:
            self._destroy()

    def _cleanup_preview(self) -> None:
        if self.preview_tempdir is not None:
            try:
                self.preview_tempdir.cleanup()
            except OSError:
                pass
        self.preview_tempdir = None
        if not self.recording:
            self.output_root = None

    def start_recording(self) -> None:
        if not self.streaming:
            messagebox.showinfo(
                "Start streaming first",
                "Start the selected preview streams and check the baseline before recording.",
            )
            return
        if self.thermal_enabled.get() and not self.baseline_ready:
            if not messagebox.askyesno(
                "Baseline is not ready",
                "The rolling shell baseline has not passed the slope check. "
                "Start recording anyway?",
            ):
                return
        elif not self.thermal_enabled.get():
            if not messagebox.askyesno(
                "Thermal baseline unavailable",
                "Thermal streaming is not selected, so the baseline cannot be checked. "
                "Start recording anyway?",
            ):
                return

        self._begin_recording()

    def _begin_recording(self) -> None:
        selected = self._selected()
        recording_started = time.monotonic()
        self.recording_start_offset_s = max(
            0.0, recording_started - self.session_t0
        )
        try:
            assert self.adb is not None
            assert self.output_root is not None
            self.session_dir = make_session_dir(self.name_var.get())
            recording_device_anchor = (
                None
                if self.device_anchor is None
                else self.device_anchor
                + int(round(self.recording_start_offset_s * 1000.0))
            )
            self._write_initial_metadata(
                selected, self.cap_settings, recording_device_anchor
            )
        except Exception as exc:
            self.recording_start_offset_s = None
            self.session_dir = None
            for check in self.checkbuttons.values():
                check.configure(state="normal")
            self.stream_button.configure(
                state="normal", text="■  Stop Streaming", bg=RED
            )
            self.record_button.configure(
                state="normal", text="●  Start Recording", bg=BLUE
            )
            messagebox.showerror("Could not start recording", str(exc))
            return

        assert self.session_dir is not None
        assert self.adb is not None
        self.label_panel = opm.ActivityLabelPanel(self.session_dir)
        self.activity_labels = []

        for name in self._active_modalities():
            segment = self.modality_segment_states.get(name)
            if segment is not None:
                segment["started_s"] = 0.0
                if segment not in self.modality_segments:
                    self.modality_segments.append(segment)

        self.recording = True
        self.transitioning = False
        self.name_entry.configure(state="disabled")
        self.label_entry.configure(state="normal")
        self.label_button.configure(state="normal")
        self.recent_label_var.set("No labels yet.")
        self.record_button.configure(
            state="normal", text="■  Stop Recording", bg=RED
        )
        self.stream_button.configure(state="disabled", text="●  Streaming", bg=GREEN)
        self.baseline_var.set("BASELINE  ·  Recording started")
        self.baseline_label.configure(bg=PANEL, fg=GREEN)
        for check in self.checkbuttons.values():
            check.configure(state="normal")
        self._update_streaming_status()

    def _on_modality_toggle(self, name: str) -> None:
        """Apply checkbox changes immediately while previewing or recording."""
        if not self.streaming or self.transitioning:
            return
        enabled = self._selected()[name]
        if name == "thermal":
            with self.state_lock:
                self.shell_baseline_points.clear()
            self.baseline_ready = False
            self.last_baseline_metrics = None
        if enabled:
            self._start_modality(name)
        else:
            self._stop_modality(name)

    def _segment_output_dir(self, name: str, segment_number: int) -> Path:
        assert self.output_root is not None
        if segment_number == 1:
            return self.output_root
        output_dir = (
            self.output_root / "segments" / f"{name}_{segment_number:02d}"
        )
        output_dir.mkdir(parents=True, exist_ok=False)
        return output_dir

    def _recording_elapsed(self, monotonic_now: float | None = None) -> float:
        now = time.monotonic() if monotonic_now is None else monotonic_now
        elapsed = now - self.session_t0
        if self.recording_start_offset_s is not None:
            elapsed -= self.recording_start_offset_s
        return max(0.0, elapsed)

    def _start_modality(self, name: str) -> None:
        if not self.streaming:
            return
        current = self.modality_threads.get(name)
        if current is not None and current.is_alive():
            return
        assert self.adb is not None
        assert self.cap_settings is not None

        self.modality_counts[name] += 1
        segment_number = self.modality_counts[name]
        output_dir = self._segment_output_dir(name, segment_number)
        stop_event = threading.Event()
        self.modality_events[name] = stop_event
        segment = {
            "modality": name,
            "segment": segment_number,
            "started_s": self._recording_elapsed(),
            "stopped_s": None,
            "output_dir": str(output_dir.relative_to(self.output_root)),
        }
        if self.recording:
            self.modality_segments.append(segment)

        if name == "capacitance":
            self.cap_tailer = opm.CapHeatmapTailer(
                output_dir / opm.CAP_CSV_NAME, self.args.invert_cap
            )
            target = (
                opm.record_capacitance,
                (
                    self.adb,
                    output_dir,
                    self.cap_settings,
                    stop_event,
                    self.session_t0,
                    self.device_anchor,
                ),
                {},
            )
        elif name == "camera_ppg":
            self.ppg_line.set_data([], [])
            self.ppg_tailer = opm.PpgLogTailer(output_dir / camera.PPG_CSV_NAME)
            self.camera_control = camera.CameraStreamControl()
            target = (
                camera.record_ppg_camera,
                (output_dir, stop_event, self.session_t0, self.adb),
                {
                    "host_port": self.args.camera_port,
                    "device_port": self.args.camera_port,
                    "roi": self.args.camera_roi,
                    "device_epoch_anchor_ms": self.device_anchor,
                    "screen_off": self.args.camera_screen_off,
                    "stream_control": self.camera_control,
                },
            )
        elif name == "thermal":
            target = (
                self._record_thermal,
                (stop_event, output_dir),
                {},
            )
        else:
            raise ValueError(f"Unknown modality: {name}")

        thread = self._spawn_modality(
            name, segment, target[0], *target[1], **target[2]
        )
        self.modality_threads[name] = thread
        self.modality_segment_states[name] = segment
        self._update_streaming_status()

    def _stop_modality(self, name: str) -> None:
        event = self.modality_events.get(name)
        thread = self.modality_threads.get(name)
        if event is None or thread is None or not thread.is_alive():
            self._update_streaming_status()
            return
        event.set()
        check = self.checkbuttons[name]
        check.configure(state="disabled")
        self.status_var.set(f"Stopping {name}…")

        def wait_for_stop() -> None:
            thread.join(timeout=15.0)
            self.root.after(0, self._modality_stopped, name)

        threading.Thread(target=wait_for_stop, daemon=True).start()

    def _modality_stopped(self, name: str) -> None:
        if name == "camera_ppg":
            self.camera_control = None
        if self.streaming and not self.transitioning:
            self.checkbuttons[name].configure(state="normal")
        self._update_streaming_status()

    def _update_streaming_status(self) -> None:
        self._sync_calibrate_button()
        if not self.streaming:
            return
        active = self._active_modalities()
        active_text = ", ".join(active) if active else "no active modalities"
        if self.recording:
            self.status_var.set(
                f"Recording: {active_text} → {self.session_dir}"
            )
        else:
            self.status_var.set(
                f"Preview streaming (not recording): {active_text}"
            )

    def _sync_calibrate_button(self) -> None:
        camera_live = self.streaming and "camera_ppg" in self._active_modalities()
        self.calibrate_button.configure(
            state="normal" if camera_live else "disabled"
        )

    def _calibrate_camera_ae(self) -> None:
        control = self.camera_control
        if control is None or "camera_ppg" not in self._active_modalities():
            self.status_var.set(
                "Camera PPG not streaming — enable Camera PPG, then Calibrate AE."
            )
            return
        if control.request_calibration():
            self.status_var.set(
                "Requested camera AE calibration — keep finger on the front camera."
            )
        else:
            self.status_var.set(
                "Camera stream not ready — wait for frames, then try Calibrate AE again."
            )

    def _active_modalities(self) -> list[str]:
        return [
            name
            for name, thread in self.modality_threads.items()
            if thread.is_alive() and not self.modality_events[name].is_set()
        ]

    def _add_activity_label(self) -> None:
        if not self.recording or self.label_panel is None:
            return
        label = self.label_entry.get().strip()
        if not label:
            return
        elapsed = self._recording_elapsed()
        active = self._active_modalities()
        self.label_panel.add(elapsed, label)
        self.activity_labels.append(
            {
                "timestamp_ms": int(time.time() * 1000),
                "elapsed_s": elapsed,
                "label": label,
                "active_modalities": active,
            }
        )
        # Save immediately so labels survive an interrupted session.
        self.label_panel.save()
        self.label_entry.delete(0, "end")
        active_text = ", ".join(active) if active else "no modalities"
        self.recent_label_var.set(
            f"t={elapsed:.1f}s  “{label}”  ({active_text})"
        )
        for axis in (self.thermal_ax, self.ppg_ax):
            self.label_artists.append(
                axis.axvline(
                    elapsed + (self.recording_start_offset_s or 0.0),
                    color="#777777",
                    linewidth=0.9,
                    linestyle=":",
                    alpha=0.8,
                    zorder=20,
                )
            )
        self.label_artists.append(
            self.thermal_ax.text(
                elapsed,
                0.98,
                f" {label}",
                transform=self.thermal_ax.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha="right",
                fontsize=7,
                color=MUTED,
                clip_on=True,
            )
        )
        self.canvas.draw_idle()

    def _cap_settings(self, camera_enabled: bool) -> opm.Settings:
        return opm.Settings(
            adb=self.args.adb,
            serial=self.args.serial,
            name=self.name_var.get(),
            rate=self.args.cap_rate,
            source=self.args.cap_source,
            read_mode=self.args.cap_read_mode,
            touch_safe_sleep_ms=opm.TOUCH_SAFE_SLEEP_MS,
            baseline_frames=self.args.cap_baseline_frames,
            run_viewer=False,
            view_invert_delta=self.args.invert_cap,
            view_color_max=None,
            view_refresh_ms=UI_REFRESH_MS,
            ppg_enabled=camera_enabled,
            ppg_port="camera",
            ppg_baud=0,
            ppg_auto_kill_port_owner=False,
            finger_detect_delay_s=opm.FINGER_DETECT_DELAY_S,
            finger_patch_size=opm.FINGER_PATCH_SIZE,
            enable_pixel_stream=False,
            finger_patch_auto_detect_enabled=False,
            contact_detect_enabled=False,
            contact_delta_threshold=opm.CONTACT_DELTA_THRESHOLD,
            contact_z_threshold=opm.CONTACT_Z_THRESHOLD,
            contact_min_blob_size=opm.CONTACT_MIN_BLOB_SIZE,
            contact_log_metrics=False,
        )

    def _spawn_modality(
        self, name: str, segment: dict[str, object], target, *args, **kwargs
    ) -> threading.Thread:
        def guarded() -> None:
            try:
                target(*args, **kwargs)
            except Exception as exc:
                with self.state_lock:
                    self.worker_errors.append(f"{name}: {exc}")
            finally:
                segment["stopped_s"] = self._recording_elapsed()

        thread = threading.Thread(target=guarded, name=name, daemon=True)
        thread.start()
        self.threads.append(thread)
        return thread

    def _record_thermal(
        self, stop_event: threading.Event, output_dir: Path
    ) -> None:
        csv_path = output_dir / THERMAL_CSV_NAME
        writer_lock = threading.Lock()
        segment_samples = 0

        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=THERMAL_FIELDS)
            writer.writeheader()
            handle.flush()

            def write_sample(
                *,
                source: str,
                zone: str,
                type_name: str,
                temp_c: float,
                temp_mc: int | str,
                arduino_elapsed_s: float | None = None,
                raw_adc: float | None = None,
            ) -> None:
                nonlocal segment_samples
                now_mono = time.monotonic()
                elapsed = now_mono - self.session_t0
                row = {
                    "timestamp_ms": int(time.time() * 1000),
                    "t_s": f"{elapsed:.6f}",
                    "source": source,
                    "zone": zone,
                    "type": type_name,
                    "temp_mC": temp_mc,
                    "temp_C": f"{temp_c:.6f}",
                    "arduino_elapsed_s": (
                        "" if arduino_elapsed_s is None else f"{arduino_elapsed_s:.6f}"
                    ),
                    "arduino_raw_adc": "" if raw_adc is None else raw_adc,
                }
                with writer_lock:
                    writer.writerow(row)
                    handle.flush()
                segment_samples += 1
                self._append_thermal(zone, type_name, elapsed, temp_c)

            def on_ntc(
                channel: str,
                temp_c: float,
                arduino_elapsed_s: float | None,
                raw_adc: float | None,
            ) -> None:
                label = NTC_GROUND_TRUTH_LABELS.get(channel, channel)
                write_sample(
                    source="arduino_ntc",
                    zone=f"arduino_thermistor_{channel}",
                    type_name=f"{label} ({channel})",
                    temp_c=temp_c,
                    temp_mc=int(round(temp_c * 1000)),
                    arduino_elapsed_s=arduino_elapsed_s,
                    raw_adc=raw_adc,
                )
                with self.state_lock:
                    self.ntc_latest[channel] = temp_c
                    if arduino_elapsed_s is not None:
                        self.ntc_arduino_elapsed_s = arduino_elapsed_s

            ntc_reader: CapturingNtcReader | None = None
            if not self.args.no_ntc:
                ntc_reader = CapturingNtcReader(
                    self.args.arduino_port,
                    self.args.arduino_baud,
                    not self.args.no_arduino_auto_kill,
                    channels=NTC_GROUND_TRUTH_CHANNELS,
                    sample_callback=on_ntc,
                )
                ntc_reader.start()

            try:
                while not stop_event.is_set():
                    cycle_started = time.monotonic()
                    readings = thermal_base.read_thermal_zones()
                    shell_temperatures: dict[str, float] = {}
                    for reading in readings:
                        if (
                            reading.temp_mc is None
                            or reading.zone in BAD_THERMAL_ZONE_IDS
                            or reading.type_name in BAD_THERMAL_ZONE_TYPES
                        ):
                            continue
                        temp_c = reading.temp_mc / 1000.0
                        if reading.type_name in SHELL_BASELINE_TYPES:
                            shell_temperatures[reading.type_name] = temp_c
                        write_sample(
                            source="tablet_thermal_zone",
                            zone=reading.zone,
                            type_name=reading.type_name,
                            temp_c=temp_c,
                            temp_mc=reading.temp_mc,
                        )
                    if all(
                        type_name in shell_temperatures
                        for type_name in SHELL_BASELINE_TYPES
                    ):
                        shell_mean_c = float(
                            np.mean(
                                [
                                    shell_temperatures[type_name]
                                    for type_name in SHELL_BASELINE_TYPES
                                ]
                            )
                        )
                        shell_elapsed_s = time.monotonic() - self.session_t0
                        with self.state_lock:
                            self.shell_baseline_points.append(
                                (shell_elapsed_s, shell_mean_c)
                            )
                    remaining = self.args.thermal_interval - (
                        time.monotonic() - cycle_started
                    )
                    stop_event.wait(max(0.0, remaining))
            finally:
                if ntc_reader is not None:
                    ntc_reader.stop()
                thermal_base._THERMAL_SHELL.close()

        summary = {
            "enabled": True,
            "csv": THERMAL_CSV_NAME,
            "samples": segment_samples,
            "tablet_zones": True,
            "excluded_tablet_zone_ids": sorted(BAD_THERMAL_ZONE_IDS),
            "excluded_tablet_zone_types": sorted(BAD_THERMAL_ZONE_TYPES),
            "ntc_enabled": not self.args.no_ntc,
            "ntc_channels": list(NTC_GROUND_TRUTH_CHANNELS),
            "ntc_labels": [
                NTC_GROUND_TRUTH_LABELS[ch] for ch in NTC_GROUND_TRUTH_CHANNELS
            ],
            "arduino_port": self.args.arduino_port or "auto",
            "arduino_baud": self.args.arduino_baud,
            "interval_s": self.args.thermal_interval,
        }
        (output_dir / "thermal_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    def _append_thermal(
        self, zone: str, type_name: str, elapsed: float, temp_c: float
    ) -> None:
        if not np.isfinite(temp_c):
            return
        with self.state_lock:
            if zone not in self.thermal_traces:
                self.thermal_traces[zone] = (
                    deque(maxlen=MAX_THERMAL_POINTS),
                    deque(maxlen=MAX_THERMAL_POINTS),
                )
            xs, ys = self.thermal_traces[zone]
            xs.append(elapsed)
            ys.append(temp_c)
            self.thermal_types[zone] = type_name
            self.thermal_samples += 1

    def stop_recording(self) -> None:
        if not self.recording:
            return
        self.transitioning = True
        self.recording = False
        self.streaming = False
        for event in self.modality_events.values():
            event.set()
        for check in self.checkbuttons.values():
            check.configure(state="disabled")
        self.label_entry.configure(state="disabled")
        self.label_button.configure(state="disabled")
        self.record_button.configure(state="disabled", text="Stopping…", bg=MUTED)
        self.status_var.set("Stopping streams and finalizing summaries…")
        threading.Thread(target=self._finish_stop, daemon=True).start()

    def _finish_stop(self) -> None:
        for thread in self.threads:
            thread.join(timeout=15.0)
        if self.label_panel is not None:
            self.label_panel.save()
        try:
            self._commit_preview_recording()
        except Exception as exc:
            with self.state_lock:
                self.worker_errors.append(f"finalize recording files: {exc}")
        try:
            self._dedup_saved_capacitance()
        except Exception as exc:
            with self.state_lock:
                self.worker_errors.append(f"dedup capacitance frames: {exc}")
        self._finalize_metadata()
        self.root.after(0, self._stopped)

    def _dedup_saved_capacitance(self) -> None:
        """Drop consecutive duplicate capacitance rows after the session is saved."""
        if self.session_dir is None:
            return
        from dedup_capacitance_frames import dedup_session

        for result in dedup_session(self.session_dir):
            if result.dropped:
                print(
                    f"Removed {result.dropped} duplicate capacitance frames "
                    f"({result.frames_in} → {result.frames_out}) in {result.path.name}"
                )

    def _commit_preview_recording(self) -> None:
        """Move continuously streamed files into the session and drop preview rows."""
        assert self.session_dir is not None
        assert self.output_root is not None
        source_root = self.output_root
        if source_root != self.session_dir:
            for source in source_root.iterdir():
                destination = self.session_dir / source.name
                if destination.exists():
                    raise FileExistsError(f"Recording output already exists: {destination}")
                shutil.move(str(source), str(destination))
        self._cleanup_preview()

        offset_s = self.recording_start_offset_s or 0.0
        csv_time_columns = {
            opm.CAP_CSV_NAME: "elapsed_s",
            camera.CAMERA_CSV_NAME: "t_s",
            camera.PPG_CSV_NAME: "t_s",
            THERMAL_CSV_NAME: "t_s",
        }
        for csv_path in self.session_dir.rglob("*.csv"):
            time_column = csv_time_columns.get(csv_path.name)
            if time_column is not None:
                sample_count, first_s, last_s = self._trim_and_rebase_csv(
                    csv_path, time_column, offset_s
                )
                self._update_summary_after_trim(
                    csv_path, sample_count, first_s, last_s, offset_s
                )

    @staticmethod
    def _trim_and_rebase_csv(
        csv_path: Path, time_column: str, offset_s: float
    ) -> tuple[int, float | None, float | None]:
        temporary = csv_path.with_suffix(csv_path.suffix + ".recording.tmp")
        sample_count = 0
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
                if elapsed + 1e-6 < offset_s:
                    continue
                rebased_s = max(0.0, elapsed - offset_s)
                row[time_column] = f"{rebased_s:.6f}"
                writer.writerow(row)
                sample_count += 1
                first_s = rebased_s if first_s is None else min(first_s, rebased_s)
                last_s = rebased_s if last_s is None else max(last_s, rebased_s)
        temporary.replace(csv_path)
        return sample_count, first_s, last_s

    @staticmethod
    def _update_summary_after_trim(
        csv_path: Path,
        sample_count: int,
        first_s: float | None,
        last_s: float | None,
        offset_s: float,
    ) -> None:
        summary_name = {
            opm.CAP_CSV_NAME: "capacitance_summary.json",
            camera.CAMERA_CSV_NAME: "camera_ppg_summary.json",
            THERMAL_CSV_NAME: "thermal_summary.json",
        }.get(csv_path.name)
        if summary_name is None:
            return
        summary_path = csv_path.parent / summary_name
        if not summary_path.is_file():
            return
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        duration_s = (
            max(0.0, last_s - first_s)
            if first_s is not None and last_s is not None
            else 0.0
        )
        if csv_path.name == opm.CAP_CSV_NAME:
            summary["frames"] = sample_count
            summary["matrix_records"] = sample_count
            summary["actual_duration_s"] = duration_s
            summary["achieved_frame_rate_hz"] = (
                sample_count / duration_s if duration_s else 0.0
            )
        elif csv_path.name == camera.CAMERA_CSV_NAME:
            summary["samples"] = sample_count
            summary["actual_duration_s"] = duration_s
            summary["achieved_sample_rate_hz"] = (
                sample_count / duration_s if duration_s else 0.0
            )
            anchor = summary.get("device_epoch_anchor_ms")
            if isinstance(anchor, int):
                summary["device_epoch_anchor_ms"] = anchor + int(
                    round(offset_s * 1000.0)
                )
        else:
            summary["samples"] = sample_count
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    def _stopped(self) -> None:
        self.transitioning = False
        for check in self.checkbuttons.values():
            check.configure(state="normal")
        self.name_entry.configure(state="normal")
        self.stream_button.configure(
            state="normal", text="▶  Start Streaming", bg=BLUE
        )
        self.record_button.configure(
            state="disabled", text="●  Start Recording", bg=MUTED
        )
        self.elapsed_var.set("00:00.0")
        self.baseline_ready = False
        self.baseline_var.set(
            "BASELINE  ·  Start a new preview to evaluate shell temperature"
        )
        self.baseline_label.configure(bg=PANEL, fg=MUTED)
        errors = ""
        with self.state_lock:
            if self.worker_errors:
                errors = " | Errors: " + "; ".join(self.worker_errors)
        self.status_var.set(f"Saved {self.session_dir}{errors}")
        if self.closing:
            self._destroy()

    def _write_initial_metadata(
        self,
        selected: dict[str, bool],
        cap_settings: opm.Settings,
        device_anchor: int | None,
    ) -> None:
        assert self.session_dir is not None
        assert self.adb is not None
        device = dict(
            self.device_info or {"error": "device properties unavailable"}
        )
        device["adb_serial"] = self.adb_serial
        metadata = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "session_name": self.name_var.get(),
            "initially_selected_streams": selected,
            "live_modality_switching": True,
            "shared_host_monotonic_start_s": (
                self.session_t0 + (self.recording_start_offset_s or 0.0)
            ),
            "continuous_preview_stream": True,
            "discarded_preview_duration_s": self.recording_start_offset_s or 0.0,
            "device_epoch_anchor_ms": device_anchor,
            "tablet_id": self.adb_serial,
            "pre_record_baseline_control": {
                "shell_metric": "mean(shell_front, shell_frame, shell_back)",
                "readiness_rule": "full_window_and_abs_slope_only",
                "informational_target_C": self.args.baseline_target,
                "informational_temperature_range_C": [
                    self.args.baseline_min_temp,
                    self.args.baseline_max_temp,
                ],
                "window_s": self.args.baseline_window,
                "max_abs_slope_C_per_min": self.args.baseline_max_slope,
                "informational_max_abs_endpoint_drift_C": (
                    self.args.baseline_max_drift
                ),
                "result_at_record_start": self.last_baseline_metrics,
            },
            "device": device,
            "capacitance": {
                "enabled": selected["capacitance"],
                "source": cap_settings.source,
                "read_mode": cap_settings.read_mode,
                "requested_rate_hz": cap_settings.rate,
                "baseline_frames": cap_settings.baseline_frames,
                "shape": [ROWS, COLS],
                "csv": opm.CAP_CSV_NAME,
            },
            "camera_ppg": {
                "enabled": selected["camera_ppg"],
                "port": self.args.camera_port,
                "roi_fraction": self.args.camera_roi,
                "screen_off": self.args.camera_screen_off,
                "csv": camera.CAMERA_CSV_NAME,
                "legacy_green_csv": camera.PPG_CSV_NAME,
            },
            "live_signal_processing": {
                "camera_ppg_filter": "highpass",
                "camera_ppg_highpass_hz": opm.PPG_HP_CUTOFF_HZ,
                "display_window_s": opm.SIGNAL_WINDOW_S,
            },
            "thermal": {
                "enabled": selected["thermal"],
                "interval_s": self.args.thermal_interval,
                "tablet_zones": True,
                "expected_tablet_zone_count": 51,
                "excluded_zone_ids": sorted(BAD_THERMAL_ZONE_IDS),
                "excluded_zone_types": sorted(BAD_THERMAL_ZONE_TYPES),
                "ntc_enabled": not self.args.no_ntc,
                "ntc_channels": list(NTC_GROUND_TRUTH_CHANNELS),
                "ntc_labels": [
                    NTC_GROUND_TRUTH_LABELS[ch] for ch in NTC_GROUND_TRUTH_CHANNELS
                ],
                "csv": THERMAL_CSV_NAME,
            },
        }
        (self.session_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

    def _finalize_metadata(self) -> None:
        if self.session_dir is None:
            return
        path = self.session_dir / "metadata.json"
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        metadata["stopped_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["duration_seconds"] = self._recording_elapsed()
        metadata["worker_errors"] = list(self.worker_errors)
        metadata["modality_segments"] = list(self.modality_segments)
        metadata["activity_labels"] = list(self.activity_labels)
        summaries = {}
        summary_names = {
            "capacitance": "capacitance_summary.json",
            "camera_ppg": "camera_ppg_summary.json",
            "thermal": "thermal_summary.json",
        }
        for segment in self.modality_segments:
            modality = str(segment["modality"])
            output_dir = self.session_dir / str(segment["output_dir"])
            summary_path = output_dir / summary_names[modality]
            if not summary_path.is_file():
                continue
            try:
                key = f"{modality}_segment_{int(segment['segment']):02d}"
                summaries[key] = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        metadata["summaries"] = summaries
        path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    def _refresh_signal_panel(self) -> None:
        ppg_trace = (
            self.ppg_tailer.traces.get("green")
            if self.ppg_tailer is not None
            else None
        )
        has_ppg = (
            ppg_trace is not None
            and bool(ppg_trace.x)
            and (not self.streaming or self.camera_enabled.get())
        )
        if not has_ppg:
            self.ppg_line.set_data([], [])
            self.ppg_ax.set_title("High-pass camera PPG", color=MUTED)
            return

        latest_t = ppg_trace.x[-1]
        ppg_hr = float("nan")
        result = opm.process_cpg_history(
            ppg_trace.x,
            ppg_trace.y,
            band=None,
            hp_cutoff_hz=opm.PPG_HP_CUTOFF_HZ,
            window_s=opm.SIGNAL_WINDOW_S,
            end_t=latest_t,
            t_min=None,
        )
        if result is not None:
            t_uniform, ac, ppg_hr = result
            self.ppg_line.set_data(t_uniform, ac)
        else:
            self.ppg_line.set_data([], [])

        if self.ppg_line.get_ydata().size:
            y = np.asarray(self.ppg_line.get_ydata(), dtype=float)
            finite = y[np.isfinite(y)]
            if finite.size:
                peak = max(float(np.max(np.abs(finite))), 1e-9)
                self.ppg_ax.set_ylim(-1.15 * peak, 1.15 * peak)
        self.ppg_ax.set_xlim(
            max(0.0, latest_t - opm.SIGNAL_WINDOW_S),
            max(latest_t, 1.0),
        )
        title = "High-pass camera PPG"
        if np.isfinite(ppg_hr):
            title += f" — {ppg_hr:.0f} bpm"
        self.ppg_ax.set_title(title, color=TEXT, fontsize=10, fontweight="bold")

    def _refresh(self) -> None:
        try:
            self._refresh_cap()
            self._refresh_ppg()
            self._refresh_signal_panel()
            self._refresh_thermal()
            self._refresh_ntc_readout()
            self._refresh_baseline()
            if self.streaming:
                elapsed = (
                    self._recording_elapsed()
                    if self.recording
                    else max(0.0, time.monotonic() - self.session_t0)
                )
                minutes, seconds = divmod(elapsed, 60.0)
                self.elapsed_var.set(f"{int(minutes):02d}:{seconds:04.1f}")
            self.canvas.draw_idle()
        finally:
            if not self.closing:
                self.root.after(UI_REFRESH_MS, self._refresh)

    def _refresh_ntc_readout(self) -> None:
        with self.state_lock:
            latest = dict(self.ntc_latest)
        for ch in NTC_GROUND_TRUTH_CHANNELS:
            if ch in latest and np.isfinite(latest[ch]):
                self.ntc_value_vars[ch].set(f"{latest[ch]:5.2f} °C")
            else:
                self.ntc_value_vars[ch].set("— °C")

    def _refresh_baseline(self) -> None:
        if not self.streaming:
            self.baseline_ready = False
            return
        if not self.thermal_enabled.get():
            self.baseline_ready = False
            self.last_baseline_metrics = None
            self.baseline_var.set(
                "BASELINE UNAVAILABLE  ·  enable Thermal + NTC1–4"
            )
            self.baseline_label.configure(bg=PANEL, fg=RED)
            if not self.recording:
                self.record_button.configure(bg=BLUE)
            return
        with self.state_lock:
            points = list(self.shell_baseline_points)
        metrics = baseline_metrics(
            points,
            window_s=self.args.baseline_window,
            min_c=self.args.baseline_min_temp,
            max_c=self.args.baseline_max_temp,
            max_slope_c_per_min=self.args.baseline_max_slope,
            max_drift_c=self.args.baseline_max_drift,
        )
        self.last_baseline_metrics = metrics
        if metrics is None:
            self.baseline_ready = False
            self.baseline_var.set(
                "THERMAL LIVE  ·  waiting for shell_front/frame/back samples"
                if self.recording
                else "BASELINE WAIT  ·  waiting for shell_front/frame/back samples"
            )
            self.baseline_label.configure(bg=PANEL, fg=MUTED)
            if not self.recording:
                self.record_button.configure(bg=BLUE)
            return

        covered_s = float(metrics["covered_s"])
        current_c = float(metrics["current_c"])
        average_c = float(metrics["average_c"])
        slope = float(metrics["slope_c_per_min"])
        drift = float(metrics["drift_c"])
        self.baseline_ready = bool(metrics["ready"])
        if self.recording:
            if covered_s < self.args.baseline_window - 2.0:
                prefix = (
                    "RECORDING THERMAL COLLECTING "
                    f"{min(100.0, covered_s / self.args.baseline_window * 100.0):.0f}%"
                )
                color = MUTED
            else:
                prefix = (
                    "RECORDING THERMAL STABLE"
                    if self.baseline_ready
                    else "RECORDING THERMAL DRIFT"
                )
                color = GREEN if self.baseline_ready else RED
        elif self.baseline_ready:
            prefix = "BASELINE READY"
            color = GREEN
            self.record_button.configure(bg=GREEN)
        elif covered_s < self.args.baseline_window - 2.0:
            prefix = (
                f"BASELINE WAIT {min(100.0, covered_s / self.args.baseline_window * 100.0):.0f}%"
            )
            color = MUTED
            self.record_button.configure(bg=BLUE)
        else:
            prefix = "BASELINE NOT READY (slope)"
            color = RED
            self.record_button.configure(bg=BLUE)
        self.baseline_var.set(
            f"{prefix}  ·  current {current_c:.2f} °C  ·  "
            f"{self.args.baseline_window:.0f}s mean {average_c:.2f} °C  ·  "
            f"slope {slope:+.3f} °C/min  ·  drift {drift:+.3f} °C  ·  "
            f"ready when |slope| ≤ {self.args.baseline_max_slope:.2f} °C/min"
        )
        self.baseline_label.configure(bg=PANEL, fg=color)

    def _refresh_cap(self) -> None:
        if self.streaming and not self.cap_enabled.get():
            self.cap_ax.set_title("Raw capacitance Δ map — paused", color=MUTED)
            return
        if self.cap_tailer is None:
            self.cap_ax.set_title("Raw capacitance Δ map — disabled", color=MUTED)
            return
        new_frames = self.cap_tailer.poll_completed_frames()
        if not new_frames:
            return
        grid, frame_count, _elapsed_s = new_frames[-1]
        finite = np.abs(grid[np.isfinite(grid)])
        limit = float(np.percentile(finite, 99)) if finite.size else 1.0
        limit = max(1.0, limit)
        self.cap_image.set_data(grid)
        self.cap_image.set_clim(-limit, limit)
        self.last_cap_frame = frame_count
        self.cap_ax.set_title(
            f"Raw capacitance Δ map — frame {frame_count}", color=TEXT
        )

    def _refresh_ppg(self) -> None:
        if self.ppg_tailer is None:
            self.ppg_line.set_data([], [])
            return
        if self.streaming and not self.camera_enabled.get():
            return
        self.ppg_tailer.poll()
        trace = self.ppg_tailer.traces.get("green")
        if trace is None or not trace.x:
            return
        self.last_ppg_samples = len(trace.x)

    def _refresh_thermal(self) -> None:
        if not self.thermal_enabled.get():
            state = "paused" if self.streaming else "disabled"
            self.thermal_ax.set_title(
                f"Thermal zones + NTC1–4 — {state}", color=MUTED
            )
            return
        with self.state_lock:
            snapshot = {
                zone: (list(points[0]), list(points[1]))
                for zone, points in self.thermal_traces.items()
            }
            types = dict(self.thermal_types)
        if not snapshot:
            return

        for zone, (xs, ys) in snapshot.items():
            if zone not in self.thermal_lines:
                label = types.get(zone, zone)
                color = family_color(zone, label)
                if zone.startswith("arduino_thermistor_"):
                    line, = self.thermal_ax.plot(
                        [], [], lw=2.5, color=color, label=label, zorder=10
                    )
                else:
                    line, = self.thermal_ax.plot(
                        [], [], lw=0.9, alpha=0.65, color=color
                    )
                self.thermal_lines[zone] = line
            self.thermal_lines[zone].set_data(xs, ys)

        latest = max(xs[-1] for xs, _ys in snapshot.values() if xs)
        self.thermal_ax.set_xlim(max(0.0, latest - PLOT_WINDOW_S), max(10.0, latest))
        visible_values = [
            value
            for xs, ys in snapshot.values()
            for x, value in zip(xs, ys)
            if x >= latest - PLOT_WINDOW_S and thermal_base.is_plausible_temp_c(value)
        ]
        if visible_values:
            low, high = min(visible_values), max(visible_values)
            pad = max(0.5, 0.08 * max(high - low, 1.0))
            self.thermal_ax.set_ylim(low - pad, high + pad)
        tablet_count = sum(
            not zone.startswith("arduino_thermistor_") for zone in snapshot
        )
        ntc_count = len(snapshot) - tablet_count
        ntc_note = f" + {ntc_count} NTC" if ntc_count else ""
        self.thermal_ax.set_title(
            f"Thermal zones — {tablet_count} tablet{ntc_note}", color=TEXT
        )
        if any(zone.startswith("arduino_thermistor_") for zone in snapshot):
            self.thermal_ax.legend(loc="upper left", fontsize=8)

    def _clear_artists(self) -> None:
        for line in self.thermal_lines.values():
            line.remove()
        self.thermal_lines.clear()
        for artist in self.label_artists:
            try:
                artist.remove()
            except ValueError:
                pass
        self.label_artists.clear()
        self.ppg_line.set_data([], [])
        self.cap_image.set_data(np.zeros((ROWS, COLS), dtype=float))
        self.cap_image.set_clim(-1, 1)

    def close(self) -> None:
        self.closing = True
        if self.recording:
            self.stop_recording()
        elif self.streaming:
            self.stop_streaming()
        elif self.transitioning:
            return
        else:
            self._destroy()

    def _destroy(self) -> None:
        try:
            thermal_base._THERMAL_SHELL.close()
        except Exception:
            pass
        self.root.destroy()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="multimodal", help="session name")
    parser.add_argument("--adb", default="", help="adb executable (default: PATH)")
    parser.add_argument("--serial", default="", help="adb device serial")
    parser.add_argument(
        "--geometry",
        default="1800x1050",
        help="initial UI size (default: 1800x1050)",
    )
    parser.add_argument(
        "--cap-source",
        choices=sorted(MATRIX_SOURCES),
        default=DEFAULT_MATRIX_SOURCE,
        help=f"capacitance source (default: {DEFAULT_MATRIX_SOURCE})",
    )
    parser.add_argument(
        "--cap-rate",
        type=float,
        default=opm.SAMPLE_RATE_HZ,
        help=f"target cap rate, 0=uncapped (default: {opm.SAMPLE_RATE_HZ:g})",
    )
    parser.add_argument(
        "--cap-read-mode",
        choices=("stream", "poll"),
        default=opm.READ_MODE,
        help=f"cap acquisition mode (default: {opm.READ_MODE})",
    )
    parser.add_argument(
        "--cap-baseline-frames",
        type=int,
        default=opm.BASELINE_FRAMES,
        help=f"cap baseline frames (default: {opm.BASELINE_FRAMES})",
    )
    parser.add_argument(
        "--invert-cap", action="store_true", help="invert displayed cap delta only"
    )
    parser.add_argument(
        "--camera-port",
        type=int,
        default=camera.CAMERA_PORT,
        help=f"camera TCP port (default: {camera.CAMERA_PORT})",
    )
    parser.add_argument(
        "--camera-roi",
        type=float,
        default=camera.CAMERA_ROI,
        help=f"center camera ROI fraction (default: {camera.CAMERA_ROI})",
    )
    parser.add_argument(
        "--camera-screen-off",
        action="store_true",
        help="use the screen-off camera foreground service",
    )
    parser.add_argument(
        "--thermal-interval",
        type=float,
        default=1.0,
        help="tablet thermal polling interval in seconds (default: 1)",
    )
    parser.add_argument(
        "--baseline-target",
        type=float,
        default=BASELINE_TARGET_C,
        help=f"nominal pre-record shell target in °C (default: {BASELINE_TARGET_C})",
    )
    parser.add_argument(
        "--baseline-min-temp",
        type=float,
        default=BASELINE_MIN_C,
        help=f"informational lower shell target in °C (default: {BASELINE_MIN_C})",
    )
    parser.add_argument(
        "--baseline-max-temp",
        type=float,
        default=BASELINE_MAX_C,
        help=f"informational upper shell target in °C (default: {BASELINE_MAX_C})",
    )
    parser.add_argument(
        "--baseline-window",
        type=float,
        default=BASELINE_WINDOW_S,
        help=f"rolling baseline window in seconds (default: {BASELINE_WINDOW_S:g})",
    )
    parser.add_argument(
        "--baseline-max-slope",
        type=float,
        default=BASELINE_MAX_SLOPE_C_PER_MIN,
        help=(
            "maximum absolute ready-state shell slope in °C/min "
            f"(default: {BASELINE_MAX_SLOPE_C_PER_MIN})"
        ),
    )
    parser.add_argument(
        "--baseline-max-drift",
        type=float,
        default=BASELINE_MAX_DRIFT_C,
        help=(
            "informational endpoint-drift threshold in °C "
            f"(default: {BASELINE_MAX_DRIFT_C})"
        ),
    )
    parser.add_argument(
        "--no-ntc",
        action="store_true",
        help="omit Arduino NTC1–NTC4 ground-truth thermistors",
    )
    parser.add_argument(
        "--arduino-port",
        default=thermal_ntc.ARDUINO_PORT,
        help="NTC Arduino serial port (default: auto)",
    )
    parser.add_argument(
        "--arduino-baud",
        type=int,
        default=thermal_ntc.NTC_BAUD,
        help=f"NTC Arduino baud (default: {thermal_ntc.NTC_BAUD})",
    )
    parser.add_argument(
        "--no-arduino-auto-kill",
        action="store_true",
        help="do not free a busy NTC serial port automatically",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.cap_rate < 0:
        raise SystemExit("--cap-rate must be >= 0")
    if args.cap_baseline_frames < 1:
        raise SystemExit("--cap-baseline-frames must be >= 1")
    if not 0.05 <= args.camera_roi <= 1.0:
        raise SystemExit("--camera-roi must be between 0.05 and 1.0")
    if args.thermal_interval <= 0:
        raise SystemExit("--thermal-interval must be > 0")
    if args.baseline_min_temp >= args.baseline_max_temp:
        raise SystemExit("--baseline-min-temp must be below --baseline-max-temp")
    if not args.baseline_min_temp <= args.baseline_target <= args.baseline_max_temp:
        raise SystemExit(
            "--baseline-target must be within the baseline temperature range"
        )
    if args.baseline_window < 30:
        raise SystemExit("--baseline-window must be >= 30 seconds")
    if args.baseline_max_slope <= 0:
        raise SystemExit("--baseline-max-slope must be > 0")
    if args.baseline_max_drift <= 0:
        raise SystemExit("--baseline-max-drift must be > 0")


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    root = tk.Tk()
    MultimodalMonitor(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
