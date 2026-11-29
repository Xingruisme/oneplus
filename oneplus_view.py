#!/usr/bin/env python3
"""Interactive CPG viewer for OnePlus Pad region recordings.

Loads the crop window from ``regions.npz`` + ``capacitance.csv``,
shows bandpassed capacitance (selectable extraction strategy) and a live-updating PSD
when you pan/zoom the time axis. A time slider updates a side-panel region
delta heatmap. Overlays ``ppg_green.csv`` when present.

Keyboard shortcuts:
  Up/Down   previous / next session in the sidebar list
  [ / ]     previous / next saved region
  g / b / u mark current region good / bad / unlabeled
  1 / 2     add good periods / subtract from good (drag; right-click removes a good span)
  x         clear this region's good period marks
            All good / Subtract all mark or clear the whole trace.
            Saved marks reload from quality_periods.json when you reopen a region.
  m         toggle motion editing (drag on a time trace to add; right-click to remove)
  h         help

The session sidebar groups recordings under expandable ``cap-log`` and
``user-study`` directory rows, plus OnePlus 8 Pro and Pixel 4 session
folders when those trees contain viewable recordings.

Layout (single window):
  Row 1 — region delta heatmap + full-sensor context heatmap + cap-strategy dropdown
          (left-click a heatmap pixel to inspect; right-click the selected pixel to clear)
  Row 2 — bandpassed capacitance time series
  Row 3 — bandpassed MAX30101 and camera-red PPG time series (when available)
  Row 4 — sliding-window quality score (same 0–100 number as ``recording_quality``)
  Row 5 — PSD (full recording by default; optional fixed window via ``--psd-window-s``)

All-fingers mode (``--all-fingers`` or the sidebar checkbox; off by default):
  shows every non-thumb finger CPG + score bar at once, shared time axis,
  camera + MAX30101 PPG underneath, one overlapped FFT of those fingers, and
  every saved contact mask + crop box on the full-sensor heatmap. Thumb stays
  in the region sidebar and on the heatmap, but not as a trace.

Region loading matches ``measure_oneplus.py``: a human-saved ``regions.npz``
is used as-is; a recording-end autosave is ignored and re-detected on the
whole-recording mean |Δ| footprint, then written back so both tools stay in
sync.

Usage:
    python3 oneplus_view.py
    python3 oneplus_view.py data_oneplus/cap_log/session_5finger_0706_1
    python3 oneplus_view.py --session data_oneplus/cap_log/session_moving_ppg_3 --region 1
    python3 oneplus_view.py --path user-study --name ashee-1
    python3 oneplus_view.py data_oneplus/cap_log/session_moving_ppg_2 --psd-window-s 60
    python3 oneplus_view.py --score-window-s 45
    python3 oneplus_view.py --path user-study --name yooni-4 --all-fingers

    python3 oneplus_view.py --path user-study --name leah-1
    python3 oneplus_view.py device-phone-pixel4/data_pixel4/user-study/siqi-1
    python3 oneplus_view.py device-phone-oneplus8pro/data/user-study/siqi-1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tkinter import ttk

import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, CheckButtons, Slider, SpanSelector, TextBox

from activity_labels import (
    draw_label_markers,
    labels_path_for_session,
    load_activity_labels,
    resolve_labels_path,
    save_activity_labels,
    sync_metadata_labels,
)
from region_quality_labels import (
    QUALITY_BAD,
    QUALITY_GOOD,
    load_region_quality_labels,
    quality_display,
    region_quality_path_for_session,
    save_region_quality_labels,
    set_region_quality,
    sync_metadata_region_quality,
)
from recording_quality import (
    analyze_recording,
    combine_strategy_pixels,
    detect_motion_mask,
    matched_pixel_trace,
    motion_intervals,
    pixel_pulse_correlations,
    pulse_psd,
    score_trace,
)
from quality_periods import (
    add_quality_period,
    copy_quality_periods_to_regions,
    load_all_region_quality_periods,
    remove_quality_period_at,
    save_region_quality_periods,
)
from motion_periods import (
    clear_manual_periods,
    intervals_to_mask,
    load_region_periods,
    motion_periods_path,
    normalize_intervals,
    save_automatic_periods,
    save_manual_periods,
)
from oneplus_capacitance import REPO_ROOT, build_rwgb_colormap, cap_delta_normlims
from region_stats import constructive_pixel_mean
from ppg_sources import (
    CAMERA_LABEL,
    MAX30101_LABEL,
    available_ppg_sources,
    live_scoring_ppg_source,
    ppg_value_column,
    reference_ppg_filename,
)
from oneplus_strategies import (
    BP_HIGH,
    BP_LOW,
    CAP_FILENAME,
    DEFAULT_DATA_DIR,
    HR_HIGH,
    HR_LOW,
    MAX_VISIBLE_REGIONS,
    MAX_VISIBLE_SESSIONS,
    RESAMPLE_HZ,
    SESSIONS,
    build_strategies,
    butter_bandpass,
    event_in_axes,
    event_ydata,
    find_viewable_sessions,
    hit_list_row,
    hit_region_row,
    load_aligned_region,
    load_full_frame_deltas,
    natural_sort_key,
    region_count,
    region_kind,
    region_label,
    regions_npz_path,
    register_sidebar_axis,
)
from regions_io import ensure_measure_regions, load_saved_regions

DEFAULT_CAP_STRATEGY = f"Top-4 {MAX30101_LABEL}-corr mean"
CAMERA_CAP_STRATEGY = f"Top-4 {CAMERA_LABEL}-corr mean"
AUTOCORR_CAP_STRATEGY = "Top-4 CPG-autocorr mean"
HR_LO_BPM = 30
HR_HI_BPM = 180
C_CAP = "#2196F3"
C_PPG = "#4CAF50"
C_CAMERA_PPG = "#FF9800"
C_PIXEL = "#E91E63"
C_QUALITY_GOOD = "#2E7D32"
C_QUALITY_BAD = "#455A64"
SCORE_WINDOW_S = 30.0
SCORE_STEP_S = 1.0
GOOD_SCORE = 70.0

SESSION_IDS = {idx: path for idx, path in enumerate(SESSIONS.values(), start=2)}


def print_help() -> None:
    print(
        """
OnePlus Pad CPG viewer
  Up/Down     previous / next session
  [ / ]       previous / next saved region
  h           help
  Click cap-log / user-study / oneplus8pro / pixel4 rows to expand or collapse each folder
  Click a session or region in the left sidebar
  Drag the time slider to scrub the region heatmap
  Click a pixel on the region heatmap to inspect its Δ and bandpassed trace
  Right-click the selected (pink) pixel to clear it and restore the strategy (blue) trace
  Pan/zoom the capacitance plot to update the PSD (or move a fixed PSD window with --psd-window-s)
  Click a strategy in the dropdown beside the heatmap to switch capacitance extraction
  Label activity at the slider time using the text box at the bottom
  g / b / u     mark current region trace good / bad / unlabeled (saved to region_quality.csv)
  1 / 2         add good periods / subtract those stretches from good
  x             clear this region's good period marks
  All good / Subtract all mark or clear the whole finger trace
  Copy to fingers applies this region's marks to the other fingers (not automatic)
  m             toggle motion editing
  Motion edit: drag on the capacitance or PPG trace to add an excluded period;
               right-click a shaded period to remove it; Reset Auto restores detection
  Period edit: 1 adds a good stretch; 2 subtracts that stretch from good;
               right-click a marked good stretch to remove it
  All fingers  checkbox / --all-fingers shows every non-thumb CPG + score
               on one shared time axis; drag a finger's trace to mark that finger
"""
    )


def dominant_hr(bpm: np.ndarray, norm: np.ndarray) -> float:
    mask = (bpm >= HR_LO_BPM) & (bpm <= HR_HI_BPM)
    if mask.sum() == 0:
        return float("nan")
    return float(bpm[mask][np.argmax(norm[mask])])


def _contiguous_edges(t: np.ndarray, fs: float = RESAMPLE_HZ) -> list[tuple[int, int]]:
    """Half-open index ranges of contiguous samples (split on time gaps)."""
    if len(t) == 0:
        return []
    breaks = np.where(np.diff(t) > 1.5 / fs)[0] + 1
    edges = np.concatenate([[0], breaks, [len(t)]])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def bandpass_respecting_gaps(
    t: np.ndarray, x: np.ndarray, lo: float, hi: float, fs: float = RESAMPLE_HZ
) -> np.ndarray:
    """Bandpass each contiguous period; do not filter across save-period gaps."""
    out = np.full(len(x), np.nan, dtype=float)
    for a, b in _contiguous_edges(t, fs):
        if b - a < 16:
            continue
        seg = x[a:b]
        out[a:b] = butter_bandpass(seg - seg.mean(), lo, hi, fs)
    return out


def cpg_autocorrelation_score(
    t: np.ndarray, x: np.ndarray, fs: float = RESAMPLE_HZ
) -> float:
    """Strongest normalized CPG autocorrelation at a plausible pulse lag."""
    filtered = bandpass_respecting_gaps(t, x, BP_LOW, BP_HIGH, fs)
    min_lag = max(1, int(np.ceil(fs * 60.0 / HR_HI_BPM)))
    max_lag = int(np.floor(fs * 60.0 / HR_LO_BPM))
    correlations = np.full(max_lag - min_lag + 1, np.nan, dtype=float)

    for out_idx, lag in enumerate(range(min_lag, max_lag + 1)):
        left = filtered[:-lag]
        right = filtered[lag:]
        expected_dt = lag / fs
        paired_dt = t[lag:] - t[:-lag]
        valid = (
            np.isfinite(left)
            & np.isfinite(right)
            & (np.abs(paired_dt - expected_dt) <= 0.5 / fs)
        )
        if valid.sum() < 10:
            continue
        left = left[valid] - left[valid].mean()
        right = right[valid] - right[valid].mean()
        denominator = np.sqrt(np.dot(left, left) * np.dot(right, right))
        if denominator > 1e-12:
            correlations[out_idx] = np.dot(left, right) / denominator

    finite = np.isfinite(correlations)
    if not finite.any():
        return float("-inf")
    # Prefer an interior local peak so the short-lag smoothness of a
    # bandpassed signal is not mistaken for pulse periodicity.
    local_peak = np.zeros(len(correlations), dtype=bool)
    if len(correlations) >= 3:
        local_peak[1:-1] = (
            (correlations[1:-1] > correlations[:-2])
            & (correlations[1:-1] >= correlations[2:])
            & np.isfinite(correlations[1:-1])
        )
    candidates = correlations[local_peak]
    return float(np.max(candidates if candidates.size else correlations[finite]))


def _dilate_pixel_mask(mask: np.ndarray) -> np.ndarray:
    """Include the 8-neighborhood one pixel around a contact mask."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, 1, mode="constant")
    expanded = np.zeros_like(mask)
    for row_offset in range(3):
        for col_offset in range(3):
            expanded |= padded[
                row_offset : row_offset + mask.shape[0],
                col_offset : col_offset + mask.shape[1],
            ]
    return expanded


def _dominant_contact_mask(window_pixels: np.ndarray, n_y: int, n_x: int) -> np.ndarray:
    """Estimate the contiguous finger-contact area from per-pixel DC magnitude."""
    strength = np.abs(np.nanmedian(window_pixels, axis=0)).reshape(n_y, n_x)
    if not np.isfinite(strength).any():
        return np.ones((n_y, n_x), dtype=bool)
    noise_floor = float(np.nanpercentile(strength, 20))
    peak = float(np.nanmax(strength))
    core = strength >= noise_floor + 0.20 * max(peak - noise_floor, 0.0)

    # Retain only the thresholded component connected to the strongest pixel;
    # isolated high-valued noise elsewhere must not enlarge the candidate area.
    seed = np.unravel_index(int(np.nanargmax(strength)), strength.shape)
    connected = np.zeros_like(core)
    pending = [seed]
    while pending:
        row, col = pending.pop()
        if connected[row, col] or not core[row, col]:
            continue
        connected[row, col] = True
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = row + dr, col + dc
                if 0 <= rr < n_y and 0 <= cc < n_x and not connected[rr, cc]:
                    pending.append((rr, cc))
    expanded = _dilate_pixel_mask(connected)
    # The one-pixel border is only a movement allowance, not permission to use
    # near-zero background pixels that happen to have a clean-looking ACF.
    minimum_contact = noise_floor + 0.05 * max(peak - noise_floor, 0.0)
    return expanded & (strength >= minimum_contact)


def add_cpg_autocorrelation_strategy(
    strategies: dict[str, np.ndarray],
    strategy_pixels: dict[str, np.ndarray],
    cap_u_df: pd.DataFrame,
    pixel_cols: list[str],
    t_s: np.ndarray,
    pixel_mask: np.ndarray | None,
    n_y: int,
    n_x: int,
    *,
    selection_bounds: tuple[float, float] | None = None,
) -> None:
    """Select top-four pixels in one analysis window and build a continuous trace."""
    pixels = cap_u_df[pixel_cols].values.astype(float)
    allowed_mask = (
        _dilate_pixel_mask(np.asarray(pixel_mask, dtype=bool).reshape(n_y, n_x))
        if pixel_mask is not None
        else np.ones((n_y, n_x), dtype=bool)
    )
    all_eligible = np.flatnonzero(allowed_mask.reshape(-1))
    if all_eligible.size == 0:
        all_eligible = np.arange(len(pixel_cols))
    filtered_pixels = np.column_stack(
        [
            bandpass_respecting_gaps(t_s, pixels[:, idx], BP_LOW, BP_HIGH)
            for idx in range(pixels.shape[1])
        ]
    )
    analysis = np.isfinite(t_s)
    if selection_bounds is not None:
        lo, hi = sorted(map(float, selection_bounds))
        analysis &= (t_s >= lo) & (t_s <= hi)
    if analysis.sum() < 16:
        analysis = np.isfinite(t_s)

    contact_mask = _dominant_contact_mask(pixels[analysis], n_y, n_x) & allowed_mask
    eligible = np.flatnonzero(contact_mask.reshape(-1))
    top_k = min(4, all_eligible.size)
    if eligible.size < top_k:
        strength = np.abs(np.nanmedian(pixels[analysis], axis=0))
        eligible = all_eligible[np.argsort(strength[all_eligible])[-top_k:]]
    scores = np.array(
        [
            cpg_autocorrelation_score(
                t_s[analysis], pixels[analysis, pixel_idx]
            )
            for pixel_idx in eligible
        ]
    )
    top_idx = eligible[np.argsort(scores)[-top_k:]]
    strategies[AUTOCORR_CAP_STRATEGY] = constructive_pixel_mean(
        filtered_pixels, top_idx
    )
    strategy_pixels[AUTOCORR_CAP_STRATEGY] = top_idx


def insert_plot_gap_nans(t: np.ndarray, *series: np.ndarray) -> tuple[np.ndarray, ...]:
    """Insert NaN samples at period boundaries so matplotlib does not bridge gaps."""
    breaks = [a for a, _b in _contiguous_edges(t)[1:]]
    if not breaks:
        return (t, *series)
    t_out = t
    series_out = list(series)
    for br in reversed(breaks):
        t_out = np.concatenate([t_out[:br], np.array([np.nan]), t_out[br:]])
        series_out = [
            np.concatenate([s[:br], np.array([np.nan]), s[br:]]) for s in series_out
        ]
    return (t_out, *series_out)


def psd_analysis_bounds(
    t: np.ndarray,
    *,
    fixed_window_s: float | None = None,
    visible: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Time range for PSD analysis.

    Default (``fixed_window_s=None``): whole recording, or the pan/zoom-visible range.
    With ``fixed_window_s`` set: a fixed-length window (initially from t=0, then centered on view).
    """
    t_min = float(t[0])
    t_max = float(t[-1])
    if fixed_window_s is None:
        if visible is None:
            return t_min, t_max
        x0, x1 = visible
        t0 = max(t_min, float(x0))
        t1 = min(t_max, float(x1))
        if t1 <= t0:
            return t_min, t_max
        return t0, t1

    span = min(fixed_window_s, t_max - t_min)
    if span <= 0:
        return t_min, t_max
    center = None if visible is None else 0.5 * (visible[0] + visible[1])
    if center is None:
        t0 = t_min
    else:
        t0 = center - span / 2.0
        t0 = max(t_min, min(t0, t_max - span))
    return t0, t0 + span


def compute_scorer_psd(
    sig: np.ndarray, motion_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Use the quality scorer's filtering and segmented Welch calculation."""
    try:
        frequencies, density = pulse_psd(sig, motion_mask, fs=RESAMPLE_HZ)
    except ValueError:
        return np.array([]), np.array([])
    return frequencies * 60.0, density / (density.max() + 1e-30)


def score_timeline(
    trace: np.ndarray,
    ppg: np.ndarray,
    exclude: np.ndarray,
    grid: np.ndarray,
    *,
    window_s: float,
    step_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Slide ``score_trace`` along the recording; unscoreable windows are NaN."""
    width = max(int(round(window_s * RESAMPLE_HZ)), 64)
    step = max(int(round(step_s * RESAMPLE_HZ)), 1)
    if len(trace) <= width:
        starts = [0]
        width = len(trace)
    else:
        starts = list(range(0, len(trace) - width + 1, step))
    centres = np.empty(len(starts), dtype=float)
    scores = np.full(len(starts), np.nan, dtype=float)
    for i, start in enumerate(starts):
        stop = start + width
        centres[i] = float(grid[(start + stop) // 2])
        try:
            scores[i] = float(
                score_trace(
                    trace[start:stop], ppg[start:stop], exclude[start:stop]
                )["quality_score"]
            )
        except ValueError:
            scores[i] = np.nan
    return centres, scores


def score_extent(
    centres: np.ndarray, grid: np.ndarray, window_s: float
) -> tuple[float, float, float, float]:
    """imshow extent for a score strip, padded by half a window."""
    if len(centres) < 2:
        return float(grid[0]), float(grid[-1]), 0.0, 100.0
    half = 0.5 * window_s
    return (
        max(float(grid[0]), float(centres[0]) - half),
        min(float(grid[-1]), float(centres[-1]) + half),
        0.0,
        100.0,
    )


def set_clean_signal_ylim(ax, values: np.ndarray) -> None:
    """Scale a time-series axis from finite clean samples only."""
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) == 0:
        return
    low = float(np.min(clean))
    high = float(np.max(clean))
    if high <= low:
        padding = max(abs(low) * 0.05, 1.0)
    else:
        padding = 0.05 * (high - low)
    ax.set_ylim(low - padding, high + padding)


def normalized_stacked_ppg(
    channels: dict[str, np.ndarray],
    *,
    spacing: float = 3.0,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Robustly normalize PPG channels and place each on its own vertical row."""
    stacked: dict[str, np.ndarray] = {}
    offsets: dict[str, float] = {}
    count = len(channels)
    for index, (label, values) in enumerate(channels.items()):
        signal_values = np.asarray(values, dtype=float)
        finite = signal_values[np.isfinite(signal_values)]
        center = float(np.median(finite)) if finite.size else 0.0
        centered = signal_values - center
        finite_centered = centered[np.isfinite(centered)]
        scale = (
            float(np.percentile(np.abs(finite_centered), 95))
            if finite_centered.size
            else 1.0
        )
        if scale <= 1e-12:
            scale = 1.0
        offset = (0.5 * (count - 1) - index) * spacing
        # Display clipping prevents isolated motion spikes from crossing into
        # the neighboring channel's row; scoring still uses the raw signal.
        stacked[label] = np.clip(centered / scale, -1.2, 1.2) + offset
        offsets[label] = offset
    return stacked, offsets


def resolve_session_dir(raw: str | Path | None) -> Path | None:
    if raw is None:
        return None
    text = str(raw)
    try:
        session_id = int(text)
    except ValueError:
        return Path(raw).resolve()
    if session_id not in SESSION_IDS:
        raise ValueError(f"Unknown session id {session_id}; choose from {sorted(SESSION_IDS)}")
    return Path(SESSION_IDS[session_id]).resolve()


def resolve_data_dir(path: str | Path | None) -> Path:
    """Resolve a scan root; relative --path values live under data_oneplus."""
    if path is None:
        return Path(DEFAULT_DATA_DIR).resolve()
    data_dir = Path(path).expanduser()
    if not data_dir.is_absolute():
        data_dir = Path(DEFAULT_DATA_DIR).parent / data_dir
    return data_dir.resolve()


# Session-containing trees shown in the sidebar in addition to the Pad folders.
_EXTRA_DEVICE_DATA_PARENTS = (
    REPO_ROOT / "device-phone-oneplus8pro" / "data",
    REPO_ROOT / "device-phone-pixel4" / "data_pixel4",
)


def extra_device_data_roots() -> list[Path]:
    """OnePlus 8 Pro / Pixel 4 folders that already have viewable sessions."""
    roots: list[Path] = []
    for parent in _EXTRA_DEVICE_DATA_PARENTS:
        if not parent.is_dir():
            continue
        for child in sorted(parent.iterdir(), key=lambda path: natural_sort_key(path.name)):
            if child.is_dir() and find_viewable_sessions(child):
                resolved = child.resolve()
                if resolved not in roots:
                    roots.append(resolved)
    return roots


def device_sidebar_label(root: Path) -> str | None:
    """``device-phone-oneplus8pro`` → ``oneplus8pro``; otherwise None."""
    for part in root.resolve().parts:
        if part.startswith("device-phone-"):
            return part.removeprefix("device-phone-")
        if part.startswith("device-tab-"):
            return part.removeprefix("device-tab-")
    return None


def root_display_name(root: Path, all_roots: list[Path]) -> str:
    """Sidebar folder label; Pad roots stay ``cap-log`` / ``user-study``."""
    resolved = root.resolve()
    if resolved == Path(DEFAULT_DATA_DIR).resolve():
        return "cap-log"
    if resolved == (Path(DEFAULT_DATA_DIR).parent / "user-study").resolve():
        return "user-study"
    device = device_sidebar_label(resolved)
    if device is None:
        return resolved.name
    same_device = [item for item in all_roots if device_sidebar_label(item) == device]
    if len(same_device) <= 1:
        return device
    return f"{device}/{resolved.name}"


def browser_data_roots(selected: Path) -> list[Path]:
    """Pad roots, OnePlus 8 Pro / Pixel 4 session folders, plus a custom root."""
    roots = [
        Path(DEFAULT_DATA_DIR).resolve(),
        (Path(DEFAULT_DATA_DIR).parent / "user-study").resolve(),
    ]
    for extra in extra_device_data_roots():
        if extra not in roots:
            roots.append(extra)
    selected = selected.resolve()
    if selected not in roots:
        roots.append(selected)
    return roots


def correlation_strategy_name(channel_label: str) -> str:
    return f"Top-4 {channel_label}-corr mean"


def ppg_channel_color(channel_label: str) -> str:
    return C_CAMERA_PPG if channel_label == CAMERA_LABEL else C_PPG


def pick_cap_strategy(
    filtered_signals: dict[str, np.ndarray],
    *,
    preferred: str = DEFAULT_CAP_STRATEGY,
) -> str:
    if preferred in filtered_signals:
        return preferred
    return next(iter(filtered_signals))


ALL_FINGER_ORDER = ("thumb", "index", "middle", "ring", "little")
FINGER_COLORS = {
    "thumb": "#78909C",
    "index": "#1565C0",
    "middle": "#6A1B9A",
    "ring": "#00695C",
    "little": "#E65100",
}
VIEW_DATA_KEYS = (
    "t",
    "cap",
    "cap_strategies",
    "cap_strategy",
    "ppg_channels",
    "ac_var",
    "staleness",
    "ppg_hrs",
    "region_idx",
    "num_regions",
    "region_name",
    "frames_t",
    "frames_X",
    "n_y",
    "n_x",
    "t_origin",
    "strategy_pixels",
    "pixel_cols",
    "pixel_mask",
    "full_frame_X",
    "full_frame_t",
    "crop_bounds",
    "t_u",
    "pixels_u",
    "motion_intervals",
    "motion_source",
    "display_t",
    "display_cap_strategies",
    "display_ppg_channels",
    "display_t_u",
    "display_pixels_u",
    "display_ppg_raw_channels",
    "primary_ppg_label",
    "frame_ids",
)

FINGER_VIEW_KEYS = (
    "region_idx",
    "region_name",
    "t",
    "cap",
    "cap_strategies",
    "cap_strategy",
    "cap_strategy_names",
    "display_t",
    "display_cap_strategies",
    "display_t_u",
    "display_pixels_u",
    "display_ppg_raw_channels",
    "pixels_u",
    "t_u",
    "strategy_pixels",
    "n_y",
    "n_x",
    "crop_bounds",
    "frames_t",
    "frames_X",
    "hm_lim",
    "pixel_cols",
    "pixel_mask",
    "motion_intervals",
    "motion_source",
    "quality_good",
    "quality_bad",
    "primary_ppg_label",
)


def is_thumb_region_name(name: str) -> bool:
    return name.strip().lower() == "thumb"


def finger_sort_key(name: str, region_idx: int) -> tuple[int, int]:
    order = {label: index for index, label in enumerate(ALL_FINGER_ORDER)}
    return (order.get(name.strip().lower(), 50), region_idx)


def finger_color(name: str) -> str:
    return FINGER_COLORS.get(name.strip().lower(), C_CAP)


def display_finger_indices(session_dir: Path) -> list[int]:
    """Non-thumb finger regions plotted in all-fingers mode (palm excluded)."""
    items: list[tuple[int, str]] = []
    for idx in range(region_count(session_dir)):
        if region_kind(session_dir, idx) == "palm":
            continue
        name = region_label(session_dir, idx)
        if is_thumb_region_name(name):
            continue
        items.append((idx, name))
    items.sort(key=lambda item: finger_sort_key(item[1], item[0]))
    return [idx for idx, _name in items]


def all_region_crop_bounds(session_dir: Path) -> dict[int, tuple[int, int, int, int]]:
    npz = np.load(regions_npz_path(session_dir), allow_pickle=True)
    bounds: dict[int, tuple[int, int, int, int]] = {}
    for idx in range(region_count(session_dir)):
        key = f"region_{idx}_crop_bounds"
        if key in npz.files:
            bounds[idx] = tuple(int(value) for value in npz[key])
    return bounds


def all_region_masks(session_dir: Path) -> dict[int, np.ndarray]:
    return {
        idx: mask
        for idx, (mask, _name, _kind) in enumerate(load_saved_regions(session_dir))
    }


def pack_view_data(values: tuple) -> dict:
    return dict(zip(VIEW_DATA_KEYS, values, strict=True))


def snapshot_finger_view(source: dict, *, region_idx: int | None = None) -> dict:
    view = {key: source[key] for key in FINGER_VIEW_KEYS if key in source}
    if region_idx is not None:
        view["region_idx"] = region_idx
    view.setdefault("cap_strategy_names", list(view.get("cap_strategies", {})))
    view.setdefault("quality_good", [])
    view.setdefault("quality_bad", [])
    return view


def load_view_data(
    session_dir: Path,
    *,
    region_idx: int = 0,
    cap_strategy: str | None = None,
) -> tuple:
    ppg_sources = available_ppg_sources(session_dir)
    live_source = live_scoring_ppg_source(session_dir)
    primary_ppg_label = live_source[0] if live_source else None
    primary_ppg_filename = (
        live_source[1] if live_source else reference_ppg_filename(session_dir)
    )
    region = load_aligned_region(
        session_dir,
        region_idx=region_idx,
        ppg_filename=primary_ppg_filename,
        ppg_column=(
            ppg_value_column(primary_ppg_label)
            if primary_ppg_label is not None
            else "green"
        ),
    )
    pixel_cols = region.pixel_cols
    n_y, n_x = region.n_y, region.n_x
    crop_bounds = region.crop_bounds
    staleness = region.staleness
    name = region.region_name
    num_regions = region.num_regions
    pixel_mask = region.pixel_mask
    t_raw = region.t_frames
    pivot = region.frames
    has_ppg = region.ppg is not None

    ppg_filt_channels: dict[str, np.ndarray] = {}
    display_ppg_raw_channels: dict[str, np.ndarray] = {}
    ppg_hrs: dict[str, float] = {}
    detected_motion_intervals: list[tuple[float, float]] = []
    if has_ppg:
        t_cap_u, cap_u_df, ppg_raw = region.t, region.cap, region.ppg
        t_origin = float(t_cap_u[0])
        display_t_cap_u = t_cap_u.copy()
        display_cap_u_df = cap_u_df.copy()
        assert primary_ppg_label is not None
        display_ppg_raw_channels[primary_ppg_label] = ppg_raw.copy()
        for channel_label, filename in ppg_sources:
            if filename == primary_ppg_filename:
                continue
            alternate = load_aligned_region(
                session_dir,
                region_idx=region_idx,
                verbose=False,
                ppg_filename=filename,
                ppg_column=ppg_value_column(channel_label),
            )
            if alternate.ppg is None:
                continue
            display_ppg_raw_channels[channel_label] = np.interp(
                display_t_cap_u,
                alternate.t,
                alternate.ppg,
            )
        automatic_motion_mask, _motion_index = detect_motion_mask(
            cap_u_df[pixel_cols].values.astype(float),
            ppg_raw,
            fs=RESAMPLE_HZ,
        )
        automatic_intervals = [
            (start - t_origin, stop - t_origin)
            for start, stop in motion_intervals(t_cap_u, automatic_motion_mask)
        ]
        save_automatic_periods(
            session_dir,
            region_idx,
            name,
            automatic_intervals,
        )
        _stored_automatic, manual_intervals = load_region_periods(
            session_dir, region_idx
        )
        motion_source = "manual" if manual_intervals is not None else "automatic"
        detected_motion_intervals = (
            manual_intervals if manual_intervals is not None else automatic_intervals
        )
        motion_mask = intervals_to_mask(
            t_cap_u - t_origin, detected_motion_intervals
        )
        for channel_label, channel_raw in display_ppg_raw_channels.items():
            bpm_ppg, density_ppg = compute_scorer_psd(channel_raw, motion_mask)
            ppg_hrs[channel_label] = (
                dominant_hr(bpm_ppg, density_ppg)
                if len(bpm_ppg)
                else float("nan")
            )
            print(f"  {channel_label} HR: {ppg_hrs[channel_label]:.1f} bpm")
        if motion_mask.any():
            keep = ~motion_mask
            t_cap_u = t_cap_u[keep]
            cap_u_df = cap_u_df.iloc[np.flatnonzero(keep)].reset_index(drop=True)
            print(
                f"  Motion rejection ({motion_source}): excluded "
                f"{motion_mask.mean() * 100.0:.1f}% "
                f"of samples in {len(detected_motion_intervals)} interval(s)"
            )
        for channel_label, channel_raw in display_ppg_raw_channels.items():
            clean_raw = channel_raw[~motion_mask] if motion_mask.any() else channel_raw
            ppg_filt_channels[channel_label] = bandpass_respecting_gaps(
                t_cap_u, clean_raw, BP_LOW, BP_HIGH
            )
    else:
        t_cap_u, cap_u_df = region.t, region.cap
        t_origin = float(t_cap_u[0])
        display_t_cap_u = t_cap_u.copy()
        display_cap_u_df = cap_u_df.copy()
        motion_source = "automatic"

    strategies, ac_var, _weights, strategy_pixels = build_strategies(
        cap_u_df,
        pixel_cols,
        n_y,
        n_x,
        None,
        t_s=t_cap_u,
        session_name=session_dir.name,
        pixel_mask=pixel_mask,
    )
    add_cpg_autocorrelation_strategy(
        strategies,
        strategy_pixels,
        cap_u_df,
        pixel_cols,
        t_cap_u,
        pixel_mask,
        n_y,
        n_x,
    )
    clean_pixels_flat = cap_u_df[pixel_cols].values.astype(float)
    display_pixels_flat = display_cap_u_df[pixel_cols].values.astype(float)
    strategy_signed: dict[str, np.ndarray | None] = {}
    if has_ppg:
        for channel_label, channel_raw in display_ppg_raw_channels.items():
            _matched_trace, matched_top_idx = matched_pixel_trace(
                display_pixels_flat,
                channel_raw,
                motion_mask,
                fs=RESAMPLE_HZ,
                allowed=pixel_mask,
            )
            if matched_top_idx is None:
                continue
            top_idx = np.asarray(matched_top_idx, dtype=int)
            strategy_name = correlation_strategy_name(channel_label)
            signed = pixel_pulse_correlations(
                display_pixels_flat,
                channel_raw,
                motion_mask,
                fs=RESAMPLE_HZ,
                signed=True,
            )
            strategies[strategy_name] = constructive_pixel_mean(
                clean_pixels_flat, top_idx, signed_correlations=signed
            )
            strategy_pixels[strategy_name] = top_idx
            strategy_signed[strategy_name] = signed
    filtered_signals = {
        strat_name: (
            sig
            if strat_name == AUTOCORR_CAP_STRATEGY
            else bandpass_respecting_gaps(t_cap_u, sig, BP_LOW, BP_HIGH)
        )
        for strat_name, sig in strategies.items()
    }
    display_filtered_signals = {
        strategy_name: bandpass_respecting_gaps(
            display_t_cap_u,
            constructive_pixel_mean(
                display_pixels_flat,
                np.asarray(indices, dtype=int),
                signed_correlations=strategy_signed.get(strategy_name),
            ),
            BP_LOW,
            BP_HIGH,
        )
        for strategy_name, indices in strategy_pixels.items()
        if strategy_name != AUTOCORR_CAP_STRATEGY
    }
    display_autocorr_strategies: dict[str, np.ndarray] = {}
    add_cpg_autocorrelation_strategy(
        display_autocorr_strategies,
        strategy_pixels,
        display_cap_u_df,
        pixel_cols,
        display_t_cap_u,
        pixel_mask,
        n_y,
        n_x,
    )
    display_filtered_signals[AUTOCORR_CAP_STRATEGY] = (
        display_autocorr_strategies[AUTOCORR_CAP_STRATEGY]
    )
    display_ppg_filt_channels = {
        channel_label: bandpass_respecting_gaps(
            display_t_cap_u, channel_raw, BP_LOW, BP_HIGH
        )
        for channel_label, channel_raw in display_ppg_raw_channels.items()
    }
    preferred_strategy = cap_strategy
    if preferred_strategy is None:
        preferred_strategy = (
            DEFAULT_CAP_STRATEGY
            if DEFAULT_CAP_STRATEGY in filtered_signals
            else CAMERA_CAP_STRATEGY
        )
    active_strategy = pick_cap_strategy(
        filtered_signals, preferred=preferred_strategy
    )
    cap_filt = filtered_signals[active_strategy]

    t = t_cap_u - t_origin
    # Break plot lines across excluded middle periods (matplotlib skips NaNs).
    gap_series = [cap_filt, *(filtered_signals[k] for k in filtered_signals)]
    ppg_clean_keys = list(ppg_filt_channels)
    gap_series.extend(ppg_filt_channels[key] for key in ppg_clean_keys)
    t, *gap_out = insert_plot_gap_nans(t, *gap_series)
    cap_filt = gap_out[0]
    keys = list(filtered_signals.keys())
    for i, k in enumerate(keys):
        filtered_signals[k] = gap_out[1 + i]
    for i, key in enumerate(ppg_clean_keys):
        ppg_filt_channels[key] = gap_out[1 + len(keys) + i]

    display_t = display_t_cap_u - t_origin
    display_gap_series = [
        display_filtered_signals[key] for key in display_filtered_signals
    ]
    display_ppg_keys = list(display_ppg_filt_channels)
    display_gap_series.extend(
        display_ppg_filt_channels[key] for key in display_ppg_keys
    )
    display_t, *display_gap_out = insert_plot_gap_nans(
        display_t, *display_gap_series
    )
    display_keys = list(display_filtered_signals)
    for i, key in enumerate(display_keys):
        display_filtered_signals[key] = display_gap_out[i]
    for i, key in enumerate(display_ppg_keys):
        display_ppg_filt_channels[key] = display_gap_out[len(display_keys) + i]

    t_u = t_cap_u - t_origin
    pixels_u = cap_u_df[pixel_cols].values.astype(float).reshape(-1, n_y, n_x)
    display_t_u = display_t_cap_u - t_origin
    display_pixels_u = display_pixels_flat.reshape(-1, n_y, n_x)
    frame_keep = (t_raw >= t_origin) & (t_raw <= t_cap_u[-1])
    frames_t = t_raw[frame_keep] - t_origin
    frames_X = pivot.iloc[frame_keep][pixel_cols].values.astype(float).reshape(-1, n_y, n_x)
    frame_ids = np.asarray(pivot.iloc[frame_keep].index, dtype=int)
    mid_idx = len(frames_t) // 2
    mid_frame_id = int(frame_ids[mid_idx])
    full_frame_X = load_full_frame_deltas(session_dir, [mid_frame_id])[0]
    full_frame_t = float(frames_t[mid_idx])
    return (
        t,
        cap_filt,
        filtered_signals,
        active_strategy,
        ppg_filt_channels,
        ac_var,
        staleness,
        ppg_hrs,
        region_idx,
        num_regions,
        name,
        frames_t,
        frames_X,
        n_y,
        n_x,
        t_origin,
        strategy_pixels,
        pixel_cols,
        pixel_mask,
        full_frame_X,
        full_frame_t,
        crop_bounds,
        t_u,
        pixels_u,
        detected_motion_intervals,
        motion_source,
        display_t,
        display_filtered_signals,
        display_ppg_filt_channels,
        display_t_u,
        display_pixels_u,
        display_ppg_raw_channels,
        primary_ppg_label,
        frame_ids,
    )


def main() -> int:
    print_help()

    parser = argparse.ArgumentParser(description="Interactive OnePlus Pad CPG viewer.")
    parser.add_argument(
        "session",
        nargs="?",
        help="Optional session folder path or numeric id (2=moving_ppg_2, 3, 4)",
    )
    parser.add_argument("--session", dest="session_flag", help="Optional session folder path or numeric id")
    parser.add_argument(
        "--path",
        default=None,
        metavar="DIR",
        help=(
            "Directory containing sessions; relative paths are under data_oneplus "
            "(example: --path user-study)"
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        metavar="SESSION",
        help="Session folder name inside --path (example: --name ashee-1)",
    )
    parser.add_argument(
        "--region",
        type=int,
        default=0,
        help="Saved region index to view (default: 0).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=f"Directory to scan for session folders (legacy alias; default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--psd-window-s",
        type=float,
        default=None,
        metavar="SEC",
        help="Use a fixed-length PSD window (e.g. 60) for comparable FFT bins across sessions. "
             "Default: whole recording on load, visible time range when pan/zooming.",
    )
    parser.add_argument(
        "--score-window-s",
        type=float,
        default=SCORE_WINDOW_S,
        metavar="SEC",
        help=f"Sliding-window length for the quality score strip (default: {SCORE_WINDOW_S:g}).",
    )
    parser.add_argument(
        "--all-fingers",
        action="store_true",
        help=(
            "Show every non-thumb finger CPG + score bar at once (shared time axis). "
            "Off by default; can also be toggled from the all-fingers checkbox."
        ),
    )
    args = parser.parse_args()
    psd_fixed_window_s: float | None = args.psd_window_s
    score_window_s = max(float(args.score_window_s), 8.0)
    if args.path is not None and args.data_dir is not None:
        parser.error("use either --path or --data-dir, not both")
    if args.name is not None and (args.session_flag is not None or args.session is not None):
        parser.error("--name cannot be combined with a positional session or --session")
    data_dir = (
        args.data_dir.resolve()
        if args.data_dir is not None
        else resolve_data_dir(args.path)
    )

    raw = data_dir / args.name if args.name is not None else args.session_flag or args.session
    start_folder: Path | None = None
    if raw is not None:
        try:
            start_folder = resolve_session_dir(raw)
        except ValueError as exc:
            parser.error(str(exc))
        assert start_folder is not None
        if not regions_npz_path(start_folder).is_file():
            print(f"Missing {regions_npz_path(start_folder)}", file=sys.stderr)
            return 1
        start_folder = start_folder.resolve()

    data_roots = browser_data_roots(data_dir)
    if start_folder is not None and start_folder.parent not in data_roots:
        data_roots.append(start_folder.parent)
    sessions_by_root: dict[Path, list[Path]] = {
        root: [folder.resolve() for folder in find_viewable_sessions(root)]
        for root in data_roots
    }
    if start_folder is not None:
        root_sessions = sessions_by_root.setdefault(start_folder.parent, [])
        if start_folder not in root_sessions:
            root_sessions.append(start_folder)
            root_sessions.sort(key=lambda path: natural_sort_key(path.name))

    available_folders: list[Path] = []
    for root in data_roots:
        for folder in sessions_by_root.get(root, []):
            if folder not in available_folders:
                available_folders.append(folder)
    if not available_folders:
        roots_text = ", ".join(str(root) for root in data_roots)
        print(
            f"No viewable sessions found in {roots_text} "
            f"(need {CAP_FILENAME} + regions NPZ)",
            file=sys.stderr,
        )
        return 1

    if start_folder is None:
        start_folder = available_folders[0]
        if len(available_folders) > 1:
            print(f"Found {len(available_folders)} sessions. Starting with: {start_folder.name}")

    current_file_idx = [available_folders.index(start_folder)]
    current_region_idx = [args.region]
    file_scroll_offset = [0]
    expanded_roots = {root: True for root in data_roots}
    file_rects: list[Rectangle] = []
    file_text_items = []
    region_rects: list[Rectangle] = []
    region_text_items = []

    state: dict = {
        "activity_labels": [],
        "label_artists": [],
        "region_quality": {},
        "quality_good": [],
        "quality_bad": [],
        "quality_periods_by_region": {},
        "quality_editing": None,
        "selected_pixel": None,
        "motion_editing": False,
        "score_t": np.zeros(0),
        "score_v": np.zeros(0),
        "all_fingers_mode": bool(args.all_fingers),
        "finger_views": {},
        "display_finger_idxs": [],
        "all_crop_bounds": {},
        "all_region_masks": {},
        "full_frames_X": None,
        "full_frames_t": None,
    }
    automatic_quality_cache: dict[
        Path, dict[str, dict[int, dict[str, object]]]
    ] = {}
    full_delta_norm_holder: list[mcolors.TwoSlopeNorm | None] = [None]
    quality_status_text = [None]
    motion_status_text = [None]
    quality_period_status_text = [None]
    motion_selector_ref = [None]
    quality_selector_ref = [None]
    motion_edit_button_ref = [None]
    quality_good_button_ref = [None]
    quality_bad_button_ref = [None]
    quality_rebuild_ref = [None]
    time_slider_ref: list = [None]

    def load_session_region_quality(session_dir: Path) -> dict[int, str]:
        return load_region_quality_labels(session_dir)

    def load_automatic_quality(
        session_dir: Path,
    ) -> dict[str, dict[int, dict[str, object]]]:
        key = session_dir.resolve()
        if key in automatic_quality_cache:
            return automatic_quality_cache[key]
        quality: dict[str, dict[int, dict[str, object]]] = {}
        # MAX30101 first when present — that is the official view / live score.
        sources = available_ppg_sources(session_dir)
        live_source = live_scoring_ppg_source(session_dir)
        if live_source is not None:
            sources = [live_source] + [
                source for source in sources if source != live_source
            ]
        for channel_label, filename in sources:
            try:
                report = analyze_recording(
                    session_dir,
                    save=False,
                    ppg_filename=filename,
                    ppg_column=ppg_value_column(channel_label),
                )
                rows = report.get("regions", [])
                quality[channel_label] = {
                    int(row["region_idx"]): row
                    for row in rows
                    if isinstance(row, dict) and "region_idx" in row
                }
            except (FileNotFoundError, OSError, ValueError) as exc:
                print(f"  {channel_label} automatic quality unavailable: {exc}")
        automatic_quality_cache[key] = quality
        return quality

    def persist_quality_periods(
        *,
        region_idx: int | None = None,
        region_name: str | None = None,
        good: list | None = None,
        bad: list | None = None,
    ) -> None:
        session_dir = state.get("session_dir")
        if session_dir is None:
            return
        idx = state.get("region_idx", 0) if region_idx is None else region_idx
        name = state.get("region_name", "") if region_name is None else region_name
        good_spans = state.get("quality_good", []) if good is None else good
        bad_spans = state.get("quality_bad", []) if bad is None else bad
        path = save_region_quality_periods(
            session_dir,
            idx,
            name,
            good_spans,
            bad_spans,
        )
        state["quality_periods_by_region"] = load_all_region_quality_periods(session_dir)
        if idx == state.get("region_idx"):
            state["quality_good"] = list(good_spans)
            state["quality_bad"] = list(bad_spans)
        view = state.get("finger_views", {}).get(idx)
        if view is not None:
            view["quality_good"] = list(good_spans)
            view["quality_bad"] = list(bad_spans)
        print(f"  Quality periods [{name}] → {path}")
        update_region_list_display()
        update_quality_period_status_text()

    def update_quality_period_status_text() -> None:
        if quality_period_status_text[0] is None:
            return
        n_good = len(state.get("quality_good", []))
        n_bad = len(state.get("quality_bad", []))
        editing = state.get("quality_editing")
        mode = (
            "  ·  ADD GOOD"
            if editing == QUALITY_GOOD
            else "  ·  SUBTRACT"
            if editing == QUALITY_BAD
            else ""
        )
        extra = f" / {n_bad} leftover bad" if n_bad else ""
        quality_period_status_text[0].set_text(
            f"Periods: {n_good} good{extra}{mode}"
        )
        quality_period_status_text[0].set_color(
            C_QUALITY_GOOD
            if editing == QUALITY_GOOD
            else C_QUALITY_BAD
            if editing == QUALITY_BAD
            else "#555555"
        )

    def persist_region_quality() -> None:
        session_dir = state.get("session_dir")
        if session_dir is None:
            return
        labels = state.get("region_quality", {})
        save_region_quality_labels(session_dir, labels)
        sync_metadata_region_quality(session_dir, labels)

    def current_region_quality() -> str:
        labels = state.get("region_quality", {})
        return labels.get(state.get("region_idx", 0), "")

    def update_quality_status_text() -> None:
        if quality_status_text[0] is None:
            return
        quality = current_region_quality()
        name = state.get("region_name", "region")
        text = f"Quality: {quality_display(quality)}  ({name})"
        color = "#2e7d32" if quality == QUALITY_GOOD else "#c62828" if quality == QUALITY_BAD else "#555555"
        quality_status_text[0].set_text(text)
        quality_status_text[0].set_color(color)

    def set_current_region_quality(quality: str | None) -> None:
        region_idx = state.get("region_idx", 0)
        state["region_quality"] = set_region_quality(state.get("region_quality", {}), region_idx, quality)
        persist_region_quality()
        update_quality_status_text()
        update_region_list_display()
        update_suptitle()
        fig_time.canvas.draw_idle()
        session_dir = state.get("session_dir")
        name = state.get("region_name", f"region {region_idx}")
        print(
            f"  Region quality [{name}]: {quality_display(quality)} "
            f"→ {region_quality_path_for_session(session_dir)}"
        )

    def load_session_labels(session_dir: Path) -> list[tuple[float, str]]:
        return load_activity_labels(resolve_labels_path(session_dir))

    def update_motion_status_text() -> None:
        if motion_status_text[0] is None:
            return
        source = state.get("motion_source", "automatic")
        count = len(state.get("motion_intervals", []))
        editing = " · editing" if state.get("motion_editing") else ""
        motion_status_text[0].set_text(
            f"Motion: {source} ({count}){editing}"
        )
        motion_status_text[0].set_color(
            "#c62828" if source == "manual" else "#555555"
        )

    def persist_session_labels() -> None:
        session_dir = state.get("session_dir")
        if session_dir is None:
            return
        labels = state.get("activity_labels", [])
        path = labels_path_for_session(session_dir)
        save_activity_labels(path, labels)
        sync_metadata_labels(session_dir, labels)

    def redraw_activity_label_markers() -> None:
        # After ax.cla(), stale artists can raise NotImplementedError on remove();
        # swallow that so session switches still draw the new labels.
        for artist in state.get("label_artists", []):
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass
        state["label_artists"] = []
        plot_axes = []
        for _idx, cap_ax, score_ax in displayed_finger_slots():
            plot_axes.append(cap_ax)
            if score_ax is not None:
                plot_axes.append(score_ax)
        if state.get("has_ppg"):
            plot_axes.append(ax_ppg)
        t_origin = state.get("t_origin", 0.0)
        state["label_artists"] = draw_label_markers(
            plot_axes, state.get("activity_labels", []), x_offset=-t_origin
        )

    def region_tag() -> str:
        if state.get("all_fingers_mode"):
            names = []
            session_dir = state.get("session_dir")
            for idx in state.get("display_finger_idxs") or []:
                view = (state.get("finger_views") or {}).get(idx)
                if view is not None:
                    names.append(str(view.get("region_name", idx)))
                elif session_dir is not None:
                    names.append(region_label(session_dir, idx))
            shown = ", ".join(names) if names else "fingers"
            return f" · {shown} · edit {state.get('region_name', 'region')}"
        num_regions = state.get("num_regions", 1)
        if num_regions > 1:
            return f" · {state.get('region_name', 'region')}"
        return ""

    def attach_quality_to_view(view: dict, quality_by_region: dict) -> dict:
        idx = int(view["region_idx"])
        good, bad = quality_by_region.get(idx, ([], []))
        view["quality_good"] = list(good)
        view["quality_bad"] = list(bad)
        return view

    def refresh_finger_views(
        session_dir: Path,
        *,
        current_idx: int,
        preferred: str | None,
        quality_by_region: dict,
    ) -> None:
        display_idxs = list(state.get("display_finger_idxs") or [])
        previous_session = state.get("finger_views_session")
        previous_views = state.get("finger_views") or {}
        reuse = previous_session == session_dir and bool(previous_views)
        views: dict[int, dict] = {}
        for idx in display_idxs:
            if idx == current_idx:
                views[idx] = attach_quality_to_view(
                    snapshot_finger_view(state, region_idx=idx),
                    quality_by_region,
                )
                continue
            if reuse and idx in previous_views:
                view = attach_quality_to_view(dict(previous_views[idx]), quality_by_region)
                if preferred and preferred in view.get("cap_strategies", {}):
                    view["cap_strategy"] = preferred
                    view["cap"] = view["cap_strategies"][preferred]
                views[idx] = view
                continue
            name = region_label(session_dir, idx)
            print(f"  Loading all-fingers view: {name}")
            packed = pack_view_data(
                load_view_data(session_dir, region_idx=idx, cap_strategy=preferred)
            )
            hm_lim = float(np.percentile(np.abs(packed["frames_X"]), 98))
            packed["hm_lim"] = 1.0 if hm_lim < 1e-6 else hm_lim
            packed["cap_strategy_names"] = list(packed["cap_strategies"])
            views[idx] = attach_quality_to_view(
                snapshot_finger_view(packed, region_idx=idx),
                quality_by_region,
            )
        state["finger_views"] = views
        state["finger_views_session"] = session_dir

    def prepare_session_regions(session_dir: Path) -> None:
        """Keep human / live-locked boxes; rewrite other recording autosaves."""
        ensure_measure_regions(session_dir, verbose=True)

    def apply_loaded_data(session_dir: Path, region_idx: int, *, cap_strategy: str | None = None) -> None:
        prepare_session_regions(session_dir)
        preferred = cap_strategy or state.get("cap_strategy")
        automatic_quality = load_automatic_quality(session_dir)
        (
            t,
            cap,
            filtered_signals,
            active_strategy,
            ppg_channels,
            _ac_var,
            staleness,
            ppg_hrs,
            loaded_region_idx,
            num_regions,
            region_name,
            frames_t,
            frames_X,
            n_y,
            n_x,
            t_origin,
            strategy_pixels,
            pixel_cols,
            pixel_mask,
            full_frame_X,
            full_frame_t,
            crop_bounds,
            t_u,
            pixels_u,
            motion_intervals_loaded,
            motion_source,
            display_t,
            display_filtered_signals,
            display_ppg_channels,
            display_t_u,
            display_pixels_u,
            display_ppg_raw_channels,
            primary_ppg_label,
            frame_ids,
        ) = load_view_data(session_dir, region_idx=region_idx, cap_strategy=preferred)
        has_ppg = bool(ppg_channels)
        hm_lim = float(np.percentile(np.abs(frames_X), 98))
        if hm_lim < 1e-6:
            hm_lim = 1.0
        prev_sel = state.get("selected_pixel")
        selected_pixel = None
        if prev_sel is not None:
            pr, pc = prev_sel
            if 0 <= pr < n_y and 0 <= pc < n_x:
                selected_pixel = (pr, pc)
        loaded_quality_by_region = load_all_region_quality_periods(session_dir)
        loaded_quality_good, loaded_quality_bad = loaded_quality_by_region.get(
            loaded_region_idx, ([], [])
        )
        state.update(
            session_dir=session_dir,
            region_idx=loaded_region_idx,
            num_regions=num_regions,
            region_name=region_name,
            t=t,
            cap=cap,
            cap_strategies=filtered_signals,
            cap_strategy=active_strategy,
            cap_strategy_names=list(filtered_signals.keys()),
            ppg_channels=ppg_channels,
            has_ppg=has_ppg,
            staleness=staleness,
            ppg_hrs=ppg_hrs,
            primary_ppg_label=primary_ppg_label,
            frames_t=frames_t,
            frames_X=frames_X,
            n_y=n_y,
            n_x=n_x,
            hm_lim=hm_lim,
            t_origin=t_origin,
            activity_labels=load_session_labels(session_dir),
            region_quality=load_session_region_quality(session_dir),
            quality_good=loaded_quality_good,
            quality_bad=loaded_quality_bad,
            quality_periods_by_region=loaded_quality_by_region,
            automatic_quality=automatic_quality,
            strategy_pixels=strategy_pixels,
            pixel_cols=pixel_cols,
            pixel_mask=pixel_mask,
            full_frame_X=full_frame_X,
            full_frame_t=full_frame_t,
            crop_bounds=crop_bounds,
            t_u=t_u,
            pixels_u=pixels_u,
            motion_intervals=motion_intervals_loaded,
            motion_source=motion_source,
            display_t=display_t,
            display_cap_strategies=display_filtered_signals,
            display_ppg_channels=display_ppg_channels,
            display_ppg_raw_channels=display_ppg_raw_channels,
            display_t_u=display_t_u,
            display_pixels_u=display_pixels_u,
            selected_pixel=selected_pixel,
            autocorr_selection_bounds=None,
            frame_ids=frame_ids,
        )
        state["all_crop_bounds"] = all_region_crop_bounds(session_dir)
        state["all_region_masks"] = all_region_masks(session_dir)
        display_idxs = (
            display_finger_indices(session_dir)
            if state.get("all_fingers_mode")
            else []
        )
        if state.get("all_fingers_mode") and not display_idxs:
            display_idxs = [
                idx
                for idx in range(num_regions)
                if region_kind(session_dir, idx) != "palm"
                and not is_thumb_region_name(region_label(session_dir, idx))
            ]
        state["display_finger_idxs"] = display_idxs
        if state.get("all_fingers_mode") and len(frame_ids):
            try:
                state["full_frames_X"] = load_full_frame_deltas(session_dir, frame_ids)
                state["full_frames_t"] = frames_t
            except (FileNotFoundError, OSError, ValueError) as exc:
                print(f"  Full-sensor time series unavailable: {exc}")
                state["full_frames_X"] = None
                state["full_frames_t"] = None
        else:
            state["full_frames_X"] = None
            state["full_frames_t"] = None
        if state.get("all_fingers_mode"):
            refresh_finger_views(
                session_dir,
                current_idx=loaded_region_idx,
                preferred=active_strategy,
                quality_by_region=loaded_quality_by_region,
            )
        else:
            state["finger_views"] = {}
        print(f"  Duration: {t[-1]:.1f} s  |  Cap strategy: {active_strategy}")
        if num_regions > 1:
            print(f"  {num_regions} saved region(s); viewing {region_name}")
        quality_found = False
        for channel_label, channel_rows in automatic_quality.items():
            quality_row = channel_rows.get(loaded_region_idx)
            if quality_row is None:
                continue
            quality_found = True
            kind = (
                "Quality"
                if channel_label == primary_ppg_label
                else "Comparison"
            )
            print(
                f"  {kind} [{region_name} · {channel_label}]: "
                f"{float(quality_row['quality_score']):.1f}/100 "
                f"({quality_row['quality_label']})  |  pulse purity "
                f"{float(quality_row['pulse_purity']):.2f}  |  peak "
                f"{float(quality_row['cpg_peak_bpm']):.1f} vs PPG "
                f"{float(quality_row['ppg_peak_bpm']):.1f} bpm  |  motion excluded "
                f"{float(quality_row['motion_percent']):.1f}%"
            )
        if not quality_found:
            print(f"  Quality [{region_name}]: unavailable")
        n_good = len(state.get("quality_good", []))
        n_bad = len(state.get("quality_bad", []))
        if n_good or n_bad:
            print(f"  Quality periods [{region_name}]: {n_good} good / {n_bad} bad")
            for start, stop in state.get("quality_good", []):
                print(f"    good {start:.1f}–{stop:.1f}s")
            for start, stop in state.get("quality_bad", []):
                print(f"    bad {start:.1f}–{stop:.1f}s")
        labeled = [
            (idx, region_label(session_dir, idx), good, bad)
            for idx, (good, bad) in sorted(loaded_quality_by_region.items())
            if idx != loaded_region_idx
        ]
        if labeled:
            names = ", ".join(f"{name} ({len(good)}G/{len(bad)}B)" for _idx, name, good, bad in labeled)
            print(f"  Other labeled regions: {names}")
        update_motion_status_text()
        update_quality_period_status_text()

    def update_suptitle() -> None:
        staleness = state["staleness"]
        quality = current_region_quality()
        quality_tag = ""
        if quality == QUALITY_GOOD:
            quality_tag = "  ·  ✓ good"
        elif quality == QUALITY_BAD:
            quality_tag = "  ·  ✗ bad"
        title = (
            f"{state['session_dir'].name}{region_tag()}{quality_tag}  ·  stale {staleness['stale_steps_pct']:.0f}%  ·  "
            f"pan/zoom updates PSD  ·  slider shows {state['n_y']}×{state['n_x']} Δ"
        )
        for channel_label, hr in state.get("ppg_hrs", {}).items():
            title += f"  ·  {channel_label} HR {hr:.1f} bpm"
        fig_time.suptitle(title, fontsize=10, y=0.995)

    def draw_motion_spans(axis, intervals=None, source=None) -> None:
        source = state.get("motion_source", "automatic") if source is None else source
        for interval_idx, (start, stop) in enumerate(
            state.get("motion_intervals", []) if intervals is None else intervals
        ):
            axis.axvspan(
                start,
                stop,
                color="#ef9a9a",
                alpha=0.35,
                zorder=1,
                label=(
                    f"{source.capitalize()} motion (excluded)"
                    if interval_idx == 0
                    else "_nolegend_"
                ),
            )

    def draw_quality_period_spans(
        axis,
        *,
        fade: float = 1.0,
        label_spans: bool = False,
        good=None,
        bad=None,
    ) -> None:
        bands = (
            (state.get("quality_good", []) if good is None else good, C_QUALITY_GOOD, 0.32, "marked good"),
            (state.get("quality_bad", []) if bad is None else bad, C_QUALITY_BAD, 0.38, "marked bad"),
        )
        for intervals, color, alpha, label in bands:
            for position, (start, stop) in enumerate(intervals):
                axis.axvspan(
                    start,
                    stop,
                    color=color,
                    alpha=alpha * fade,
                    zorder=2,
                    linewidth=0.6,
                    edgecolor=color,
                    label=label if (label_spans and position == 0) else "_nolegend_",
                )

    def current_score_inputs(
        view: dict | None = None, *, allow_selected_pixel: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Raw CPG, raw PPG, and time grid used by the sliding score strip."""
        source = state if view is None else view
        t_grid = np.asarray(source.get("display_t_u", []), dtype=float)
        pixels = source.get("display_pixels_u")
        raw_channels = source.get("display_ppg_raw_channels") or state.get(
            "display_ppg_raw_channels"
        ) or {}
        primary = source.get("primary_ppg_label") or state.get("primary_ppg_label")
        if (
            pixels is None
            or primary is None
            or primary not in raw_channels
            or len(t_grid) == 0
        ):
            return None
        ppg = np.asarray(raw_channels[primary], dtype=float)
        if len(ppg) != len(t_grid):
            return None
        selected = state.get("selected_pixel") if allow_selected_pixel else None
        if selected is not None:
            row, col = selected
            if 0 <= row < source.get("n_y", 0) and 0 <= col < source.get("n_x", 0):
                trace = pixels[:, row, col].astype(float)
            else:
                selected = None
        if selected is None:
            strategy_name = source.get("cap_strategy") or state.get("cap_strategy", "")
            indices = np.asarray(
                source.get("strategy_pixels", {}).get(strategy_name, []),
                dtype=int,
            )
            if indices.size == 0:
                return None
            exclude = intervals_to_mask(
                t_grid,
                (state.get("motion_intervals", []) if view is None else view.get("motion_intervals", [])),
            )
            trace = combine_strategy_pixels(
                pixels.reshape(len(pixels), -1),
                indices,
                ppg,
                exclude,
            )
        if len(trace) != len(t_grid):
            return None
        return t_grid, trace, ppg

    def refresh_score_timeline(view: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        is_current = view is None
        allow_pixel = is_current or (
            view is not None and view.get("region_idx") == state.get("region_idx")
        )
        inputs = current_score_inputs(view, allow_selected_pixel=allow_pixel)
        if inputs is None:
            score_t, score_v = np.zeros(0), np.zeros(0)
        else:
            t_grid, trace, ppg = inputs
            exclude = intervals_to_mask(
                t_grid,
                (state.get("motion_intervals", []) if view is None else view.get("motion_intervals", [])),
            )
            score_t, score_v = score_timeline(
                trace,
                ppg,
                exclude,
                t_grid,
                window_s=score_window_s,
                step_s=SCORE_STEP_S,
            )
        if is_current:
            state["score_t"], state["score_v"] = score_t, score_v
        return score_t, score_v

    def draw_score_on_axis(
        axis,
        *,
        score_t: np.ndarray,
        score_v: np.ndarray,
        t_grid: np.ndarray,
        xlabel: bool = True,
        ylabel: str = "score",
        good=None,
        bad=None,
        motion_intervals=None,
        motion_source=None,
        label_spans: bool = True,
    ) -> None:
        axis.cla()
        axis.set_ylim(0, 100)
        axis.set_yticks([0, 50, 100])
        axis.tick_params(labelsize=7)
        axis.set_ylabel(ylabel, fontsize=8)
        axis.grid(True, color="#eeeeee")
        if len(score_t) and np.isfinite(score_v).any() and len(t_grid):
            axis.imshow(
                np.ma.masked_invalid(score_v)[None, :],
                cmap="RdYlGn",
                vmin=0,
                vmax=100,
                aspect="auto",
                interpolation="nearest",
                extent=score_extent(score_t, t_grid, score_window_s),
                alpha=0.75,
                zorder=1,
            )
            axis.plot(score_t, score_v, color="#212121", lw=0.9, zorder=4)
            axis.axhline(GOOD_SCORE, color="#424242", lw=0.7, ls=":", zorder=3)
        else:
            message = (
                "no reference PPG — score unavailable"
                if not state.get("has_ppg")
                else "not enough kept data to score"
            )
            axis.text(
                0.5,
                0.5,
                message,
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color="#9E9E9E",
            )
        draw_motion_spans(axis, intervals=motion_intervals, source=motion_source)
        draw_quality_period_spans(
            axis, fade=0.55, label_spans=label_spans, good=good, bad=bad
        )
        if xlabel:
            axis.set_xlabel(
                f"Time (s) · {score_window_s:.0f} s sliding window", fontsize=8
            )
            axis.tick_params(axis="x", labelbottom=True)
        else:
            axis.set_xlabel("")
            axis.tick_params(axis="x", labelbottom=False)
        handles, labels = axis.get_legend_handles_labels()
        if handles and xlabel:
            axis.legend(
                handles, labels, loc="upper right", fontsize=7, framealpha=0.85
            )

    def draw_score_plot() -> None:
        refresh_score_timeline()
        draw_score_on_axis(
            ax_score,
            score_t=np.asarray(state.get("score_t", []), dtype=float),
            score_v=np.asarray(state.get("score_v", []), dtype=float),
            t_grid=np.asarray(state.get("display_t_u", []), dtype=float),
            xlabel=not state.get("all_fingers_mode"),
        )

    def view_for_region(region_idx: int) -> dict:
        views = state.get("finger_views") or {}
        if region_idx in views:
            return views[region_idx]
        return state

    def displayed_finger_slots() -> list[tuple[int, object, object]]:
        if state.get("all_fingers_mode") and finger_cap_axes:
            score_by_idx = {idx: axis for idx, axis in finger_score_axes}
            return [
                (idx, axis, score_by_idx.get(idx)) for idx, axis in finger_cap_axes
            ]
        return [(int(state.get("region_idx", 0)), ax_cap, ax_score)]

    def time_axis_xlabel() -> str:
        return f"Time (s) · {score_window_s:.0f} s sliding window"

    def bottom_shared_time_axis():
        """Axis that should show the shared time tick labels."""
        if (
            state.get("all_fingers_mode")
            and state.get("has_ppg")
            and ax_ppg is not None
            and ax_ppg.get_visible()
        ):
            return ax_ppg
        slots = displayed_finger_slots()
        if slots:
            _idx, cap_ax, score_ax = slots[-1]
            return score_ax if score_ax is not None else cap_ax
        if ax_score is not None:
            return ax_score
        return ax_cap

    def sync_shared_time_axis_labels() -> None:
        label_ax = bottom_shared_time_axis()
        xlabel = time_axis_xlabel()
        axes = []
        for _idx, cap_ax, score_ax in displayed_finger_slots():
            axes.append(cap_ax)
            if score_ax is not None:
                axes.append(score_ax)
        if ax_ppg is not None:
            axes.append(ax_ppg)
        seen: set[int] = set()
        for axis in axes:
            if axis is None or id(axis) in seen:
                continue
            seen.add(id(axis))
            show = axis is label_ax
            axis.tick_params(axis="x", labelbottom=show, labelsize=8)
            axis.set_xlabel(xlabel if show else "")

    def plot_view_cap_on_axis(axis, view: dict, *, is_current: bool) -> None:
        name = str(view.get("region_name", "CPG"))
        if is_current:
            t_sig, sig, label, color = active_bandpass_trace()
            _t, clean_cap, _label, _color = active_bandpass_trace(clean=True)
        else:
            strategy_name = view.get("cap_strategy") or state.get("cap_strategy", "")
            strategies = view.get("display_cap_strategies") or {}
            if strategy_name not in strategies and strategies:
                strategy_name = next(iter(strategies))
            t_sig = view.get("display_t", state.get("display_t"))
            sig = strategies.get(strategy_name, view.get("cap"))
            label = strategy_name or name
            color = finger_color(name)
            clean_cap = view.get("cap_strategies", {}).get(strategy_name, view.get("cap", sig))
        axis.plot(t_sig, sig, color=color, lw=0.8, label=label, zorder=4)
        set_clean_signal_ylim(axis, np.asarray(clean_cap, dtype=float))
        draw_motion_spans(
            axis,
            intervals=view.get("motion_intervals"),
            source=view.get("motion_source"),
        )
        draw_quality_period_spans(
            axis,
            label_spans=is_current,
            good=view.get("quality_good"),
            bad=view.get("quality_bad"),
        )
        axis.set_ylabel(name if state.get("all_fingers_mode") else "Bandpassed Δ", fontsize=8)
        if not state.get("all_fingers_mode"):
            axis.legend(loc="upper left", fontsize=8)
        axis.grid(True, color="#e0e0e0")
        axis.tick_params(axis="x", labelbottom=False)
        axis.set_xlabel("")
        edge = "#1565C0" if is_current else finger_color(name)
        for spine in axis.spines.values():
            spine.set_color(edge)
            spine.set_linewidth(1.4 if is_current else 0.8)

    def redraw_time_plots(*, keep_view: bool = False) -> None:
        t = state["t"]
        has_ppg = state["has_ppg"]
        frames_t = state["frames_t"]
        frames_X = state["frames_X"]
        hm_lim = state["hm_lim"]
        saved_xlim = ax_cap.get_xlim() if keep_view else None
        saved_slider = (
            float(time_slider.val)
            if keep_view and time_slider_ref[0] is not None
            else None
        )

        current_idx = int(state.get("region_idx", 0))
        for region_idx, cap_ax, score_ax in displayed_finger_slots():
            view = view_for_region(region_idx)
            is_current = region_idx == current_idx
            cap_ax.cla()
            plot_view_cap_on_axis(cap_ax, view, is_current=is_current)
            if score_ax is not None:
                score_t, score_v = refresh_score_timeline(
                    None if is_current and not state.get("all_fingers_mode") else view
                )
                if is_current and not state.get("all_fingers_mode"):
                    score_t = np.asarray(state.get("score_t", []), dtype=float)
                    score_v = np.asarray(state.get("score_v", []), dtype=float)
                draw_score_on_axis(
                    score_ax,
                    score_t=score_t,
                    score_v=score_v,
                    t_grid=np.asarray(view.get("display_t_u", state.get("display_t_u", [])), dtype=float),
                    xlabel=not state.get("all_fingers_mode"),
                    ylabel="score",
                    good=view.get("quality_good") if state.get("all_fingers_mode") else None,
                    bad=view.get("quality_bad") if state.get("all_fingers_mode") else None,
                    motion_intervals=view.get("motion_intervals") if state.get("all_fingers_mode") else None,
                    motion_source=view.get("motion_source") if state.get("all_fingers_mode") else None,
                    label_spans=is_current,
                )

        ax_ppg.cla()
        if has_ppg:
            ax_ppg.set_visible(True)
            stacked_ppg, ppg_offsets = normalized_stacked_ppg(
                state["display_ppg_channels"]
            )
            for channel_label, channel_ppg in stacked_ppg.items():
                ax_ppg.plot(
                    state["display_t"],
                    channel_ppg,
                    color=ppg_channel_color(channel_label),
                    lw=0.8,
                    label=f"{channel_label} (normalized)",
                )
                ax_ppg.axhline(
                    ppg_offsets[channel_label],
                    color=ppg_channel_color(channel_label),
                    lw=0.5,
                    alpha=0.25,
                )
            ax_ppg.set_ylim(
                min(ppg_offsets.values()) - 1.35,
                max(ppg_offsets.values()) + 1.35,
            )
            ax_ppg.set_yticks(list(ppg_offsets.values()))
            ax_ppg.set_yticklabels(list(ppg_offsets.keys()), fontsize=7)
            draw_motion_spans(ax_ppg)
            if not state.get("all_fingers_mode"):
                draw_quality_period_spans(ax_ppg)
            ax_ppg.set_ylabel("Normalized PPG")
            if not state.get("all_fingers_mode"):
                ax_ppg.legend(loc="upper right", fontsize=8)
            ax_ppg.grid(True, color="#e0e0e0")
        else:
            ax_ppg.set_visible(False)
        sync_shared_time_axis_labels()

        redraw_activity_label_markers()

        hm_im.set_data(frames_X[0])
        hm_im.set_clim(-hm_lim, hm_lim)
        hm_im.set_extent((-0.5, state["n_x"] - 0.5, state["n_y"] - 0.5, -0.5))
        ax_hm.set_xlim(-0.5, state["n_x"] - 0.5)
        ax_hm.set_ylim(state["n_y"] - 0.5, -0.5)
        ax_hm.set_xticks(range(state["n_x"]))
        ax_hm.set_yticks(range(state["n_y"]))
        ax_hm.set_title(f"Δ @ t={frames_t[0]:.2f} s", fontsize=9, pad=4)
        vmin, vmax = cap_delta_normlims(state["full_frame_X"])
        full_delta_norm_holder[0] = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        hm_full_im.set_norm(full_delta_norm_holder[0])
        redraw_full_frame_heatmap()
        update_pixel_inspect_display(frame_idx=0)

        slider_t = frames_t[0] if saved_slider is None else saved_slider
        slider_idx = int(np.argmin(np.abs(frames_t - slider_t)))
        vline_time.clear()
        for _idx, cap_ax, score_ax in displayed_finger_slots():
            vline_time.append(
                cap_ax.axvline(
                    frames_t[slider_idx],
                    color="#E53935",
                    lw=1.2,
                    ls="--",
                    alpha=0.85,
                    zorder=5,
                )
            )
            if score_ax is not None:
                vline_time.append(
                    score_ax.axvline(
                        frames_t[slider_idx],
                        color="#E53935",
                        lw=1.0,
                        ls="--",
                        alpha=0.7,
                        zorder=5,
                    )
                )
        if has_ppg:
            vline_time.append(
                ax_ppg.axvline(
                    frames_t[slider_idx],
                    color="#E53935",
                    lw=1.0,
                    ls="--",
                    alpha=0.7,
                    zorder=5,
                )
            )

        time_slider.valmin = float(frames_t[0])
        time_slider.valmax = float(frames_t[-1])
        time_slider.ax.set_xlim(frames_t[0], frames_t[-1])
        time_slider.set_val(float(frames_t[slider_idx]))

        staleness = state["staleness"]
        info_text[0].set_text(
            f"Frames: {staleness['frames']}  |  Unique: {staleness['unique_matrices']}  |  "
            f"Longest stale run: {staleness['longest_identical_streak']}  |  "
            f"median frame max|Δ|: {staleness['median_max_abs_diff']:.0f}"
        )

        t_psd0, t_psd1 = psd_analysis_bounds(t, fixed_window_s=psd_fixed_window_s)
        if saved_xlim is not None:
            ax_cap.set_xlim(saved_xlim)
            t_psd0, t_psd1 = psd_analysis_bounds(
                t, fixed_window_s=psd_fixed_window_s, visible=saved_xlim
            )
        elif psd_fixed_window_s is not None:
            ax_cap.set_xlim(t_psd0, t_psd1)
        else:
            ax_cap.set_xlim(t[0], t[-1])
        update_suptitle()
        update_quality_period_status_text()
        if quality_rebuild_ref[0] is not None:
            quality_rebuild_ref[0]()
        redraw_psd_for_window(t_psd0, t_psd1)
        fig_time.canvas.manager.set_window_title(f"{state['session_dir'].name}{region_tag()} — CPG")

    def finger_psd_series(view: dict, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray, float] | None:
        t_sig = np.asarray(view.get("display_t_u", state.get("display_t_u", [])), dtype=float)
        pixels = view.get("display_pixels_u", state.get("display_pixels_u"))
        if pixels is None or len(t_sig) == 0:
            return None
        is_current = view.get("region_idx") == state.get("region_idx")
        selected = state.get("selected_pixel") if is_current else None
        if selected is not None:
            row, col = selected
            sig = pixels[:, row, col]
        else:
            strategy_name = view.get("cap_strategy") or state.get("cap_strategy", "")
            indices = np.asarray(
                view.get("strategy_pixels", {}).get(strategy_name, []),
                dtype=int,
            )
            if indices.size == 0:
                return None
            raw_channels = view.get("display_ppg_raw_channels") or state.get(
                "display_ppg_raw_channels"
            ) or {}
            primary = view.get("primary_ppg_label") or state.get("primary_ppg_label")
            ppg = raw_channels.get(primary) if primary else None
            motion = intervals_to_mask(t_sig, view.get("motion_intervals", []))
            sig = combine_strategy_pixels(
                pixels.reshape(len(pixels), -1),
                indices,
                ppg,
                motion if ppg is not None else None,
            )
        window = np.isfinite(t_sig) & (t_sig >= t0) & (t_sig <= t1)
        if window.sum() < 64:
            return None
        motion_mask = intervals_to_mask(t_sig, view.get("motion_intervals", []))
        bpm, norm = compute_scorer_psd(sig[window], motion_mask[window])
        if len(bpm) == 0:
            return None
        return bpm, norm, dominant_hr(bpm, norm)

    def draw_overlapped_finger_psd(t0: float, t1: float) -> None:
        ax_psd.cla()
        ax_psd.set_facecolor("#fafafa")
        ax_psd.axvspan(HR_LO_BPM, HR_HI_BPM, color="#e8f5e9", zorder=0)
        hr_parts: list[str] = []
        display_idxs = list(state.get("display_finger_idxs") or [])
        if not display_idxs:
            display_idxs = [int(state.get("region_idx", 0))]
        for region_idx in display_idxs:
            view = view_for_region(region_idx)
            series = finger_psd_series(view, t0, t1)
            if series is None:
                continue
            bpm, norm, hr_cap = series
            name = str(view.get("region_name", region_idx))
            color = finger_color(name)
            selected = (
                state.get("selected_pixel")
                if view.get("region_idx") == state.get("region_idx")
                else None
            )
            label = f"r{selected[0]}c{selected[1]}" if selected is not None else name
            ax_psd.plot(bpm, norm, color=color, lw=1.2, label=label)
            ax_psd.axvline(hr_cap, color=color, lw=0.8, ls="--", alpha=0.55)
            hr_parts.append(f"{label} {hr_cap:.0f}")
        t_sig = np.asarray(state.get("display_t_u", []), dtype=float)
        window = np.isfinite(t_sig) & (t_sig >= t0) & (t_sig <= t1)
        motion_mask = intervals_to_mask(t_sig, state.get("motion_intervals", []))
        for channel_label, channel_ppg in (state.get("display_ppg_raw_channels") or {}).items():
            channel_ppg = np.asarray(channel_ppg, dtype=float)
            if len(channel_ppg) != len(t_sig) or window.sum() < 64:
                continue
            bpm_ppg, norm_ppg = compute_scorer_psd(
                channel_ppg[window], motion_mask[window]
            )
            if len(bpm_ppg) == 0:
                continue
            ax_psd.plot(
                bpm_ppg,
                norm_ppg,
                color=ppg_channel_color(channel_label),
                lw=1.1,
                alpha=0.7,
                label=channel_label,
            )
            hr_parts.append(f"{channel_label} {dominant_hr(bpm_ppg, norm_ppg):.0f}")
        ax_psd.set_xlim(0, 240)
        ax_psd.set_ylim(0, 1.05)
        ax_psd.set_xlabel("Frequency (bpm)")
        ax_psd.set_ylabel("Normalised PSD")
        ax_psd.grid(True, color="#e0e0e0")
        ax_psd.legend(fontsize=7, loc="upper right")
        ax_psd.set_title(
            f"PSD [{t0:.0f}–{t1:.0f} s]  " + "  ·  ".join(hr_parts),
            fontsize=9,
        )

    def redraw_psd_for_window(t0: float, t1: float) -> None:
        if state.get("all_fingers_mode"):
            draw_overlapped_finger_psd(t0, t1)
            fig_time.canvas.draw_idle()
            return
        t_sig = state["display_t_u"]
        pixels = state["display_pixels_u"]
        selected = state.get("selected_pixel")
        if selected is not None:
            row, col = selected
            sig = pixels[:, row, col]
            label = f"r{row}c{col} bandpassed"
            color = C_PIXEL
        else:
            strategy_name = state["cap_strategy"]
            indices = np.asarray(state["strategy_pixels"][strategy_name], dtype=int)
            ppg_channels = state.get("display_ppg_raw_channels") or {}
            primary = state.get("primary_ppg_label")
            ppg = ppg_channels.get(primary) if primary else None
            motion = intervals_to_mask(t_sig, state.get("motion_intervals", []))
            sig = combine_strategy_pixels(
                pixels.reshape(len(pixels), -1),
                indices,
                ppg,
                motion if ppg is not None else None,
            )
            label = f"{strategy_name} @ {RESAMPLE_HZ:.0f} Hz"
            color = C_CAP
        ppg_channels = state["display_ppg_raw_channels"]
        has_ppg = state["has_ppg"]
        window = np.isfinite(t_sig) & (t_sig >= t0) & (t_sig <= t1)
        if window.sum() < 64:
            return
        motion_mask = intervals_to_mask(
            t_sig, state.get("motion_intervals", [])
        )
        bpm, norm = compute_scorer_psd(sig[window], motion_mask[window])
        if len(bpm) == 0:
            return
        line_cap_psd[0].set_data(bpm, norm)
        line_cap_psd[0].set_color(color)
        line_cap_psd[0].set_label(label)
        hr_cap = dominant_hr(bpm, norm)
        vline_cap_psd[0].set_xdata([hr_cap, hr_cap])
        vline_cap_psd[0].set_color(color)
        win_label = f"{t0:.0f}–{t1:.0f} s"
        hr_name = (
            f"r{selected[0]}c{selected[1]}" if selected is not None else "Cap"
        )
        if has_ppg:
            hr_parts = [f"{hr_name} HR {hr_cap:.1f} bpm"]
            active_channels: set[str] = set()
            for channel_label, channel_ppg in ppg_channels.items():
                bpm_ppg, norm_ppg = compute_scorer_psd(
                    channel_ppg[window], motion_mask[window]
                )
                if len(bpm_ppg) == 0:
                    continue
                active_channels.add(channel_label)
                color_ppg = ppg_channel_color(channel_label)
                hr_ppg = dominant_hr(bpm_ppg, norm_ppg)
                if channel_label not in line_ppg_psd:
                    line_ppg_psd[channel_label] = ax_psd.plot(
                        bpm_ppg,
                        norm_ppg,
                        color=color_ppg,
                        lw=1.4,
                        label=channel_label,
                    )[0]
                    vline_ppg_psd[channel_label] = ax_psd.axvline(
                        hr_ppg, color=color_ppg, lw=1, ls="--", alpha=0.7
                    )
                else:
                    line_ppg_psd[channel_label].set_data(bpm_ppg, norm_ppg)
                    vline_ppg_psd[channel_label].set_xdata([hr_ppg, hr_ppg])
                line_ppg_psd[channel_label].set_visible(True)
                vline_ppg_psd[channel_label].set_visible(True)
                hr_parts.append(f"{channel_label} {hr_ppg:.1f} bpm")
            for channel_label in set(line_ppg_psd) - active_channels:
                line_ppg_psd[channel_label].set_visible(False)
                vline_ppg_psd[channel_label].set_visible(False)
            title_psd[0].set_text(f"PSD [{win_label}]  " + "  ·  ".join(hr_parts))
        else:
            for line in line_ppg_psd.values():
                line.set_visible(False)
            for line in vline_ppg_psd.values():
                line.set_visible(False)
            title_psd[0].set_text(f"PSD [{win_label}]  {hr_name} HR {hr_cap:.1f} bpm")
        ax_psd.legend(fontsize=8, loc="upper right")
        fig_time.canvas.draw_idle()

    def visible_file_rows() -> list[tuple[str, Path, int | None]]:
        """Flatten expandable directory groups into sidebar rows."""
        rows: list[tuple[str, Path, int | None]] = []
        index_by_folder = {
            folder: index for index, folder in enumerate(available_folders)
        }
        for root in data_roots:
            rows.append(("root", root, None))
            if not expanded_roots[root]:
                continue
            for folder in sessions_by_root.get(root, []):
                file_idx = index_by_folder.get(folder)
                if file_idx is not None:
                    rows.append(("session", folder, file_idx))
        return rows

    def selected_file_row() -> int | None:
        for row_index, (kind, _path, file_idx) in enumerate(visible_file_rows()):
            if kind == "session" and file_idx == current_file_idx[0]:
                return row_index
        return None

    def scroll_file_list_to_selection(*, pin_near_top: bool = False) -> None:
        """Keep the current session in the sidebar viewport.

        ``pin_near_top`` jumps the list so the selected file is the first
        visible session (used when opening a named session from the CLI).
        Otherwise the offset only moves enough to bring an off-screen row
        into view (Up/Down and click navigation).
        """
        session_dir = available_folders[current_file_idx[0]]
        for root, folders in sessions_by_root.items():
            if session_dir in folders:
                expanded_roots[root] = True
                break
        row_index = selected_file_row()
        if row_index is None:
            return
        max_offset = max(0, len(visible_file_rows()) - MAX_VISIBLE_SESSIONS)
        if pin_near_top:
            # Leave one row of context above when possible (often the folder).
            file_scroll_offset[0] = min(max(0, row_index - 1), max_offset)
            return
        if row_index < file_scroll_offset[0]:
            file_scroll_offset[0] = row_index
        elif row_index >= file_scroll_offset[0] + MAX_VISIBLE_SESSIONS:
            file_scroll_offset[0] = max(0, row_index - MAX_VISIBLE_SESSIONS + 1)

    def update_file_list_display() -> None:
        for rect in file_rects:
            rect.remove()
        for txt in file_text_items:
            txt.remove()
        file_rects.clear()
        file_text_items.clear()

        rows = visible_file_rows()
        max_offset = max(0, len(rows) - MAX_VISIBLE_SESSIONS)
        file_scroll_offset[0] = min(file_scroll_offset[0], max_offset)
        start_idx = file_scroll_offset[0]
        end_idx = min(start_idx + MAX_VISIBLE_SESSIONS, len(rows))
        for idx, row_index in enumerate(range(start_idx, end_idx)):
            kind, path, file_idx = rows[row_index]
            y_pos = MAX_VISIBLE_SESSIONS - idx - 0.5
            selected = kind == "session" and file_idx == current_file_idx[0]
            is_root = kind == "root"
            rect = Rectangle(
                (0, y_pos - 0.45),
                0.98,
                0.9,
                facecolor=(
                    "#d9e7f5" if is_root else "lightblue" if selected else "white"
                ),
                edgecolor="gray",
                linewidth=0.5,
                zorder=2,
                picker=5,
                gid=str(row_index),
            )
            file_list_ax.add_patch(rect)
            file_rects.append(rect)
            if is_root:
                marker = "▾" if expanded_roots[path] else "▸"
                count = len(sessions_by_root.get(path, []))
                root_name = root_display_name(path, data_roots)
                label = f"{marker} {root_name} ({count})"
            else:
                label = f"  {path.name}"
            if len(label) > 26:
                label = label[:23] + "..."
            txt = file_list_ax.text(
                0.03,
                y_pos,
                label,
                fontsize=8 if is_root else 7,
                va="center",
                zorder=3,
                fontweight="bold" if is_root or selected else "normal",
                color="#254b6e" if is_root else "#222222",
                gid=str(row_index),
            )
            file_text_items.append(txt)
        fig_time.canvas.draw_idle()

    def update_region_list_display() -> None:
        for rect in region_rects:
            rect.remove()
        for txt in region_text_items:
            txt.remove()
        region_rects.clear()
        region_text_items.clear()

        session_dir = available_folders[current_file_idx[0]]
        num_regions = region_count(session_dir)
        for idx in range(num_regions):
            y_pos = MAX_VISIBLE_REGIONS - idx - 0.5
            selected = idx == current_region_idx[0]
            name = region_label(session_dir, idx)
            automatic_rows = state.get("automatic_quality", {})
            score_parts = []
            for channel_label, channel_rows in automatic_rows.items():
                automatic_row = channel_rows.get(idx)
                if automatic_row is not None:
                    short_label = "Cam" if channel_label == CAMERA_LABEL else "MAX"
                    score_parts.append(
                        f"{short_label} {float(automatic_row['quality_score']):.1f}"
                    )
            score_suffix = f" ({', '.join(score_parts)})" if score_parts else ""
            quality = state.get("region_quality", {}).get(idx, "")
            period_good, period_bad = state.get("quality_periods_by_region", {}).get(
                idx, ([], [])
            )
            n_period_good = len(period_good)
            n_period_bad = len(period_bad)
            period_suffix = (
                f"  {n_period_good}G/{n_period_bad}B"
                if n_period_good or n_period_bad
                else ""
            )
            if quality == QUALITY_GOOD:
                facecolor = "#a5d6a7" if selected else "#e8f5e9"
                prefix = "✓ "
            elif quality == QUALITY_BAD:
                facecolor = "#ef9a9a" if selected else "#ffebee"
                prefix = "✗ "
            else:
                facecolor = "#c8e6c9" if selected else "white"
                prefix = ""
            if (n_period_good or n_period_bad) and quality not in (QUALITY_GOOD, QUALITY_BAD):
                facecolor = "#c5e1a5" if selected else "#f1f8e9"
            rect = Rectangle(
                (0, y_pos - 0.45),
                0.98,
                0.9,
                facecolor=facecolor,
                edgecolor="gray",
                linewidth=0.5,
                zorder=2,
                picker=5,
                gid=str(idx),
            )
            region_list_ax.add_patch(rect)
            region_rects.append(rect)
            txt = region_list_ax.text(
                0.08,
                y_pos,
                f"{prefix}{name}{score_suffix}{period_suffix}",
                fontsize=8,
                va="center",
                zorder=3,
                fontweight="bold" if selected else "normal",
                gid=str(idx),
            )
            region_text_items.append(txt)
        if num_regions == 0:
            region_list_ax.text(0.05, 0.5, "No regions", fontsize=8, va="center", transform=region_list_ax.transAxes)
        region_list_ax.set_ylim(0, max(MAX_VISIBLE_REGIONS, num_regions))
        fig_time.canvas.draw_idle()

    def load_session_by_index(file_idx: int, *, region_idx: int | None = None) -> None:
        if file_idx < 0 or file_idx >= len(available_folders):
            return
        session_dir = available_folders[file_idx]
        prepare_session_regions(session_dir)
        if region_idx is None:
            region_idx = current_region_idx[0]
        region_idx = max(0, min(region_idx, region_count(session_dir) - 1))
        apply_loaded_data(session_dir, region_idx)
        current_file_idx[0] = file_idx
        current_region_idx[0] = state["region_idx"]
        scroll_file_list_to_selection()
        update_file_list_display()
        update_region_list_display()
        setup_strategy_dropdown()
        redraw_time_plots()
        update_quality_status_text()
        update_motion_status_text()
        update_quality_period_status_text()
        fig_time.canvas.draw_idle()
        print(f"Loaded {session_dir.name}{region_tag()}")

    def load_region_by_index(region_idx: int) -> None:
        session_dir = available_folders[current_file_idx[0]]
        if region_idx < 0 or region_idx >= region_count(session_dir):
            return
        if state.get("all_fingers_mode") and region_idx in (state.get("finger_views") or {}):
            adopt_finger_view(region_idx, redraw=True)
            return
        load_session_by_index(current_file_idx[0], region_idx=region_idx)

    def change_region(delta: int) -> None:
        session_dir = available_folders[current_file_idx[0]]
        num_regions = region_count(session_dir)
        if num_regions <= 1:
            return
        new_region = (current_region_idx[0] + delta) % num_regions
        load_region_by_index(new_region)

    ensure_measure_regions(start_folder, verbose=True)
    num_regions = region_count(start_folder)
    if args.region < 0 or args.region >= num_regions:
        parser.error(f"Region {args.region} out of range (num_regions={num_regions})")
    apply_loaded_data(start_folder, args.region)

    finger_cap_axes: list[tuple[int, object]] = []
    finger_score_axes: list[tuple[int, object]] = []
    finger_psd_axes: list[tuple[int, object]] = []
    main_axes_list: list = []
    n_display = len(state.get("display_finger_idxs") or [])
    fig_h = (
        9.4 + 1.55 * n_display
        if state.get("all_fingers_mode") and n_display
        else 13.0
    )
    fig_time = plt.figure(figsize=(18, fig_h))
    gs_root = fig_time.add_gridspec(
        1,
        2,
        width_ratios=[1, 5],
        left=0.18,
        right=0.98,
        bottom=0.08,
        top=0.96,
        wspace=0.05,
    )
    ax_strategy = ax_hm = ax_hm_full = ax_cap = ax_ppg = ax_score = ax_psd = None

    def build_main_plot_axes() -> None:
        nonlocal ax_strategy, ax_hm, ax_hm_full, ax_cap, ax_ppg, ax_score, ax_psd
        for axis in main_axes_list:
            try:
                axis.remove()
            except ValueError:
                pass
        main_axes_list.clear()
        finger_cap_axes.clear()
        finger_score_axes.clear()
        finger_psd_axes.clear()

        all_mode = bool(state.get("all_fingers_mode"))
        display_idxs = list(state.get("display_finger_idxs") or [])
        if all_mode and not display_idxs:
            display_idxs = [int(state.get("region_idx", 0))]
        n_fingers = len(display_idxs) if all_mode else 0
        if all_mode and n_fingers:
            fig_time.set_size_inches(18, 9.4 + 1.55 * n_fingers, forward=True)
            time_ratios = [1.12, 0.40] * n_fingers + [1.4]
            gs_stack = gs_root[0, 1].subgridspec(
                3,
                1,
                height_ratios=[1.7, float(sum(time_ratios)), 1.5],
                hspace=0.28,
            )
            gs_hm = gs_stack[0].subgridspec(1, 16, wspace=0.15)
            ax_strategy = fig_time.add_subplot(gs_hm[0, 0:3])
            ax_hm = fig_time.add_subplot(gs_hm[0, 3:9])
            ax_hm_full = fig_time.add_subplot(gs_hm[0, 9:16])
            gs_times = gs_stack[1].subgridspec(
                len(time_ratios),
                1,
                height_ratios=time_ratios,
                hspace=0.08,
            )
            first_cap = None
            for index, region_idx in enumerate(display_idxs):
                cap_row = 2 * index
                score_row = 2 * index + 1
                if first_cap is None:
                    cap_ax = fig_time.add_subplot(gs_times[cap_row])
                    first_cap = cap_ax
                else:
                    cap_ax = fig_time.add_subplot(gs_times[cap_row], sharex=first_cap)
                score_ax = fig_time.add_subplot(gs_times[score_row], sharex=first_cap)
                finger_cap_axes.append((region_idx, cap_ax))
                finger_score_axes.append((region_idx, score_ax))
            ax_cap = first_cap
            ax_score = finger_score_axes[0][1]
            ax_ppg = fig_time.add_subplot(gs_times[2 * n_fingers], sharex=first_cap)
            ax_psd = fig_time.add_subplot(gs_stack[2])
        else:
            fig_time.set_size_inches(18, 13, forward=True)
            gs_main = gs_root[0, 1].subgridspec(
                5, 1, height_ratios=[2.0, 2.4, 1.8, 1.15, 2.0], hspace=0.12
            )
            gs_hm = gs_main[0].subgridspec(1, 16, wspace=0.15)
            ax_strategy = fig_time.add_subplot(gs_hm[0, 0:3])
            ax_hm = fig_time.add_subplot(gs_hm[0, 3:9])
            ax_hm_full = fig_time.add_subplot(gs_hm[0, 9:16])
            ax_cap = fig_time.add_subplot(gs_main[1])
            ax_ppg = fig_time.add_subplot(gs_main[2], sharex=ax_cap)
            ax_score = fig_time.add_subplot(gs_main[3], sharex=ax_cap)
            ax_psd = fig_time.add_subplot(gs_main[4])

        created = [ax_strategy, ax_hm, ax_hm_full, ax_cap, ax_ppg, ax_score, ax_psd]
        created.extend(axis for _idx, axis in finger_cap_axes + finger_score_axes + finger_psd_axes)
        for plot_ax in created:
            plot_ax.set_zorder(1)
            plot_ax.patch.set_alpha(0)
            if plot_ax not in main_axes_list:
                main_axes_list.append(plot_ax)
        ax_strategy.set_axis_off()
        ax_strategy.set_title("Cap strategy", fontsize=10, pad=10)
        ax_strategy.text(
            0.5,
            0.35,
            "Bandpassed Δ extraction",
            ha="center",
            va="center",
            fontsize=8,
            color="#666666",
            transform=ax_strategy.transAxes,
        )

    build_main_plot_axes()

    session_list_ax = register_sidebar_axis(fig_time.add_axes([0.01, 0.54, 0.15, 0.40]), facecolor="#eef4fb")
    session_list_ax.set_title("Sessions", fontsize=9, pad=5)
    session_list_ax.set_xlim(0, 1)
    session_list_ax.set_ylim(0, MAX_VISIBLE_SESSIONS)
    session_list_ax.axis("off")
    file_list_ax = session_list_ax

    region_list_ax = register_sidebar_axis(fig_time.add_axes([0.01, 0.155, 0.15, 0.345]), facecolor="#eef8ee")
    region_list_ax.set_title("Regions", fontsize=9, pad=5)
    region_list_ax.set_xlim(0, 1)
    region_list_ax.set_ylim(0, MAX_VISIBLE_REGIONS)
    region_list_ax.axis("off")

    tk_canvas = fig_time.canvas.get_tk_widget()
    strategy_combo = ttk.Combobox(
        tk_canvas,
        state="readonly",
        font=("TkDefaultFont", 9),
        width=28,
    )

    def reposition_strategy_combo(_event=None) -> None:
        pos = ax_strategy.get_position()
        width_px, height_px = fig_time.canvas.get_width_height()
        combo_h = 28
        combo_w = min(int(pos.width * width_px * 0.92), 360)
        x = int(pos.x0 * width_px + (pos.width * width_px - combo_w) / 2)
        y = int((1.0 - pos.y0) * height_px - combo_h - 8)
        strategy_combo.place(x=x, y=y, width=combo_w, height=combo_h)
        strategy_combo.lift()

    def on_strategy_selected(_event=None) -> None:
        label = strategy_combo.get()
        filtered = state.get("cap_strategies", {})
        if label not in filtered or label == state.get("cap_strategy"):
            return
        state["cap_strategy"] = label
        state["cap"] = filtered[label]
        if label == AUTOCORR_CAP_STRATEGY:
            state["autocorr_selection_bounds"] = None
        for view in (state.get("finger_views") or {}).values():
            strategies = view.get("cap_strategies") or {}
            if label in strategies:
                view["cap_strategy"] = label
                view["cap"] = strategies[label]
        redraw_time_plots()
        fig_time.canvas.draw_idle()
        print(f"  Cap strategy: {label}")

    strategy_combo.bind("<<ComboboxSelected>>", on_strategy_selected)

    def setup_strategy_dropdown(*, refresh_plot: bool = False) -> None:
        names = state.get("cap_strategy_names", [])
        strategy_combo["values"] = names
        if not names:
            strategy_combo.set("")
            strategy_combo.configure(state="disabled")
            return

        strategy_combo.configure(state="readonly")
        active = state.get("cap_strategy", "")
        if active not in names:
            active = pick_cap_strategy(state.get("cap_strategies", {}))
            state["cap_strategy"] = active
            state["cap"] = state["cap_strategies"][active]
            refresh_plot = True
        strategy_combo.set(active)
        reposition_strategy_combo()
        if refresh_plot:
            redraw_time_plots()

    fig_time.canvas.mpl_connect("resize_event", reposition_strategy_combo)
    fig_time.canvas.mpl_connect("draw_event", reposition_strategy_combo)

    hm_im = ax_hm.imshow(
        state["frames_X"][0],
        cmap="RdBu_r",
        vmin=-state["hm_lim"],
        vmax=state["hm_lim"],
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )
    ax_hm.set_xticks(range(state["n_x"]))
    ax_hm.set_yticks(range(state["n_y"]))
    ax_hm.tick_params(labelsize=9)
    ax_hm.set_xlabel("col", fontsize=9)
    ax_hm.set_ylabel("row", fontsize=9)

    rwgb_cmap = build_rwgb_colormap()
    full_vmin, full_vmax = cap_delta_normlims(state["full_frame_X"])
    full_delta_norm_holder[0] = mcolors.TwoSlopeNorm(vmin=full_vmin, vcenter=0, vmax=full_vmax)
    hm_full_im = ax_hm_full.imshow(
        state["full_frame_X"],
        norm=full_delta_norm_holder[0],
        cmap=rwgb_cmap,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )
    ax_hm_full.tick_params(labelsize=7)
    ax_hm_full.set_xlabel("col", fontsize=8)
    ax_hm_full.set_ylabel("row", fontsize=8)
    crop_artists: list = []
    selection_markers: list = []
    selection_markers_full: list = []
    selection_mark_text = [
        ax_hm.text(
            0.5, -0.14, "", transform=ax_hm.transAxes, ha="center", va="top",
            fontsize=8, color="#1b5e20",
        )
    ]
    pixel_inspect_markers: list = []
    pixel_inspect_text = [
        ax_hm.text(
            0.5,
            -0.02,
            "click a pixel to inspect",
            transform=ax_hm.transAxes,
            ha="center",
            va="top",
            fontsize=8,
            color="#666666",
        )
    ]

    def strategy_pixel_rowcols() -> list[tuple[int, int]]:
        n_x = state["n_x"]
        idx = state.get("strategy_pixels", {}).get(state.get("cap_strategy", ""), np.array([]))
        idx = np.asarray(idx, dtype=int)
        return [divmod(int(i), n_x) for i in idx]

    def selected_pixel_bandpass(
        *, clean: bool = False
    ) -> tuple[np.ndarray, np.ndarray] | None:
        sel = state.get("selected_pixel")
        if sel is None:
            return None
        row, col = sel
        t_u = state.get("t_u" if clean else "display_t_u")
        pixels_u = state.get("pixels_u" if clean else "display_pixels_u")
        if t_u is None or pixels_u is None:
            return None
        raw = pixels_u[:, row, col].astype(float)
        bp = bandpass_respecting_gaps(t_u, raw, BP_LOW, BP_HIGH)
        return insert_plot_gap_nans(t_u, bp)

    def active_bandpass_trace(
        *, clean: bool = False
    ) -> tuple[np.ndarray, np.ndarray, str, str]:
        """Return (t, signal, legend label, color) for the active capacitance trace.

        When a heatmap pixel is selected, that pixel replaces the strategy (blue) line.
        """
        series = selected_pixel_bandpass(clean=clean)
        if series is not None:
            t_px, bp_px = series
            row, col = state["selected_pixel"]
            return t_px, bp_px, f"r{row}c{col} bandpassed", C_PIXEL
        strategy_name = state["cap_strategy"]
        return (
            state["t"] if clean else state["display_t"],
            (
                state["cap_strategies"][strategy_name]
                if clean
                else state["display_cap_strategies"][strategy_name]
            ),
            f"{state['cap_strategy']} @ {RESAMPLE_HZ:.0f} Hz",
            C_CAP,
        )

    def plot_active_cap_trace() -> None:
        t_sig, sig, label, color = active_bandpass_trace()
        ax_cap.plot(t_sig, sig, color=color, lw=0.9, label=label, zorder=4)

    def current_heatmap_frame_idx() -> int:
        frames_t_local = state["frames_t"]
        if len(frames_t_local) == 0:
            return 0
        slider = time_slider_ref[0]
        val = float(slider.val) if slider is not None else float(frames_t_local[0])
        return int(np.argmin(np.abs(frames_t_local - val)))

    def update_pixel_inspect_display(*, frame_idx: int | None = None) -> None:
        for artist in pixel_inspect_markers:
            artist.remove()
        pixel_inspect_markers.clear()

        sel = state.get("selected_pixel")
        if sel is None:
            pixel_inspect_text[0].set_text("click a pixel to inspect")
            pixel_inspect_text[0].set_color("#666666")
            return

        row, col = sel
        if frame_idx is None:
            frame_idx = current_heatmap_frame_idx()
        frames_t_local = state["frames_t"]
        frames_X_local = state["frames_X"]
        frame_idx = max(0, min(frame_idx, len(frames_t_local) - 1))
        delta = float(frames_X_local[frame_idx, row, col])
        t_frame = float(frames_t_local[frame_idx])

        pixel_inspect_markers.append(
            ax_hm.scatter(
                col,
                row,
                s=220,
                facecolors="none",
                edgecolors=C_PIXEL,
                linewidths=2.2,
                zorder=8,
                marker="s",
            )
        )
        pixel_inspect_markers.append(
            ax_hm.plot(
                [col],
                [row],
                marker="+",
                color=C_PIXEL,
                markersize=10,
                markeredgewidth=1.6,
                zorder=9,
                linestyle="none",
            )[0]
        )
        pixel_inspect_text[0].set_text(
            f"r{row}c{col}  Δ={delta:.1f}  @ t={t_frame:.2f}s  (right-click to clear)"
        )
        pixel_inspect_text[0].set_color(C_PIXEL)

    def refresh_after_pixel_selection_change(*, frame_idx: int | None = None) -> None:
        """Redraw cap/PSD/inspect UI after selecting or clearing a heatmap pixel."""
        redraw_time_plots(keep_view=True)
        if frame_idx is not None:
            update_pixel_inspect_display(frame_idx=frame_idx)
        fig_time.canvas.draw_idle()

    def select_heatmap_pixel(row: int, col: int) -> None:
        state["selected_pixel"] = (row, col)
        raw = state["pixels_u"][:, row, col].astype(float)
        finite = raw[np.isfinite(raw)]
        frame_idx = current_heatmap_frame_idx()
        if finite.size:
            print(
                f"  Pixel r{row}c{col}: "
                f"Δ now={float(state['frames_X'][frame_idx, row, col]):.1f}  |  "
                f"mean={finite.mean():.1f}  std={finite.std():.1f}  "
                f"min={finite.min():.1f}  max={finite.max():.1f}"
            )
        else:
            print(f"  Pixel r{row}c{col}: no finite samples")
        refresh_after_pixel_selection_change(frame_idx=frame_idx)

    def deselect_heatmap_pixel() -> None:
        if state.get("selected_pixel") is None:
            return
        row, col = state["selected_pixel"]
        state["selected_pixel"] = None
        print(f"  Cleared pixel r{row}c{col} — restored {state.get('cap_strategy', 'strategy')} (blue) trace")
        refresh_after_pixel_selection_change()

    def redraw_pixel_selection() -> None:
        for artist in selection_markers:
            artist.remove()
        selection_markers.clear()
        for artist in selection_markers_full:
            artist.remove()
        selection_markers_full.clear()

        rowcols = strategy_pixel_rowcols()
        y_min, _y_max, x_min, _x_max = state["crop_bounds"]
        for row, col in rowcols:
            selection_markers.append(
                ax_hm.scatter(
                    col, row, s=140, facecolors="none", edgecolors="#39FF14",
                    linewidths=1.8, zorder=6, marker="o",
                )
            )
            selection_markers_full.append(
                ax_hm_full.scatter(
                    x_min + col, y_min + row, s=26, facecolors="none", edgecolors="#39FF14",
                    linewidths=1.1, zorder=6, marker="o",
                )
            )
        n_marked = len(rowcols)
        strategy_label = state.get("cap_strategy", "")
        if n_marked:
            selection_mark_text[0].set_text(f"● {n_marked} px used by \"{strategy_label}\"")
        else:
            selection_mark_text[0].set_text("")

    def redraw_full_frame_heatmap() -> None:
        full_frames = state.get("full_frames_X")
        slider = time_slider_ref[0]
        if (
            state.get("all_fingers_mode")
            and full_frames is not None
            and slider is not None
            and len(full_frames)
        ):
            frames_t_local = state.get("full_frames_t", state["frames_t"])
            idx = int(np.argmin(np.abs(np.asarray(frames_t_local) - float(slider.val))))
            idx = max(0, min(idx, len(full_frames) - 1))
            full_frame_X = full_frames[idx]
            title_time = float(frames_t_local[idx])
            title_note = "slider"
        else:
            full_frame_X = state["full_frame_X"]
            title_time = float(state["full_frame_t"])
            title_note = "mid-recording"
        hm_full_im.set_data(full_frame_X)
        for artist in crop_artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass
        crop_artists.clear()
        session_dir = state.get("session_dir")
        current_idx = int(state.get("region_idx", 0))
        bounds_map = dict(state.get("all_crop_bounds") or {})
        if current_idx not in bounds_map:
            bounds_map[current_idx] = state["crop_bounds"]
        masks_map = dict(state.get("all_region_masks") or {})
        for idx, mask in masks_map.items():
            name = region_label(session_dir, idx) if session_dir is not None else str(idx)
            selected = idx == current_idx
            color = "#39FF14" if selected else finger_color(name)
            rows, cols = np.where(np.asarray(mask, dtype=bool))
            for row, col in zip(rows, cols):
                pixel = Rectangle(
                    (col - 0.5, row - 0.5),
                    1,
                    1,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=0.5,
                    alpha=0.85,
                    zorder=6,
                )
                ax_hm_full.add_patch(pixel)
                crop_artists.append(pixel)
        for idx, (y_min, y_max, x_min, x_max) in bounds_map.items():
            name = region_label(session_dir, idx) if session_dir is not None else str(idx)
            selected = idx == current_idx
            color = "#39FF14" if selected else finger_color(name)
            rect = Rectangle(
                (x_min - 0.5, y_min - 0.5),
                x_max - x_min,
                y_max - y_min,
                facecolor="none",
                edgecolor=color,
                linewidth=1.8 if selected else 1.1,
                linestyle="--",
                zorder=7,
            )
            ax_hm_full.add_patch(rect)
            crop_artists.append(rect)
            crop_artists.append(
                ax_hm_full.text(
                    x_min,
                    max(y_min - 0.4, -0.2),
                    name,
                    fontsize=6.5,
                    color=color,
                    va="bottom",
                    ha="left",
                    zorder=8,
                )
            )
        rows_full, cols_full = full_frame_X.shape
        ax_hm_full.set_xlim(-0.5, cols_full - 0.5)
        ax_hm_full.set_ylim(rows_full - 0.5, -0.5)
        ax_hm_full.set_title(
            f"Full sensor Δ @ t={title_time:.2f} s ({title_note}) · "
            f"[{np.min(full_frame_X):.0f}, {np.max(full_frame_X):.0f}] · "
            "masks + crop boxes = measure regions",
            fontsize=9,
        )
        redraw_pixel_selection()

    vline_time = [ax_cap.axvline(state["frames_t"][0], color="#E53935", lw=1.2, ls="--", alpha=0.85, zorder=5)]
    info_text = [fig_time.text(0.18, 0.02, "", fontsize=8, va="bottom")]

    ax_psd.set_facecolor("#fafafa")
    ax_psd.axvspan(HR_LO_BPM, HR_HI_BPM, color="#e8f5e9", zorder=0)
    psd_t0, psd_t1 = psd_analysis_bounds(
        state["display_t_u"], fixed_window_s=psd_fixed_window_s
    )
    initial_t = state["display_t_u"]
    initial_window = (
        np.isfinite(initial_t) & (initial_t >= psd_t0) & (initial_t <= psd_t1)
    )
    initial_motion_mask = intervals_to_mask(
        initial_t, state.get("motion_intervals", [])
    )
    initial_pixels = state["display_pixels_u"]
    initial_indices = np.asarray(
        state["strategy_pixels"][state["cap_strategy"]], dtype=int
    )
    initial_cap = initial_pixels.reshape(len(initial_pixels), -1)[
        :, initial_indices
    ].mean(axis=1)
    bpm, norm = compute_scorer_psd(
        initial_cap[initial_window], initial_motion_mask[initial_window]
    )
    line_cap_psd = [ax_psd.plot(bpm, norm, color=C_CAP, lw=1.4, label="Cap")[0]]
    hr_cap = dominant_hr(bpm, norm)
    vline_cap_psd = [ax_psd.axvline(hr_cap, color=C_CAP, lw=1, ls="--", alpha=0.7)]
    line_ppg_psd: dict[str, object] = {}
    vline_ppg_psd: dict[str, object] = {}
    for channel_label, channel_ppg in state[
        "display_ppg_raw_channels"
    ].items():
        bpm_ppg, norm_ppg = compute_scorer_psd(
            channel_ppg[initial_window],
            initial_motion_mask[initial_window],
        )
        if len(bpm_ppg) == 0:
            continue
        color_ppg = ppg_channel_color(channel_label)
        line_ppg_psd[channel_label] = ax_psd.plot(
            bpm_ppg,
            norm_ppg,
            color=color_ppg,
            lw=1.4,
            label=channel_label,
        )[0]
        hr_ppg = dominant_hr(bpm_ppg, norm_ppg)
        vline_ppg_psd[channel_label] = ax_psd.axvline(
            hr_ppg, color=color_ppg, lw=1, ls="--", alpha=0.7
        )
    ax_psd.set_xlim(0, 240)
    ax_psd.set_ylim(0, 1.05)
    ax_psd.set_xlabel("Frequency (bpm)")
    ax_psd.set_ylabel("Normalised PSD")
    ax_psd.grid(True, color="#e0e0e0")
    ax_psd.legend(fontsize=8, loc="upper right")
    title_psd = [ax_psd.set_title("", fontsize=9)]

    ax_slider = fig_time.add_axes([0.18, 0.045, 0.70, 0.02])
    ax_slider.set_zorder(150)
    ax_slider.set_navigate(False)
    frames_t = state["frames_t"]
    time_slider = Slider(
        ax_slider,
        "Time (s)",
        float(frames_t[0]),
        float(frames_t[-1]),
        valinit=float(frames_t[0]),
        valstep=max(0.05, float(np.median(np.diff(frames_t))) if len(frames_t) > 1 else 0.1),
    )
    time_slider_ref[0] = time_slider

    def on_time_slider(val: float) -> None:
        frames_t_local = state["frames_t"]
        frames_X_local = state["frames_X"]
        idx = int(np.argmin(np.abs(frames_t_local - val)))
        hm_im.set_data(frames_X_local[idx])
        ax_hm.set_title(
            f"Δ @ t={frames_t_local[idx]:.2f} s  ({idx + 1}/{len(frames_t_local)})",
            fontsize=9,
            pad=4,
        )
        for line in vline_time:
            try:
                line.set_xdata([frames_t_local[idx], frames_t_local[idx]])
            except (ValueError, AttributeError):
                pass
        if state.get("all_fingers_mode"):
            redraw_full_frame_heatmap()
        else:
            redraw_pixel_selection()
        update_pixel_inspect_display(frame_idx=idx)
        fig_time.canvas.draw_idle()

    time_slider.on_changed(on_time_slider)

    setup_strategy_dropdown()
    redraw_time_plots()

    motion_edit_ax = fig_time.add_axes([0.01, 0.032, 0.07, 0.026])
    motion_edit_ax.set_zorder(200)
    motion_edit_ax.set_navigate(False)
    motion_edit_btn = Button(motion_edit_ax, "Edit Motion")
    motion_edit_btn.label.set_fontsize(8)
    motion_edit_button_ref[0] = motion_edit_btn

    motion_reset_ax = fig_time.add_axes([0.09, 0.032, 0.07, 0.026])
    motion_reset_ax.set_zorder(200)
    motion_reset_ax.set_navigate(False)
    motion_reset_btn = Button(motion_reset_ax, "Reset Auto")
    motion_reset_btn.label.set_fontsize(8)

    motion_status_text[0] = fig_time.text(
        0.01,
        0.022,
        "",
        fontsize=7.5,
        va="center",
        ha="left",
        color="#555555",
    )

    def reload_after_motion_edit() -> None:
        session_dir = state["session_dir"]
        automatic_quality_cache.pop(session_dir.resolve(), None)
        load_session_by_index(
            current_file_idx[0], region_idx=current_region_idx[0]
        )
        print(f"  Motion periods → {motion_periods_path(session_dir)}")

    def save_current_manual_motion(
        intervals: list[tuple[float, float]],
    ) -> None:
        duration = float(np.nanmax(state["display_t_u"]))
        normalized = normalize_intervals(intervals, duration_s=duration)
        save_manual_periods(
            state["session_dir"],
            state["region_idx"],
            state["region_name"],
            normalized,
        )
        reload_after_motion_edit()

    def add_motion_period(start: float, stop: float) -> None:
        if not state.get("motion_editing"):
            return
        intervals = list(state.get("motion_intervals", []))
        intervals.append((start, stop))
        save_current_manual_motion(intervals)

    def remove_motion_period_at(elapsed_s: float) -> bool:
        if not state.get("motion_editing"):
            return False
        intervals = list(state.get("motion_intervals", []))
        remaining = [
            interval
            for interval in intervals
            if not (interval[0] <= elapsed_s <= interval[1])
        ]
        if len(remaining) == len(intervals):
            return False
        save_current_manual_motion(remaining)
        return True

    def set_motion_editing(enabled: bool) -> None:
        state["motion_editing"] = bool(enabled)
        if enabled:
            state["quality_editing"] = None
            sync_quality_edit_widgets()
            set_toolbar_pan(False)
        elif state.get("justin_mode", False) and not state.get("quality_editing"):
            set_toolbar_pan(True)
        for selector in motion_selector_ref[0] or []:
            selector.set_active(bool(enabled))
        motion_edit_btn.label.set_text("Done Motion" if enabled else "Edit Motion")
        update_motion_status_text()
        fig_time.canvas.draw_idle()

    def toggle_motion_editing(_event=None) -> None:
        set_motion_editing(not state.get("motion_editing", False))

    def reset_motion_to_automatic(_event=None) -> None:
        clear_manual_periods(state["session_dir"], state["region_idx"])
        reload_after_motion_edit()

    def make_motion_span_handler(axis):
        def handler(start: float, stop: float) -> None:
            if state.get("all_fingers_mode"):
                adopt_finger_view(region_idx_for_axes(axis))
            add_motion_period(start, stop)

        return handler

    def rebuild_motion_selectors() -> None:
        for selector in motion_selector_ref[0] or []:
            selector.set_active(False)
        motion_selector_ref[0] = [
            SpanSelector(
                axis,
                make_motion_span_handler(axis),
                "horizontal",
                useblit=True,
                props={"facecolor": "#d32f2f", "alpha": 0.25},
                button=1,
                minspan=0.1,
                interactive=False,
            )
            for axis in time_span_axes()
        ]
        active = bool(state.get("motion_editing"))
        for selector in motion_selector_ref[0]:
            selector.set_active(active)

    motion_selector_ref[0] = [
        SpanSelector(
            axis,
            add_motion_period,
            "horizontal",
            useblit=True,
            props={"facecolor": "#d32f2f", "alpha": 0.25},
            button=1,
            minspan=0.1,
            interactive=False,
        )
        for axis in (ax_cap, ax_ppg, ax_score)
    ]
    for selector in motion_selector_ref[0]:
        selector.set_active(False)
    motion_edit_btn.on_clicked(toggle_motion_editing)
    motion_reset_btn.on_clicked(reset_motion_to_automatic)
    update_motion_status_text()

    quality_good_edit_ax = fig_time.add_axes([0.01, 0.118, 0.07, 0.028])
    quality_good_edit_ax.set_zorder(200)
    quality_good_edit_ax.set_navigate(False)
    quality_good_edit_btn = Button(quality_good_edit_ax, "Edit Good (1)")
    quality_good_edit_btn.label.set_fontsize(7.5)
    quality_good_button_ref[0] = quality_good_edit_btn

    quality_bad_edit_ax = fig_time.add_axes([0.09, 0.118, 0.07, 0.028])
    quality_bad_edit_ax.set_zorder(200)
    quality_bad_edit_ax.set_navigate(False)
    quality_bad_edit_btn = Button(quality_bad_edit_ax, "Subtract (2)")
    quality_bad_edit_btn.label.set_fontsize(7.5)
    quality_bad_button_ref[0] = quality_bad_edit_btn

    quality_all_good_ax = fig_time.add_axes([0.01, 0.088, 0.07, 0.024])
    quality_all_good_ax.set_zorder(200)
    quality_all_good_ax.set_navigate(False)
    quality_all_good_btn = Button(quality_all_good_ax, "All good")
    quality_all_good_btn.label.set_fontsize(7.5)

    quality_subtract_all_ax = fig_time.add_axes([0.09, 0.088, 0.07, 0.024])
    quality_subtract_all_ax.set_zorder(200)
    quality_subtract_all_ax.set_navigate(False)
    quality_subtract_all_btn = Button(quality_subtract_all_ax, "Subtract all")
    quality_subtract_all_btn.label.set_fontsize(7.5)

    quality_copy_ax = fig_time.add_axes([0.01, 0.062, 0.15, 0.022])
    quality_copy_ax.set_zorder(200)
    quality_copy_ax.set_navigate(False)
    quality_copy_btn = Button(quality_copy_ax, "Copy to fingers")
    quality_copy_btn.label.set_fontsize(7.5)

    quality_period_status_text[0] = fig_time.text(
        0.01,
        0.114,
        "",
        fontsize=7,
        va="center",
        ha="left",
        color="#555555",
    )

    def time_span_axes() -> list:
        if state.get("all_fingers_mode") and finger_cap_axes:
            axes = [axis for _idx, axis in finger_cap_axes + finger_score_axes]
            if state.get("has_ppg"):
                axes.append(ax_ppg)
            return axes
        axes = [ax_cap, ax_score]
        if state.get("has_ppg"):
            axes.append(ax_ppg)
        return axes

    def region_idx_for_axes(axis) -> int:
        for idx, plot_ax in finger_cap_axes + finger_score_axes:
            if plot_ax is axis:
                return int(idx)
        return int(state.get("region_idx", 0))

    def adopt_finger_view(region_idx: int, *, redraw: bool = False) -> None:
        if region_idx == state.get("region_idx"):
            if redraw:
                redraw_time_plots(keep_view=True)
            return
        view = (state.get("finger_views") or {}).get(region_idx)
        if view is None:
            load_session_by_index(current_file_idx[0], region_idx=region_idx)
            return
        current_region_idx[0] = region_idx
        selected = state.get("selected_pixel")
        n_y, n_x = int(view.get("n_y", 0)), int(view.get("n_x", 0))
        if selected is not None:
            prow, pcol = selected
            if not (0 <= prow < n_y and 0 <= pcol < n_x):
                selected = None
        state.update(
            region_idx=view["region_idx"],
            region_name=view["region_name"],
            t=view["t"],
            cap=view["cap"],
            cap_strategies=view["cap_strategies"],
            cap_strategy=view.get("cap_strategy") or state.get("cap_strategy"),
            cap_strategy_names=view.get(
                "cap_strategy_names", list(view.get("cap_strategies", {}))
            ),
            frames_t=view["frames_t"],
            frames_X=view["frames_X"],
            n_y=n_y,
            n_x=n_x,
            hm_lim=view.get("hm_lim", state.get("hm_lim")),
            crop_bounds=view["crop_bounds"],
            t_u=view["t_u"],
            pixels_u=view["pixels_u"],
            strategy_pixels=view["strategy_pixels"],
            pixel_cols=view["pixel_cols"],
            pixel_mask=view.get("pixel_mask"),
            motion_intervals=view.get("motion_intervals", []),
            motion_source=view.get("motion_source", "automatic"),
            display_t=view["display_t"],
            display_cap_strategies=view["display_cap_strategies"],
            display_t_u=view["display_t_u"],
            display_pixels_u=view["display_pixels_u"],
            quality_good=list(view.get("quality_good", [])),
            quality_bad=list(view.get("quality_bad", [])),
            selected_pixel=selected,
        )
        update_region_list_display()
        update_quality_status_text()
        update_quality_period_status_text()
        update_motion_status_text()
        update_suptitle()
        setup_strategy_dropdown()
        if redraw:
            redraw_time_plots(keep_view=True)
        else:
            try:
                hm_lim = float(view.get("hm_lim", 1.0))
                hm_im.set_data(view["frames_X"][0])
                hm_im.set_clim(-hm_lim, hm_lim)
                hm_im.set_extent((-0.5, n_x - 0.5, n_y - 0.5, -0.5))
                ax_hm.set_xlim(-0.5, n_x - 0.5)
                ax_hm.set_ylim(n_y - 0.5, -0.5)
                ax_hm.set_xticks(range(n_x))
                ax_hm.set_yticks(range(n_y))
                redraw_full_frame_heatmap()
                update_pixel_inspect_display()
            except (AttributeError, IndexError, ValueError):
                pass
        fig_time.canvas.draw_idle()

    def quality_spans_for_region(region_idx: int) -> tuple[list, list, str]:
        if region_idx == state.get("region_idx"):
            return (
                list(state.get("quality_good", [])),
                list(state.get("quality_bad", [])),
                str(state.get("region_name", "")),
            )
        view = (state.get("finger_views") or {}).get(region_idx)
        if view is not None:
            return (
                list(view.get("quality_good", [])),
                list(view.get("quality_bad", [])),
                str(view.get("region_name", "")),
            )
        session_dir = state.get("session_dir")
        good, bad = state.get("quality_periods_by_region", {}).get(region_idx, ([], []))
        name = region_label(session_dir, region_idx) if session_dir is not None else f"region_{region_idx}"
        return list(good), list(bad), name

    def sync_quality_edit_widgets() -> None:
        editing = state.get("quality_editing")
        if quality_good_button_ref[0] is not None:
            quality_good_button_ref[0].label.set_text(
                "Done Good (1)" if editing == QUALITY_GOOD else "Edit Good (1)"
            )
        if quality_bad_button_ref[0] is not None:
            quality_bad_button_ref[0].label.set_text(
                "Done Subtract (2)" if editing == QUALITY_BAD else "Subtract (2)"
            )
        update_quality_period_status_text()

    def make_quality_span_handler(axis):
        def handler(start: float, stop: float) -> None:
            if state.get("all_fingers_mode"):
                adopt_finger_view(region_idx_for_axes(axis))
            add_quality_period_span(start, stop)

        return handler

    def rebuild_quality_selectors() -> None:
        for selector in quality_selector_ref[0] or []:
            selector.set_active(False)
        editing = state.get("quality_editing")
        color = (
            C_QUALITY_GOOD
            if editing == QUALITY_GOOD
            else C_QUALITY_BAD
            if editing == QUALITY_BAD
            else "#90A4AE"
        )
        quality_selector_ref[0] = [
            SpanSelector(
                axis,
                make_quality_span_handler(axis),
                "horizontal",
                useblit=False,
                props={"facecolor": color, "alpha": 0.28},
                button=1,
                minspan=0.1,
                interactive=False,
            )
            for axis in time_span_axes()
        ]
        active = editing in (QUALITY_GOOD, QUALITY_BAD)
        for selector in quality_selector_ref[0]:
            selector.set_active(active)

    quality_rebuild_ref[0] = rebuild_quality_selectors

    def set_quality_editing(quality: str | None) -> None:
        state["quality_editing"] = quality
        if quality in (QUALITY_GOOD, QUALITY_BAD):
            if state.get("motion_editing"):
                state["motion_editing"] = False
                for selector in motion_selector_ref[0] or []:
                    selector.set_active(False)
                motion_edit_btn.label.set_text("Edit Motion")
                update_motion_status_text()
            set_toolbar_pan(False)
        elif state.get("justin_mode", False) and not state.get("motion_editing"):
            set_toolbar_pan(True)
        rebuild_quality_selectors()
        sync_quality_edit_widgets()
        fig_time.canvas.draw_idle()

    def toggle_quality_editing(quality: str) -> None:
        current = state.get("quality_editing")
        set_quality_editing(None if current == quality else quality)

    def quality_period_time_bounds() -> tuple[float, float] | None:
        t = np.asarray(state.get("display_t_u", state.get("t", [])), dtype=float)
        if t.size == 0:
            return None
        start = float(np.nanmin(t))
        stop = float(np.nanmax(t))
        if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
            return None
        return start, stop

    def apply_quality_period_span(
        quality: str,
        start: float,
        stop: float,
        *,
        region_idx: int | None = None,
    ) -> None:
        idx = int(state.get("region_idx", 0) if region_idx is None else region_idx)
        good, bad, name = quality_spans_for_region(idx)
        duration = float(np.nanmax(state.get("display_t_u", [stop])))
        duration = max(
            duration,
            float(start),
            float(stop),
            *(float(end) for _s, end in good),
            *(float(end) for _s, end in bad),
        )
        good, bad = add_quality_period(
            good,
            bad,
            quality,
            start,
            stop,
            duration_s=duration,
        )
        persist_quality_periods(
            region_idx=idx,
            region_name=name,
            good=good,
            bad=bad,
        )
        lo, hi = min(start, stop), max(start, stop)
        if quality == QUALITY_GOOD:
            print(f"  Marked {lo:.1f}–{hi:.1f}s good [{name}]")
        else:
            print(f"  Subtracted {lo:.1f}–{hi:.1f}s from good [{name}]")
        redraw_time_plots(keep_view=True)
        fig_time.canvas.draw_idle()

    def add_quality_period_span(start: float, stop: float) -> None:
        quality = state.get("quality_editing")
        if quality not in (QUALITY_GOOD, QUALITY_BAD):
            return
        apply_quality_period_span(quality, start, stop)

    def remove_quality_period_at_time(
        elapsed_s: float, *, region_idx: int | None = None
    ) -> bool:
        if state.get("quality_editing") not in (QUALITY_GOOD, QUALITY_BAD):
            return False
        idx = int(state.get("region_idx", 0) if region_idx is None else region_idx)
        good, bad, name = quality_spans_for_region(idx)
        good, bad, removed = remove_quality_period_at(
            good,
            bad,
            elapsed_s,
            quality=state.get("quality_editing"),
        )
        if not removed:
            return False
        persist_quality_periods(
            region_idx=idx,
            region_name=name,
            good=good,
            bad=bad,
        )
        print(f"  Removed a good mark at {elapsed_s:.1f}s [{name}]")
        redraw_time_plots(keep_view=True)
        fig_time.canvas.draw_idle()
        return True

    def clear_quality_periods(_event=None) -> None:
        if not state.get("quality_good") and not state.get("quality_bad"):
            return
        state["quality_good"] = []
        state["quality_bad"] = []
        persist_quality_periods()
        print("  Cleared good/bad period marks")
        redraw_time_plots(keep_view=True)
        fig_time.canvas.draw_idle()

    def mark_all_quality_good(_event=None) -> None:
        bounds = quality_period_time_bounds()
        if bounds is None:
            print("  No signal time range to mark good")
            return
        apply_quality_period_span(QUALITY_GOOD, bounds[0], bounds[1])

    def subtract_all_quality_periods(_event=None) -> None:
        # Clear stored marks instead of subtracting display_t_u. Copied / All-good
        # spans can extend past this finger's display time, and clipping the cut
        # to display_t_u leaves a leftover interval that still counts as 1G.
        if not state.get("quality_good") and not state.get("quality_bad"):
            print("  No good periods to subtract")
            return
        clear_quality_periods()

    def copy_quality_periods_to_other_fingers(_event=None) -> None:
        session_dir = state.get("session_dir")
        if session_dir is None:
            return
        good = list(state.get("quality_good", []))
        bad = list(state.get("quality_bad", []))
        if not good and not bad:
            print("  No good/bad periods on this region to copy")
            return
        persist_quality_periods()
        source_idx = int(state.get("region_idx", 0))
        source_name = state.get("region_name", f"region_{source_idx}")
        dest_indices: list[int] = []
        dest_names: dict[int, str] = {}
        for idx in range(region_count(session_dir)):
            dest_names[idx] = region_label(session_dir, idx)
            if idx == source_idx or region_kind(session_dir, idx) == "palm":
                continue
            dest_indices.append(idx)
        if not dest_indices:
            print("  No other finger regions to copy to")
            return
        written = copy_quality_periods_to_regions(
            session_dir, source_idx, dest_indices, dest_names
        )
        state["quality_periods_by_region"] = load_all_region_quality_periods(session_dir)
        for idx, view in (state.get("finger_views") or {}).items():
            good_copy, bad_copy = state["quality_periods_by_region"].get(idx, ([], []))
            view["quality_good"] = list(good_copy)
            view["quality_bad"] = list(bad_copy)
        update_region_list_display()
        if state.get("all_fingers_mode"):
            redraw_time_plots(keep_view=True)
        dest_label = ", ".join(dest_names[idx] for idx in written)
        print(
            f"  Copied {len(good)} good / {len(bad)} bad period(s) from "
            f"{source_name} → {dest_label}"
        )

    quality_good_edit_btn.on_clicked(lambda _event=None: toggle_quality_editing(QUALITY_GOOD))
    quality_bad_edit_btn.on_clicked(lambda _event=None: toggle_quality_editing(QUALITY_BAD))
    quality_all_good_btn.on_clicked(mark_all_quality_good)
    quality_subtract_all_btn.on_clicked(subtract_all_quality_periods)
    quality_copy_btn.on_clicked(copy_quality_periods_to_other_fingers)
    rebuild_quality_selectors()
    rebuild_motion_selectors()
    update_quality_period_status_text()

    autocorr_selection_updating = [False]

    def update_autocorr_selection_for_view(x0: float, x1: float) -> None:
        """Reselect one fixed pixel set from the visible interval."""
        if (
            autocorr_selection_updating[0]
            or state.get("cap_strategy") != AUTOCORR_CAP_STRATEGY
            or state.get("selected_pixel") is not None
        ):
            return
        bounds = tuple(sorted((float(x0), float(x1))))
        previous = state.get("autocorr_selection_bounds")
        if previous is not None and np.allclose(previous, bounds, atol=1e-3):
            return

        autocorr_selection_updating[0] = True
        try:
            pixel_cols = state["pixel_cols"]
            display_pixels = state["display_pixels_u"].reshape(
                len(state["display_pixels_u"]), -1
            )
            display_strategies: dict[str, np.ndarray] = {}
            selected_pixels: dict[str, np.ndarray] = {}
            add_cpg_autocorrelation_strategy(
                display_strategies,
                selected_pixels,
                pd.DataFrame(display_pixels, columns=pixel_cols),
                pixel_cols,
                state["display_t_u"],
                state.get("pixel_mask"),
                state["n_y"],
                state["n_x"],
                selection_bounds=bounds,
            )
            top_idx = selected_pixels[AUTOCORR_CAP_STRATEGY]

            clean_pixels = state["pixels_u"].reshape(len(state["pixels_u"]), -1)
            clean_signal = np.column_stack(
                [
                    bandpass_respecting_gaps(
                        state["t_u"], clean_pixels[:, idx], BP_LOW, BP_HIGH
                    )
                    for idx in top_idx
                ]
            ).mean(axis=1)
            _, clean_plot = insert_plot_gap_nans(state["t_u"], clean_signal)
            _, display_plot = insert_plot_gap_nans(
                state["display_t_u"],
                display_strategies[AUTOCORR_CAP_STRATEGY],
            )
            state["strategy_pixels"][AUTOCORR_CAP_STRATEGY] = top_idx
            state["cap_strategies"][AUTOCORR_CAP_STRATEGY] = clean_plot
            state["display_cap_strategies"][AUTOCORR_CAP_STRATEGY] = display_plot
            state["cap"] = clean_plot
            state["autocorr_selection_bounds"] = bounds
            refresh_after_pixel_selection_change()
            redraw_pixel_selection()
        finally:
            autocorr_selection_updating[0] = False

    def update_psd(_ax) -> None:
        x0, x1 = ax_cap.get_xlim()
        update_autocorr_selection_for_view(x0, x1)
        t0, t1 = psd_analysis_bounds(
            state["t"],
            fixed_window_s=psd_fixed_window_s,
            visible=(x0, x1),
        )
        redraw_psd_for_window(t0, t1)

    def on_sidebar_click(event) -> None:
        if event.x is None or event.y is None:
            return

        span_axes = tuple(time_span_axes())
        if (
            state.get("motion_editing")
            and event.button == 3
            and event.inaxes in span_axes
            and event.xdata is not None
        ):
            if state.get("all_fingers_mode"):
                adopt_finger_view(region_idx_for_axes(event.inaxes))
            remove_motion_period_at(float(event.xdata))
            return

        if (
            state.get("quality_editing") in (QUALITY_GOOD, QUALITY_BAD)
            and event.button == 3
            and event.inaxes in span_axes
            and event.xdata is not None
        ):
            idx = region_idx_for_axes(event.inaxes)
            if state.get("all_fingers_mode"):
                adopt_finger_view(idx)
            remove_quality_period_at_time(float(event.xdata), region_idx=idx)
            return

        if (
            state.get("all_fingers_mode")
            and event.button == 1
            and event.inaxes is not None
        ):
            for idx, plot_ax in finger_cap_axes + finger_score_axes:
                if event.inaxes is plot_ax and idx != state.get("region_idx"):
                    adopt_finger_view(idx)
                    break

        if (
            event_in_axes(fig_time, ax_hm_full, event)
            and event.xdata is not None
            and event.ydata is not None
            and event.button == 1
        ):
            col = int(round(event.xdata))
            row = int(round(event.ydata))
            for idx, (y_min, y_max, x_min, x_max) in (state.get("all_crop_bounds") or {}).items():
                if y_min <= row < y_max and x_min <= col < x_max:
                    if idx != state.get("region_idx"):
                        if idx in (state.get("finger_views") or {}):
                            adopt_finger_view(idx)
                        else:
                            load_region_by_index(idx)
                    local_row, local_col = row - y_min, col - x_min
                    if 0 <= local_row < state["n_y"] and 0 <= local_col < state["n_x"]:
                        select_heatmap_pixel(local_row, local_col)
                    return

        if event_in_axes(fig_time, ax_hm, event) and event.xdata is not None and event.ydata is not None:
            col = int(round(event.xdata))
            row = int(round(event.ydata))
            if not (0 <= row < state["n_y"] and 0 <= col < state["n_x"]):
                return
            if event.button == 1:
                select_heatmap_pixel(row, col)
            elif event.button == 3 and state.get("selected_pixel") == (row, col):
                deselect_heatmap_pixel()
            return

        if event.button != 1:
            return

        if event_in_axes(fig_time, session_list_ax, event):
            y = event_ydata(session_list_ax, event)
            if y is None:
                return
            rows = visible_file_rows()
            row_index = hit_list_row(
                y,
                max_visible=MAX_VISIBLE_SESSIONS,
                scroll_offset=file_scroll_offset[0],
                total=len(rows),
            )
            if row_index is None:
                return
            kind, path, file_idx = rows[row_index]
            if kind == "root":
                expanded_roots[path] = not expanded_roots[path]
                update_file_list_display()
            elif file_idx is not None and file_idx != current_file_idx[0]:
                load_session_by_index(file_idx)
            return

        if event_in_axes(fig_time, region_list_ax, event):
            y = event_ydata(region_list_ax, event)
            if y is None:
                return
            session_dir = available_folders[current_file_idx[0]]
            num_regions = region_count(session_dir)
            region_idx = hit_region_row(y, num_regions, max_visible=MAX_VISIBLE_REGIONS)
            if region_idx is not None and region_idx != current_region_idx[0]:
                load_region_by_index(region_idx)

    def on_sidebar_scroll(event) -> None:
        if not event_in_axes(fig_time, session_list_ax, event):
            return
        step = 3
        if event.button == "up":
            file_scroll_offset[0] = max(0, file_scroll_offset[0] - step)
        elif event.button == "down":
            max_offset = max(
                0, len(visible_file_rows()) - MAX_VISIBLE_SESSIONS
            )
            file_scroll_offset[0] = min(max_offset, file_scroll_offset[0] + step)
        else:
            return
        update_file_list_display()

    def on_justin_scroll(event) -> None:
        """Zoom the shared time axis around the cursor when Justin mode is enabled."""
        if not state.get("justin_mode", False):
            return
        if event.inaxes not in tuple(time_span_axes()) or event.xdata is None:
            return
        if event.button not in ("up", "down"):
            return

        t = np.asarray(state["t"], dtype=float)
        full_left, full_right = float(np.nanmin(t)), float(np.nanmax(t))
        full_span = full_right - full_left
        if full_span <= 0:
            return

        left, right = sorted(ax_cap.get_xlim())
        span = right - left
        scale = 0.8 if event.button == "up" else 1.25
        min_span = max(full_span * 1e-4, 0.01)
        new_span = min(full_span, max(min_span, span * scale))
        cursor = float(event.xdata)

        if new_span >= full_span:
            new_left, new_right = full_left, full_right
        else:
            cursor_fraction = (cursor - left) / span if span > 0 else 0.5
            new_left = cursor - cursor_fraction * new_span
            new_right = new_left + new_span
            if new_left < full_left:
                new_right += full_left - new_left
                new_left = full_left
            if new_right > full_right:
                new_left -= new_right - full_right
                new_right = full_right

        ax_cap.set_xlim(new_left, new_right)
        fig_time.canvas.draw_idle()

    def on_key(event) -> None:
        if event.key == "up":
            load_session_by_index(current_file_idx[0] - 1)
        elif event.key == "down":
            load_session_by_index(current_file_idx[0] + 1)
        elif event.key == "[":
            change_region(-1)
        elif event.key == "]":
            change_region(1)
        elif event.key == "g":
            set_current_region_quality(QUALITY_GOOD)
        elif event.key == "b":
            set_current_region_quality(QUALITY_BAD)
        elif event.key == "u":
            set_current_region_quality(None)
        elif event.key == "1":
            toggle_quality_editing(QUALITY_GOOD)
        elif event.key == "2":
            toggle_quality_editing(QUALITY_BAD)
        elif event.key == "x":
            clear_quality_periods()
        elif event.key == "m":
            toggle_motion_editing()
        elif event.key == "h":
            print_help()

    ax_cap.callbacks.connect("xlim_changed", update_psd)
    ax_score.callbacks.connect("xlim_changed", update_psd)

    def on_nav_release(event) -> None:
        """Guarantee a PSD refresh at the end of every pan/zoom gesture."""
        if event.inaxes in tuple(time_span_axes()):
            update_psd(None)

    fig_time.canvas.mpl_connect("button_release_event", on_nav_release)

    label_box_ax = fig_time.add_axes([0.18, 0.015, 0.40, 0.035])
    label_box_ax.set_zorder(200)
    label_box_ax.set_navigate(False)
    label_box = TextBox(label_box_ax, "Label activity: ", initial="")
    label_box.label.set_fontsize(8)

    label_btn_ax = fig_time.add_axes([0.59, 0.015, 0.08, 0.035])
    label_btn_ax.set_zorder(200)
    label_btn_ax.set_navigate(False)
    label_btn = Button(label_btn_ax, "Add Label")
    label_btn.label.set_fontsize(8)

    quality_good_ax = fig_time.add_axes([0.68, 0.015, 0.06, 0.035])
    quality_good_ax.set_zorder(200)
    quality_good_ax.set_navigate(False)
    quality_good_btn = Button(quality_good_ax, "Good")
    quality_good_btn.label.set_fontsize(8)

    quality_bad_ax = fig_time.add_axes([0.75, 0.015, 0.06, 0.035])
    quality_bad_ax.set_zorder(200)
    quality_bad_ax.set_navigate(False)
    quality_bad_btn = Button(quality_bad_ax, "Bad")
    quality_bad_btn.label.set_fontsize(8)

    quality_clear_ax = fig_time.add_axes([0.82, 0.015, 0.06, 0.035])
    quality_clear_ax.set_zorder(200)
    quality_clear_ax.set_navigate(False)
    quality_clear_btn = Button(quality_clear_ax, "Clear")
    quality_clear_btn.label.set_fontsize(8)

    justin_ax = fig_time.add_axes([0.045, 0.012, 0.08, 0.03])
    justin_ax.set_zorder(200)
    justin_ax.set_navigate(False)
    justin_checkbox = CheckButtons(justin_ax, ["justin"], [False])
    justin_checkbox.labels[0].set_fontsize(9)
    state["justin_mode"] = False

    def set_toolbar_pan(enabled: bool) -> None:
        toolbar = getattr(fig_time.canvas.manager, "toolbar", None)
        if toolbar is None:
            return
        pan_active = "pan" in str(getattr(toolbar, "mode", "")).lower()
        if enabled != pan_active:
            toolbar.pan()

    def toggle_justin(_label: str) -> None:
        enabled = bool(justin_checkbox.get_status()[0])
        state["justin_mode"] = enabled
        set_toolbar_pan(
            enabled
            and not state.get("motion_editing", False)
            and not state.get("quality_editing")
        )

    justin_checkbox.on_clicked(toggle_justin)

    all_fingers_ax = fig_time.add_axes([0.125, 0.008, 0.14, 0.032])
    all_fingers_ax.set_zorder(200)
    all_fingers_ax.set_navigate(False)
    all_fingers_checkbox = CheckButtons(
        all_fingers_ax, ["all fingers"], [bool(state.get("all_fingers_mode"))]
    )
    all_fingers_checkbox.labels[0].set_fontsize(8)

    def rebind_heatmap_artists() -> None:
        nonlocal hm_im, hm_full_im
        selection_markers.clear()
        selection_markers_full.clear()
        pixel_inspect_markers.clear()
        crop_artists.clear()
        vline_time.clear()
        hm_im = ax_hm.imshow(
            state["frames_X"][0],
            cmap="RdBu_r",
            vmin=-state["hm_lim"],
            vmax=state["hm_lim"],
            origin="upper",
            interpolation="nearest",
            aspect="equal",
        )
        ax_hm.set_xticks(range(state["n_x"]))
        ax_hm.set_yticks(range(state["n_y"]))
        ax_hm.tick_params(labelsize=9)
        ax_hm.set_xlabel("col", fontsize=9)
        ax_hm.set_ylabel("row", fontsize=9)
        try:
            selection_mark_text[0].remove()
        except (ValueError, NotImplementedError):
            pass
        selection_mark_text[0] = ax_hm.text(
            0.5, -0.14, "", transform=ax_hm.transAxes, ha="center", va="top",
            fontsize=8, color="#1b5e20",
        )
        try:
            pixel_inspect_text[0].remove()
        except (ValueError, NotImplementedError):
            pass
        pixel_inspect_text[0] = ax_hm.text(
            0.5,
            -0.02,
            "click a pixel to inspect",
            transform=ax_hm.transAxes,
            ha="center",
            va="top",
            fontsize=8,
            color="#666666",
        )
        vmin, vmax = cap_delta_normlims(state["full_frame_X"])
        full_delta_norm_holder[0] = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        hm_full_im = ax_hm_full.imshow(
            state["full_frame_X"],
            norm=full_delta_norm_holder[0],
            cmap=rwgb_cmap,
            origin="upper",
            interpolation="nearest",
            aspect="equal",
        )
        ax_hm_full.tick_params(labelsize=7)
        ax_hm_full.set_xlabel("col", fontsize=8)
        ax_hm_full.set_ylabel("row", fontsize=8)
        ax_cap.callbacks.connect("xlim_changed", update_psd)
        if not state.get("all_fingers_mode"):
            ax_score.callbacks.connect("xlim_changed", update_psd)
        rebuild_quality_selectors()
        rebuild_motion_selectors()
        reposition_strategy_combo()

    def toggle_all_fingers(_label: str) -> None:
        enabled = bool(all_fingers_checkbox.get_status()[0])
        if enabled == bool(state.get("all_fingers_mode")):
            return
        state["all_fingers_mode"] = enabled
        print("  All-fingers mode: on" if enabled else "  All-fingers mode: off")
        apply_loaded_data(
            state["session_dir"],
            int(state.get("region_idx", 0)),
            cap_strategy=state.get("cap_strategy"),
        )
        current_region_idx[0] = state["region_idx"]
        build_main_plot_axes()
        rebind_heatmap_artists()
        setup_strategy_dropdown()
        redraw_time_plots()
        update_quality_status_text()
        update_motion_status_text()
        update_quality_period_status_text()
        update_region_list_display()
        fig_time.canvas.draw_idle()

    all_fingers_checkbox.on_clicked(toggle_all_fingers)

    quality_status_text[0] = fig_time.text(
        0.89,
        0.032,
        "",
        fontsize=8,
        va="center",
        ha="left",
        color="#555555",
    )

    def add_activity_label(_event=None) -> None:
        text = label_box.text.strip()
        if not text:
            return
        elapsed = float(time_slider.val) + float(state.get("t_origin", 0.0))
        labels = state.setdefault("activity_labels", [])
        labels.append((elapsed, text))
        labels.sort(key=lambda item: item[0])
        label_box.set_val("")
        persist_session_labels()
        redraw_activity_label_markers()
        fig_time.canvas.draw_idle()
        print(f"  Label @ t={elapsed:.2f}s: {text}")

    label_box.on_submit(add_activity_label)
    label_btn.on_clicked(add_activity_label)
    quality_good_btn.on_clicked(lambda _event=None: set_current_region_quality(QUALITY_GOOD))
    quality_bad_btn.on_clicked(lambda _event=None: set_current_region_quality(QUALITY_BAD))
    quality_clear_btn.on_clicked(lambda _event=None: set_current_region_quality(None))
    update_quality_status_text()

    fig_time.canvas.mpl_connect("button_press_event", on_sidebar_click)
    fig_time.canvas.mpl_connect("scroll_event", on_sidebar_scroll)
    fig_time.canvas.mpl_connect("scroll_event", on_justin_scroll)
    fig_time.canvas.mpl_connect("key_press_event", on_key)
    scroll_file_list_to_selection(pin_near_top=True)
    update_file_list_display()
    update_region_list_display()
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
