#!/usr/bin/env python3
"""Visualize OnePlus Pad capacitance session recordings (measure2-style UI).

Session folders contain capacitance.csv in the wide layout (one row per frame):
  timestamp_ms, elapsed_s, frame, raw0..rawN-1, delta0..deltaN-1
where N = ROWS*COLS and flat index k maps to (row, col) = (k // COLS, k % COLS).
Legacy long-format files (one row per pixel) are still read transparently.
See oneplus_capacitance.load_capacitance_session.

Keyboard shortcuts:
  Space  — play / pause animation
  d / a  — next / previous frame
  Up/Down — previous / next session in file list
  Left click   — select region (flood fill from click)
  Right click  — deselect region at click
  s      — save selected regions
  [ / ]  — mark global save range start / end at current frame
           (or click "Global Start [" / "Global End ]" buttons)
  Amber timeline bands mark stale (bit-identical) frames.
  { / }  — mark bad period start / end to exclude from the global range
           (or click "Bad Start {" / "Bad End }" buttons)
  x      — remove the last bad-period exclusion
  \\     — reset global range and all bad-period exclusions
           (or click the "Reset" button)
  c      — clear selection
  u      — undo last region
  p      — print region statistics
  + / -  — increase / decrease flood-fill tolerance (over heatmap)
  h      — help

The session sidebar groups recordings under expandable ``cap-log`` and
``user-study`` directory rows, plus OnePlus 8 Pro and Pixel 4 session
folders when those trees contain recordings, matching ``oneplus_view.py``.

Usage:
  python3 measure_oneplus.py
  python3 measure_oneplus.py --f data_oneplus/cap_log/session_20260616_200140
  python3 measure_oneplus.py --path user-study --name ashee-1
  python3 measure_oneplus.py data_oneplus/user-study/ashee-1
  python3 measure_oneplus.py device-phone-pixel4/data_pixel4/user-study/siqi-1
  python3 measure_oneplus.py device-phone-oneplus8pro/data/user-study/siqi-1
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, Slider, TextBox
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import ndimage

from oneplus_capacitance import CAP_LOG_DIR, COLS, REPO_ROOT, ROWS, load_capacitance_session
from oneplus_perfusion_map import load_camera_ppg
from oneplus_strategies import align_cap_ppg_to_wall_clock, analyze_staleness, print_staleness_report
from recording_quality import stale_frame_mask
from region_stats import (
    FINGER_DEFAULT_NAMES,
    calculate_region_stats,
    calculate_summary_stats,
    default_finger_name,
    is_palm_mask,
    print_region_stats,
    print_summary_stats,
)
from activity_labels import (
    draw_label_markers,
    labels_path_for_session,
    load_activity_labels,
    resolve_labels_path,
    save_activity_labels,
    sync_metadata_labels,
)
from regions_io import (
    DEFAULT_PATCH_SIZE,
    detect_named_touch_regions,
    finalize_region_names,
    is_manual_regions_npz,
    load_saved_regions,
    mean_abs_footprint,
    sanitize_region_name,
    save_regions_npz,
)
from regions_save_periods import (
    REGIONS_FILENAME,
    exclude_periods_csv_frames,
    frame_indices_for_periods,
    good_slices_after_excludes,
    load_regions_npz,
    periods_from_draft_ranges,
    save_periods_array_slices,
    save_periods_csv_frames,
)

PPG_YLIM_SKIP_START_S = 20.0
PPG_YLIM_SKIP_END_S = 10.0
DEFAULT_DATA_DIR = CAP_LOG_DIR
USER_STUDY_DIRNAME = "user-study"
MIN_PATCH_SIZE = 4
MAX_PATCH_SIZE = 24
DISPLAY_ROWS = ROWS  # 38
DISPLAY_COLS = COLS  # 54
COLOR_MIN = -800.0
COLOR_MAX = 800.0
CAP_FILENAME = "capacitance.csv"
C_STALE = "#FFB300"
# Named slots in the side panel. Enough for five fingers plus palm/thenar
# regions; extra regions beyond this use auto names (region_N / palm_N).
MAX_FINGER_SLOTS = 8

# Figure layout — controls on the left, finger-name panel on the right
LAYOUT = {
    "heatmap": [0.22, 0.34, 0.48, 0.62],
    "diff_plot": [0.22, 0.24, 0.48, 0.08],
    "time_plot": [0.22, 0.16, 0.48, 0.06],
    "file_list": [0.02, 0.38, 0.17, 0.58],
    "scrollbar": [0.19, 0.38, 0.01, 0.58],
    "btn_play": [0.02, 0.29, 0.18, 0.065],
    "btn_labels": [0.02, 0.21, 0.18, 0.065],
    "btn_save": [0.02, 0.13, 0.18, 0.065],
    "btn_clear": [0.02, 0.05, 0.18, 0.065],
    "slider_patch": [0.22, 0.05, 0.48, 0.045],
    "btn_mark_start": [0.22, 0.005, 0.115, 0.04],
    "btn_mark_end": [0.338, 0.005, 0.115, 0.04],
    "btn_bad_start": [0.456, 0.005, 0.115, 0.04],
    "btn_bad_end": [0.574, 0.005, 0.115, 0.04],
    "btn_reset_range": [0.692, 0.005, 0.115, 0.04],
    "region_panel": [0.84, 0.34, 0.14, 0.62],
}


def register_widget_axis(ax: plt.Axes, widget_axes: set[plt.Axes]) -> plt.Axes:
    """Raise widget axes above plots so clicks hit buttons/slider."""
    ax.set_zorder(100)
    ax.set_navigate(False)
    ax.set_facecolor("#ececec")
    widget_axes.add(ax)
    return ax


def event_on_widget(event, widget_axes: set[plt.Axes], fig: plt.Figure) -> bool:
    """True if click is inside any widget axis (figure-coord fallback for macOS)."""
    if event.inaxes in widget_axes:
        return True
    if event.x is None or event.y is None:
        return False
    fx, fy = fig.transFigure.inverted().transform((event.x, event.y))
    for wax in widget_axes:
        pos = wax.get_position()
        if pos.x0 <= fx <= pos.x1 and pos.y0 <= fy <= pos.y1:
            return True
    return False


def style_button(btn: Button) -> None:
    btn.color = "#d8e8f8"
    btn.hovercolor = "#b8d4f0"
    btn.label.set_fontsize(10)


def build_rwgb_colormap() -> ListedColormap:
    colors = []
    center = 128
    for i in range(256):
        if i < center:
            ratio = i / center
            curved = ratio**0.45
            intensity = int(curved * 255)
            colors.append((intensity / 255, 1.0, intensity / 255))
        else:
            ratio = (i - center) / (255 - center)
            intensity = int((1 - ratio) * 255)
            colors.append((1.0, intensity / 255, intensity / 255))
    return ListedColormap(colors)


def natural_sort_key(text: str) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def find_session_folders(data_dir: Path) -> list[Path]:
    """Folders that contain capacitance.csv — names need not start with session_."""
    folders: list[Path] = []
    if not data_dir.exists():
        return folders
    for item in sorted(data_dir.iterdir(), key=lambda p: natural_sort_key(p.name)):
        if item.is_dir() and (item / CAP_FILENAME).is_file():
            folders.append(item.resolve())
    return folders


def resolve_data_dir(path: str | Path | None) -> Path:
    """Resolve a scan root; relative ``--path`` values live under data_oneplus."""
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
    """OnePlus 8 Pro / Pixel 4 folders that already have capacitance sessions."""
    roots: list[Path] = []
    for parent in _EXTRA_DEVICE_DATA_PARENTS:
        if not parent.is_dir():
            continue
        for child in sorted(parent.iterdir(), key=lambda path: natural_sort_key(path.name)):
            if child.is_dir() and find_session_folders(child):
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
    if resolved == (Path(DEFAULT_DATA_DIR).parent / USER_STUDY_DIRNAME).resolve():
        return "user-study"
    device = device_sidebar_label(resolved)
    if device is None:
        return resolved.name
    same_device = [item for item in all_roots if device_sidebar_label(item) == device]
    if len(same_device) <= 1:
        return device
    return f"{device}/{resolved.name}"


def browser_data_roots(selected: Path | None = None) -> list[Path]:
    """Pad roots, OnePlus 8 Pro / Pixel 4 session folders, plus a custom root."""
    roots = [
        Path(DEFAULT_DATA_DIR).resolve(),
        (Path(DEFAULT_DATA_DIR).parent / USER_STUDY_DIRNAME).resolve(),
    ]
    for extra in extra_device_data_roots():
        if extra not in roots:
            roots.append(extra)
    if selected is not None and selected.resolve() not in roots:
        roots.append(selected.resolve())
    return roots


def scan_data_roots(roots: list[Path]) -> tuple[dict[Path, list[Path]], list[Path]]:
    """Sessions grouped by root, plus one flat list in sidebar order."""
    by_root = {root: find_session_folders(root) for root in roots}
    flat: list[Path] = []
    for root in roots:
        for folder in by_root[root]:
            if folder not in flat:
                flat.append(folder)
    return by_root, flat


def canonical_session_folder(folders: list[Path], folder: Path) -> Path:
    """Return the folders entry that matches folder (by resolved path)."""
    resolved = folder.resolve()
    for entry in folders:
        if entry.resolve() == resolved:
            return entry
    raise ValueError(f"{folder} is not in list")


def load_session(session_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load delta frames and timing arrays.

    Returns:
        frames: (T, DISPLAY_ROWS, DISPLAY_COLS) float32
        elapsed_s: (T,) seconds since recording start
        timestamp_ms: (T,) wall-clock ms per frame
        frame_ids: (T,) CSV ``frame`` column values aligned with ``frames``
    """
    csv_path = session_dir / CAP_FILENAME
    session = load_capacitance_session(csv_path)
    return (
        session.delta.astype(np.float32, copy=False),
        session.elapsed_s.astype(np.float64),
        session.timestamp_ms.astype(np.int64),
        session.frame_ids.astype(np.int64),
    )


def clamp_extreme_values(data: np.ndarray, lower_limit: float = -2000.0, upper_limit: float = 2000.0) -> np.ndarray:
    clamped = data.copy()
    clamped[(clamped < lower_limit) | (clamped > upper_limit)] = 0
    return clamped


def flood_fill_region(data: np.ndarray, seed_y: int, seed_x: int, tolerance: float) -> np.ndarray | None:
    """Magic-wand select from seed pixel. tolerance≈0 selects only the clicked cell."""
    data_clamped = clamp_extreme_values(data)
    h, w = data_clamped.shape
    if seed_y < 0 or seed_y >= h or seed_x < 0 or seed_x >= w:
        return None

    mask = np.zeros((h, w), dtype=bool)
    if tolerance < 0.01:
        mask[seed_y, seed_x] = True
        return mask

    seed_value = data_clamped[seed_y, seed_x]
    to_check = [(seed_y, seed_x)]
    checked: set[tuple[int, int]] = set()
    while to_check:
        y, x = to_check.pop()
        if (y, x) in checked:
            continue
        if y < 0 or y >= h or x < 0 or x >= w:
            continue
        checked.add((y, x))
        if abs(data_clamped[y, x] - seed_value) <= tolerance:
            mask[y, x] = True
            to_check.extend(
                [(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1),
                 (y + 1, x + 1), (y + 1, x - 1), (y - 1, x + 1), (y - 1, x - 1)]
            )
    return mask


def separate_regions(mask: np.ndarray) -> list[np.ndarray]:
    structure = np.ones((3, 3), dtype=bool)
    labeled, num_features = ndimage.label(mask, structure=structure)
    return [(labeled == i) for i in range(1, num_features + 1)]


def regions_touch(a: np.ndarray, b: np.ndarray) -> bool:
    """True if two masks overlap or share an 8-connected edge/corner."""
    if np.any(a & b):
        return True
    structure = np.ones((3, 3), dtype=bool)
    return bool(np.any(ndimage.binary_dilation(a, structure=structure) & b))


def default_region_name(index: int, count: int | None = None) -> str:
    if count is None:
        count = len(FINGER_DEFAULT_NAMES)
    return default_finger_name(index, count)


def compute_frame_diffs(frames: np.ndarray) -> np.ndarray:
    if frames.shape[0] < 2:
        return np.array([], dtype=np.float32)
    diffs = []
    for i in range(frames.shape[0] - 1):
        diffs.append(float(np.max(np.abs(frames[i + 1] - frames[i]))))
    return np.asarray(diffs, dtype=np.float32)


def timeline_xlim(elapsed_s: np.ndarray) -> tuple[float, float]:
    if len(elapsed_s) == 0:
        return 0.0, 1.0
    if len(elapsed_s) == 1:
        return float(elapsed_s[0]), float(elapsed_s[0]) + 1.0
    return float(elapsed_s[0]), float(elapsed_s[-1])


def load_session_ppg(
    session_dir: Path,
    timestamp_ms: np.ndarray,
    elapsed_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return aligned (t_s, green) PPG samples, or None if no PPG file."""
    try:
        ppg_df = load_camera_ppg(session_dir, channel="green")
    except (FileNotFoundError, ValueError):
        return None
    _, ppg_df = align_cap_ppg_to_wall_clock(timestamp_ms, elapsed_s, ppg_df)
    t = ppg_df["t_s"].to_numpy(dtype=np.float64)
    v = ppg_df["value"].to_numpy(dtype=np.float64)
    mask = np.isfinite(t) & np.isfinite(v)
    if not mask.any():
        return None
    return t[mask], v[mask]


def ppg_y_limits(
    ppg_t: np.ndarray,
    ppg_v: np.ndarray,
    time_min: float,
    time_max: float,
) -> tuple[float, float]:
    """Y limits from the middle of the recording, skipping startup/shutdown edges."""
    lo = time_min + PPG_YLIM_SKIP_START_S
    hi = time_max - PPG_YLIM_SKIP_END_S
    if hi > lo:
        mask = (ppg_t >= lo) & (ppg_t <= hi)
        ref = ppg_v[mask] if mask.any() else ppg_v
    else:
        ref = ppg_v
    y_min, y_max = float(np.min(ref)), float(np.max(ref))
    pad = max((y_max - y_min) * 0.08, 1.0)
    return y_min - pad, y_max + pad


def setup_time_plot_ax(
    time_plot_ax: plt.Axes,
    elapsed_s: np.ndarray,
    ppg: tuple[np.ndarray, np.ndarray] | None,
    *,
    time_min: float,
    time_max: float,
    cursor_t: float,
) -> plt.Line2D:
    """Bottom timeline: PPG green when available, else frame index vs time."""
    time_plot_ax.cla()
    time_plot_ax.set_xlim(time_min, time_max)
    time_plot_ax.set_xlabel("Time (s)", fontsize=8)
    time_plot_ax.tick_params(axis="both", which="major", labelsize=7)
    if ppg is not None:
        ppg_t, ppg_v = ppg
        time_plot_ax.plot(ppg_t, ppg_v, color="darkorange", lw=0.8)
        y_lo, y_hi = ppg_y_limits(ppg_t, ppg_v, time_min, time_max)
        time_plot_ax.set_ylim(y_lo, y_hi)
        time_plot_ax.set_ylabel("PPG green", fontsize=8)
    else:
        t_count = len(elapsed_s)
        time_plot_ax.plot(elapsed_s, np.arange(t_count), color="darkorange", lw=1)
        time_plot_ax.set_ylabel("Frame", fontsize=8)
    return time_plot_ax.axvline(cursor_t, color="green", lw=1.5, alpha=0.85)


def frame_idx_at_time(elapsed_s: np.ndarray, time_s: float) -> int:
    return int(np.argmin(np.abs(elapsed_s - time_s)))


def save_range_time_bounds(
    elapsed_s: np.ndarray, start_idx: int, end_idx: int
) -> tuple[float, float]:
    """Convert inclusive frame save range to time span for axvspan."""
    t_len = len(elapsed_s)
    if start_idx > 0:
        start_t = (elapsed_s[start_idx - 1] + elapsed_s[start_idx]) / 2
    else:
        start_t = float(elapsed_s[0])
    if end_idx < t_len:
        end_t = (elapsed_s[end_idx - 1] + elapsed_s[end_idx]) / 2
    else:
        end_t = float(elapsed_s[-1])
    return start_t, end_t


def session_stale_mask(frames: np.ndarray) -> np.ndarray:
    """Per-frame mask: True when this frame is bit-identical to the previous one."""
    return stale_frame_mask(frames.reshape(len(frames), -1))


def stale_time_spans(
    elapsed_s: np.ndarray, stale: np.ndarray
) -> list[tuple[float, float]]:
    """Half-open stale runs as time spans on the native frame clock."""
    if len(stale) == 0 or not np.any(stale):
        return []
    edges = np.diff(np.pad(np.asarray(stale, dtype=bool).astype(np.int8), (1, 1)))
    return [
        save_range_time_bounds(elapsed_s, int(start), int(stop))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]


def disable_conflicting_matplotlib_keymaps() -> None:
    """Unbind matplotlib navigation keys that fight this UI.

    ``l`` / ``k`` toggle log scale and crash axes with non-positive data
    (heatmap Δ, inverted imshow y, empty timelines). They also fire while
    typing in a TextBox, e.g. the ``l`` in ``little`` or ``middle``.
    """
    for keymap, keys in (
        ("keymap.yscale", ("l",)),
        ("keymap.xscale", ("k", "L")),
        ("keymap.save", ("s",)),
        ("keymap.home", ("h", "r")),
        ("keymap.back", ("c",)),
        ("keymap.pan", ("p",)),
    ):
        plt.rcParams[keymap] = [key for key in plt.rcParams[keymap] if key not in keys]


def print_help() -> None:
    print(
        """
OnePlus Pad capacitance session viewer
  Space     play / pause
  d / a     next / previous frame
  Up/Down   next / previous session
  Left click   select region (flood fill)
  Right click  deselect region
  s         save regions into the current session folder
  [ / ]     mark global save range start / end (purple = saved, white = skipped)
            or click "Global Start [" / "Global End ]" below the timeline
  { / }     mark bad period start / end to exclude from the global range
            or click "Bad Start {" / "Bad End }"
  x         remove last bad-period exclusion
  \\        reset global range and all bad-period exclusions (or click "Reset")
  c         clear selection
  u         undo last region
  p         print region statistics
  + / -     tolerance (scroll over heatmap)
  h         help
  Edit finger names in the panel on the right (● = selected).
  Type an activity label below the timeline and press Enter or Add Label.
  Finger AND palm regions, names, and save periods are restored from
    regions.npz only when that file was saved here (or in curate). Recording-end
    autosaves (auto_detected) are ignored and the detector runs instead:
    small compact blobs -> fingers (dashed square = saved crop),
    large irregular blobs -> palm (solid cyan box = full-blob bounding box,
    saved with the exact contact mask for palm CPG extraction).
  Manual flood-fill selections that are palm-sized are treated as palms too.
  Save range: [ / ] set global start/end; { / } mark bad stretches to skip inside it.
  Purple timeline = frames that will be saved; gaps stay unhighlighted.
  Amber bands = stale frames (bit-identical repeats of the previous matrix).
  Click timeline to scrub frames
  Click cap-log / user-study rows to expand or collapse each folder
  Click a session in the file list to switch
"""
    )


def main() -> None:
    print_help()
    disable_conflicting_matplotlib_keymaps()

    parser = argparse.ArgumentParser(description="Visualize OnePlus Pad capacitance session recordings.")
    parser.add_argument(
        "session",
        nargs="?",
        help="Session folder to open first (e.g. data_oneplus/user-study/ashee-1)",
    )
    parser.add_argument(
        "--f",
        dest="session_flag",
        help="Path to a session folder (e.g. data_oneplus/cap_log/session_20260616_200140)",
    )
    parser.add_argument(
        "--path",
        default=None,
        metavar="DIR",
        help=(
            "Extra directory of sessions to browse alongside cap_log and "
            "user-study; relative paths are under data_oneplus"
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        metavar="SESSION",
        help="Session folder name inside --path (example: --name ashee-1)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Legacy alias for --path",
    )
    args = parser.parse_args()
    if args.path is not None and args.data_dir is not None:
        parser.error("use either --path or --data-dir, not both")
    if args.name is not None and (args.session_flag or args.session):
        parser.error("--name cannot be combined with a session path")

    extra_root = (
        args.data_dir.resolve()
        if args.data_dir is not None
        else (resolve_data_dir(args.path) if args.path is not None else None)
    )
    name_base = extra_root if extra_root is not None else Path(DEFAULT_DATA_DIR).resolve()
    raw = (name_base / args.name) if args.name else (args.session_flag or args.session)
    start_folder = Path(raw).resolve() if raw else None
    if start_folder is not None and not (start_folder / CAP_FILENAME).is_file():
        print(f"Error: {start_folder / CAP_FILENAME} not found")
        sys.exit(1)

    data_roots = browser_data_roots(extra_root)
    if start_folder is not None and start_folder.parent.resolve() not in data_roots:
        data_roots.append(start_folder.parent.resolve())
    sessions_by_root, available_folders = scan_data_roots(data_roots)
    if start_folder is not None and start_folder not in available_folders:
        root_sessions = sessions_by_root.setdefault(start_folder.parent.resolve(), [])
        root_sessions.append(start_folder)
        root_sessions.sort(key=lambda path: natural_sort_key(path.name))
        available_folders = [
            folder for root in data_roots for folder in sessions_by_root.get(root, [])
        ]
    if not available_folders:
        roots_text = ", ".join(str(root) for root in data_roots)
        print(f"No session folders with {CAP_FILENAME} found in {roots_text}")
        sys.exit(1)

    if start_folder is None:
        start_folder = available_folders[0]
        if len(available_folders) > 1:
            print(f"Multiple sessions found. Starting with: {start_folder.name}")
    start_folder = canonical_session_folder(available_folders, start_folder)
    expanded_roots = {root: True for root in data_roots}
    print(
        "Browsing "
        + ", ".join(
            f"{root_display_name(root, data_roots)} ({len(sessions_by_root.get(root, []))})"
            for root in data_roots
        )
    )

    data_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    ppg_cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}

    def get_session_data(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = str(folder.resolve())
        if key not in data_cache:
            data_cache[key] = load_session(folder)
        return data_cache[key]

    def get_session_ppg(folder: Path) -> tuple[np.ndarray, np.ndarray] | None:
        key = str(folder.resolve())
        if key not in ppg_cache:
            _, elapsed, timestamp_ms, _ = get_session_data(folder)
            ppg_cache[key] = load_session_ppg(folder, timestamp_ms, elapsed)
        return ppg_cache[key]

    measured, elapsed_s, _, csv_frame_ids = get_session_data(start_folder)
    T = measured.shape[0]
    current_file = [str(start_folder)]
    current_file_idx = [available_folders.index(start_folder)]
    current_frame = [0]
    save_start_idx: list[int | None] = [None]  # global start; None -> current frame when saving
    save_end_idx: list[int | None] = [None]  # global end; None -> end of recording (exclusive)
    bad_excludes: list[tuple[int, int]] = []  # half-open bad ranges inside the global window
    bad_start_idx: list[int | None] = [None]  # draft bad-period start awaiting }
    save_range_artists: list = []
    stale_mask = [session_stale_mask(measured)]
    is_playing = [False]
    anim_timer = [None]
    show_labels = [False]
    activity_labels: list[list[tuple[float, str]]] = [[]]
    activity_label_artists: list = []

    def reload_activity_labels(folder: Path) -> None:
        activity_labels[0] = load_activity_labels(resolve_labels_path(folder))

    def persist_activity_labels(folder: Path) -> None:
        save_activity_labels(labels_path_for_session(folder), activity_labels[0])
        sync_metadata_labels(folder, activity_labels[0])

    def labels_at_times() -> list[tuple[float, str]]:
        return list(activity_labels[0])

    def redraw_activity_label_markers() -> None:
        for artist in activity_label_artists:
            try:
                artist.remove()
            except ValueError:
                pass
        activity_label_artists.clear()
        if not activity_labels[0]:
            return
        activity_label_artists.extend(
            draw_label_markers((diff_plot_ax, time_plot_ax), labels_at_times())
        )

    reload_activity_labels(start_folder)

    combined_mask: list[np.ndarray | None] = [None]
    region_overlay: list = [None]
    region_stack: list[list[tuple[np.ndarray, str]]] = [[]]
    region_name_boxes: list[TextBox] = []
    region_slot_labels: list = []
    tolerance = [1.0]
    patch_size = [DEFAULT_PATCH_SIZE]
    # Cached whole-hand footprint (mean |Δ| over the recording). Auto-detection
    # runs on this stable "full picture of the hand" instead of a single noisy
    # frame, so finger/palm assignment doesn't jitter as you scrub frames.
    detection_footprint: list[tuple[int, np.ndarray] | None] = [None]

    def hand_footprint() -> np.ndarray:
        cached = detection_footprint[0]
        if cached is None or cached[0] != id(measured):
            footprint = mean_abs_footprint(measured)
            detection_footprint[0] = (id(measured), footprint)
            return footprint
        return cached[1]

    def stacked_regions() -> list[tuple[np.ndarray, str]]:
        return list(region_stack[0])

    extra_text_boxes: list[TextBox] = []

    def region_name_box_editing() -> bool:
        return any(
            getattr(box, "capturekeystrokes", False)
            for box in (*region_name_boxes, *extra_text_boxes)
        )

    def get_panel_name(slot_idx: int) -> str:
        count = max(len(region_stack[0]), slot_idx + 1)
        if slot_idx < len(region_name_boxes):
            text = region_name_boxes[slot_idx].text.strip()
            if text:
                return sanitize_region_name(text) or default_region_name(slot_idx, count=count)
        if slot_idx < len(region_stack[0]):
            return region_stack[0][slot_idx][1]
        return default_region_name(slot_idx, count=count)

    def sync_names_from_panel() -> None:
        for i in range(len(region_stack[0])):
            if i < len(region_name_boxes) and getattr(region_name_boxes[i], "capturekeystrokes", False):
                continue
            mask, _name = region_stack[0][i]
            region_stack[0][i] = (mask, get_panel_name(i))

    def update_region_name_panel() -> None:
        for i in range(MAX_FINGER_SLOTS):
            active = i < len(region_stack[0])
            if i < len(region_slot_labels):
                region_slot_labels[i].set_text(f"{'●' if active else '○'} {i + 1}")
                region_slot_labels[i].set_color("black" if active else "0.55")
            if active and i < len(region_name_boxes):
                box = region_name_boxes[i]
                if getattr(box, "capturekeystrokes", False):
                    continue
                _mask, name = region_stack[0][i]
                if box.text != name:
                    box.set_val(name)
        fig.canvas.draw_idle()

    def on_region_name_submit(slot_idx: int, text: str) -> None:
        count = max(len(region_stack[0]), slot_idx + 1)
        name = sanitize_region_name(text) or default_region_name(slot_idx, count=count)
        if slot_idx < len(region_name_boxes) and region_name_boxes[slot_idx].text != name:
            region_name_boxes[slot_idx].set_val(name)
        if slot_idx < len(region_stack[0]):
            mask, _old_name = region_stack[0][slot_idx]
            region_stack[0][slot_idx] = (mask, name)
            update_overlay()

    def rebuild_combined_mask() -> None:
        if not region_stack[0]:
            combined_mask[0] = None
            return
        merged = np.zeros_like(region_stack[0][0][0], dtype=bool)
        for mask, _name in region_stack[0]:
            merged |= mask
        combined_mask[0] = merged

    def clear_region_selection() -> None:
        if region_overlay[0] is not None:
            try:
                if isinstance(region_overlay[0], list):
                    for artist in region_overlay[0]:
                        artist.remove()
                else:
                    region_overlay[0].remove()
            except Exception:
                pass
            region_overlay[0] = None
        combined_mask[0] = None
        region_stack[0].clear()
        update_region_name_panel()

    def apply_saved_session(folder: Path) -> bool:
        """Restore regions, names, and save periods from regions.npz.

        Returns True if saved region masks were applied (skip auto-detect).
        Periods are restored whenever the file has them, even if masks are missing.
        """
        path = folder / REGIONS_FILENAME
        if not path.is_file():
            return False
        try:
            npz = load_regions_npz(folder)
        except OSError:
            return False

        applied_regions = False
        applied_periods = False
        try:
            if not is_manual_regions_npz(npz):
                print(
                    f"  {REGIONS_FILENAME} is a recording autosave — auto-detecting regions"
                )
                return False
            saved = load_saved_regions(folder)
            if saved:
                expected = measured.shape[1:]
                if any(mask.shape != expected for mask, _name, _kind in saved):
                    print(
                        f"  Saved region masks do not match sensor shape {expected}; "
                        "ignoring saved regions"
                    )
                else:
                    clear_region_selection()
                    for mask, name, _kind in saved:
                        region_stack[0].append((mask.copy(), name))
                    rebuild_combined_mask()
                    update_region_name_panel()
                    applied_regions = True

            periods_csv = save_periods_csv_frames(npz)
            exclude_csv = exclude_periods_csv_frames(npz)
            good_slices = save_periods_array_slices(csv_frame_ids, periods_csv)
            bad_slices = save_periods_array_slices(csv_frame_ids, exclude_csv)
            applied_periods = bool(good_slices or bad_slices)
            if applied_periods:
                spans = good_slices + bad_slices
                save_start_idx[0] = min(start for start, _end in spans)
                save_end_idx[0] = max(end for _start, end in spans)
                bad_excludes.clear()
                if bad_slices:
                    bad_excludes.extend(sorted(bad_slices, key=lambda item: item[0]))
                elif len(good_slices) > 1:
                    for i in range(len(good_slices) - 1):
                        gap = (good_slices[i][1], good_slices[i + 1][0])
                        if gap[1] > gap[0]:
                            bad_excludes.append(gap)
                bad_start_idx[0] = None
                update_save_range_markers()
        finally:
            npz.close()

        if applied_regions:
            update_overlay()
            names = ", ".join(name for _mask, name in region_stack[0])
            n_bad = len(bad_excludes)
            parts = [f"{len(region_stack[0])} region(s) ({names})"]
            if applied_periods:
                parts.append("save range")
                if n_bad:
                    parts.append(f"{n_bad} bad-period exclusion(s)")
            print(f"  Restored {' and '.join(parts)} from {REGIONS_FILENAME}")
        elif applied_periods:
            print(f"  Restored save range from {REGIONS_FILENAME}")
        return applied_regions

    def load_session_regions(folder: Path, *, verbose: bool = True) -> None:
        """Load a human-saved regions.npz; auto-detect recording-end autosaves."""
        if apply_saved_session(folder):
            return
        auto_detect_regions(verbose=verbose)

    def auto_detect_regions(*, verbose: bool = False) -> None:
        if region_name_box_editing():
            return
        preserved_names = [get_panel_name(i) for i in range(len(region_stack[0]))]
        clear_region_selection()
        # Detect on the whole-recording footprint (the full, stable hand
        # picture), not a single frame. Masks are spatial, so they apply to
        # every frame; stats/overlay below still use the current frame's Δ.
        footprint = hand_footprint()
        current_data = measured[current_frame[0]]
        detected = detect_named_touch_regions(
            footprint, preserved_names=preserved_names
        )
        if not detected:
            if verbose:
                print(f"Frame {current_frame[0] + 1}: no touch regions detected")
            return
        combined_mask[0] = np.zeros_like(current_data, dtype=bool)
        for mask, name in detected:
            region_stack[0].append((mask, name))
            combined_mask[0] |= mask
        if verbose:
            names = ", ".join(name for _mask, name in region_stack[0])
            n_palm = sum(1 for mask, _name in detected if is_palm_mask(mask))
            n_fingers = len(detected) - n_palm
            print(
                f"Frame {current_frame[0] + 1}: auto-detected {n_fingers} finger "
                f"and {n_palm} palm region(s) "
                f"({names}), {int(combined_mask[0].sum())} pixels"
            )
        update_region_name_panel()
        update_overlay()

    def add_or_merge_region(new_mask: np.ndarray, *, x_click: int, y_click: int) -> None:
        """Add a flood-fill selection, merging into any adjacent existing region."""
        if not region_stack[0]:
            name = get_panel_name(0)
            region_stack[0].append((new_mask.copy(), name))
            print(f"Selected '{name}' at ({x_click}, {y_click}), {int(new_mask.sum())} pixels")
            return

        touching_indices = [
            i
            for i, (existing_mask, _name) in enumerate(region_stack[0])
            if regions_touch(existing_mask, new_mask)
        ]

        if not touching_indices:
            idx = len(region_stack[0])
            name = get_panel_name(idx)
            region_stack[0].append((new_mask.copy(), name))
            print(f"Selected '{name}' at ({x_click}, {y_click}), {int(new_mask.sum())} pixels")
            return

        merged = new_mask.copy()
        merged_name = region_stack[0][touching_indices[0]][1]
        for idx in touching_indices:
            merged |= region_stack[0][idx][0]

        new_stack: list[tuple[np.ndarray, str]] = []
        merged_placed = False
        for idx, (existing_mask, name) in enumerate(region_stack[0]):
            if idx in touching_indices:
                if not merged_placed:
                    new_stack.append((merged, merged_name))
                    merged_placed = True
            else:
                new_stack.append((existing_mask, name))

        region_stack[0] = new_stack
        print(
            f"Expanded '{merged_name}' at ({x_click}, {y_click}), "
            f"{int(merged.sum())} pixels total"
        )

    vmin = max(float(np.min(measured)), COLOR_MIN)
    vmax = min(float(np.max(measured)), COLOR_MAX)
    if vmin >= 0:
        vmin = COLOR_MIN
    if vmax <= 0:
        vmax = COLOR_MAX

    cmap = build_rwgb_colormap()
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

    fig = plt.figure(figsize=(24, 9))
    widget_axes: set[plt.Axes] = set()

    ax = fig.add_axes(LAYOUT["heatmap"])
    im = ax.imshow(measured[0], norm=norm, cmap=cmap, aspect="equal", animated=True)
    title = ax.set_title(
        f"{start_folder.name} — frame 1/{T} — t={elapsed_s[0]:.2f}s — "
        f"Δ [{np.min(measured):.0f}, {np.max(measured):.0f}]"
    )
    stale_banner = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#E65100",
        fontweight="bold",
        visible=False,
        zorder=20,
    )
    ax.set_xlabel(f"Mutual-sense X channel ({DISPLAY_COLS} columns)")
    ax.set_ylabel(f"Mutual-sense Y channel ({DISPLAY_ROWS} rows)")

    H, W = measured.shape[1], measured.shape[2]
    ax.set_xticks(np.arange(-0.5, W, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax.grid(which="minor", color="lightgrey", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", size=0)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label("Δ capacitance", rotation=270, labelpad=15)

    tolerance_text = fig.text(
        0.74,
        0.96,
        f"Tolerance: {tolerance[0]:.1f}",
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    cell_texts: list[list] = []
    for r in range(H):
        row_texts = []
        for c in range(W):
            txt = ax.text(
                c,
                r,
                "",
                ha="center",
                va="center",
                fontsize=4,
                color="black",
                visible=show_labels[0],
            )
            row_texts.append(txt)
        cell_texts.append(row_texts)

    frame_diffs = compute_frame_diffs(measured)
    time_min, time_max = timeline_xlim(elapsed_s)
    diff_plot_ax = fig.add_axes(LAYOUT["diff_plot"])
    diff_plot_ax.set_xlim(time_min, time_max)
    diff_plot_ax.set_ylabel("Δ/frame", fontsize=8)
    diff_plot_ax.set_xlabel("Time (s) (click to scrub)", fontsize=8)
    diff_plot_ax.tick_params(axis="both", which="major", labelsize=7)
    diff_cursor = [None]
    if len(frame_diffs):
        y_min, y_max = float(np.min(frame_diffs)), float(np.max(frame_diffs))
        pad = max((y_max - y_min) * 0.1, 1.0)
        diff_plot_ax.set_ylim(y_min - pad, y_max + pad)
        diff_plot_ax.plot(elapsed_s[1:], frame_diffs, color="steelblue", lw=1)
        diff_cursor[0] = diff_plot_ax.axvline(float(elapsed_s[0]), color="green", lw=1.5, alpha=0.85)
    else:
        diff_plot_ax.set_ylim(0, 1)

    time_plot_ax = fig.add_axes(LAYOUT["time_plot"])
    time_cursor = [
        setup_time_plot_ax(
            time_plot_ax,
            elapsed_s,
            get_session_ppg(start_folder),
            time_min=time_min,
            time_max=time_max,
            cursor_t=float(elapsed_s[0]),
        )
    ]

    redraw_activity_label_markers()

    def resolve_save_range() -> tuple[int, int]:
        start_idx = save_start_idx[0] if save_start_idx[0] is not None else current_frame[0]
        end_idx = save_end_idx[0] if save_end_idx[0] is not None else T
        return start_idx, end_idx

    def resolve_save_period_slices() -> list[tuple[int, int]]:
        """Half-open array-index slices to write into regions.npz."""
        global_start, global_end = resolve_save_range()
        return good_slices_after_excludes(global_start, global_end, bad_excludes)

    def update_save_range_markers() -> None:
        for artist in save_range_artists:
            try:
                artist.remove()
            except Exception:
                pass
        save_range_artists.clear()

        global_start, global_end = resolve_save_range()
        good_slices = good_slices_after_excludes(global_start, global_end, bad_excludes)
        stale_spans = stale_time_spans(elapsed_s, stale_mask[0])

        for plot_ax in (diff_plot_ax, time_plot_ax):
            for span_i, (span_start, span_end) in enumerate(stale_spans):
                span = plot_ax.axvspan(
                    span_start,
                    span_end,
                    color=C_STALE,
                    alpha=0.32,
                    zorder=1.5,
                    linewidth=0,
                    label="stale frames" if span_i == 0 else "_nolegend_",
                )
                save_range_artists.append(span)
            for start_idx, end_idx in good_slices:
                span_start, span_end = save_range_time_bounds(elapsed_s, start_idx, end_idx)
                span = plot_ax.axvspan(
                    span_start,
                    span_end,
                    color="mediumpurple",
                    alpha=0.22,
                    zorder=1,
                )
                save_range_artists.append(span)

            if global_end > global_start:
                for x, color in (
                    (float(elapsed_s[global_start]), "royalblue"),
                    (float(elapsed_s[global_end - 1]), "crimson"),
                ):
                    line = plot_ax.axvline(x, color=color, lw=1.0, alpha=0.7, ls="--", zorder=2)
                    save_range_artists.append(line)

            if bad_start_idx[0] is not None:
                line = plot_ax.axvline(
                    float(elapsed_s[bad_start_idx[0]]),
                    color="gray",
                    lw=1.0,
                    alpha=0.75,
                    ls=":",
                    zorder=2,
                )
                save_range_artists.append(line)

        fig.canvas.draw_idle()

    def reset_save_range(_event=None, *, announce: bool = True) -> None:
        save_start_idx[0] = None
        save_end_idx[0] = None
        bad_excludes.clear()
        bad_start_idx[0] = None
        update_save_range_markers()
        if announce:
            print("Save range reset (global = current frame → end, no bad-period exclusions)")

    def mark_save_start(_event=None) -> None:
        save_start_idx[0] = current_frame[0]
        _, global_end = resolve_save_range()
        if global_end <= save_start_idx[0]:
            save_end_idx[0] = min(T, save_start_idx[0] + 1)
        update_save_range_markers()
        start_csv = int(csv_frame_ids[save_start_idx[0]])
        print(f"Global save start at frame {save_start_idx[0] + 1}/{T} (CSV frame {start_csv})")

    def mark_save_end(_event=None) -> None:
        save_end_idx[0] = current_frame[0] + 1
        global_start, _ = resolve_save_range()
        if save_end_idx[0] <= global_start:
            save_start_idx[0] = max(0, save_end_idx[0] - 1)
        update_save_range_markers()
        end_csv = int(csv_frame_ids[save_end_idx[0] - 1])
        print(f"Global save end at frame {save_end_idx[0]}/{T} (CSV frame {end_csv}, inclusive)")

    def mark_bad_start(_event=None) -> None:
        bad_start_idx[0] = current_frame[0]
        update_save_range_markers()
        start_csv = int(csv_frame_ids[bad_start_idx[0]])
        print(f"Bad period start at frame {bad_start_idx[0] + 1}/{T} (CSV frame {start_csv})")

    def mark_bad_end(_event=None) -> None:
        if bad_start_idx[0] is None:
            print("Mark bad period start first with { (or Bad Start { button).")
            return
        bad_end = current_frame[0] + 1
        bad_start = bad_start_idx[0]
        if bad_end <= bad_start:
            bad_start = max(0, bad_end - 1)
        global_start, global_end = resolve_save_range()
        clipped_start = max(bad_start, global_start)
        clipped_end = min(bad_end, global_end)
        if clipped_end <= clipped_start:
            print("Bad period is outside the global save range; not excluded.")
        else:
            bad_excludes.append((clipped_start, clipped_end))
            bad_excludes.sort(key=lambda item: item[0])
            start_csv = int(csv_frame_ids[clipped_start])
            end_csv = int(csv_frame_ids[clipped_end - 1])
            print(
                f"Excluded bad period: frames {clipped_start + 1}–{clipped_end}/{T} "
                f"(CSV {start_csv}–{end_csv})"
            )
        bad_start_idx[0] = None
        update_save_range_markers()

    def remove_bad_exclude(_event=None) -> None:
        if not bad_excludes:
            print("No bad-period exclusions to remove.")
            return
        removed = bad_excludes.pop()
        update_save_range_markers()
        start_csv = int(csv_frame_ids[removed[0]])
        end_csv = int(csv_frame_ids[removed[1] - 1])
        print(
            f"Removed bad-period exclusion: frames {removed[0] + 1}–{removed[1]}/{T} "
            f"(CSV {start_csv}–{end_csv}); {len(bad_excludes)} exclusion(s) left"
        )

    update_save_range_markers()

    file_list_ax = fig.add_axes(LAYOUT["file_list"])
    file_list_ax.set_title("Sessions (▾ folders)", fontsize=9, pad=5)
    file_list_ax.set_xlim(0, 1)
    scrollbar_ax = fig.add_axes(LAYOUT["scrollbar"])
    scrollbar_ax.set_xlim(0, 1)
    scrollbar_ax.set_ylim(0, 1)
    scrollbar_ax.axis("off")

    max_visible_files = 30
    file_scroll_offset = [0]
    file_list_ax.set_ylim(0, max_visible_files)
    file_list_ax.axis("off")
    file_rects: list[Rectangle] = []
    file_text_items = []
    scrollbar_rect = [None]
    scrollbar_track_rect = [None]

    def update_cell_texts(frame_idx: int) -> None:
        for r in range(H):
            for c in range(W):
                value = float(measured[frame_idx, r, c])
                artist = cell_texts[r][c]
                artist.set_text(f"{value:.0f}" if abs(value) >= 100 else f"{value:.1f}")
                normalized = (value - COLOR_MIN) / (COLOR_MAX - COLOR_MIN)
                color_index = int(max(0.0, min(1.0, normalized)) * 255)
                artist.set_color("white" if color_index < 30 or color_index > 220 else "black")

    def update_frame(frame_idx: int) -> None:
        nonlocal H, W
        frame_idx = max(0, min(frame_idx, T - 1))
        current_frame[0] = frame_idx
        im.set_array(measured[frame_idx])
        stale_now = bool(stale_mask[0][frame_idx]) if frame_idx < len(stale_mask[0]) else False
        stale_pct = (
            100.0 * float(stale_mask[0][1:].mean()) if len(stale_mask[0]) > 1 else 0.0
        )
        title.set_text(
            f"{Path(current_file[0]).name} — frame {frame_idx + 1}/{T} — "
            f"t={elapsed_s[frame_idx]:.2f}s — "
            f"Δ [{np.min(measured[frame_idx]):.0f}, {np.max(measured[frame_idx]):.0f}]"
            f"  ·  stale {stale_pct:.0f}%"
            + ("  ·  STALE" if stale_now else "")
        )
        stale_banner.set_visible(stale_now)
        if stale_now:
            stale_banner.set_text("STALE — identical to previous frame")
        if show_labels[0]:
            update_cell_texts(frame_idx)
        t = float(elapsed_s[frame_idx])
        if diff_cursor[0] is not None:
            diff_cursor[0].set_xdata([t, t])
        time_cursor[0].set_xdata([t, t])
        update_save_range_markers()
        fig.canvas.draw_idle()

    def update_overlay() -> None:
        if combined_mask[0] is None:
            return

        current_data = measured[current_frame[0]]
        if region_overlay[0] is not None:
            try:
                if isinstance(region_overlay[0], list):
                    for artist in region_overlay[0]:
                        artist.remove()
                else:
                    region_overlay[0].remove()
            except Exception:
                pass

        rectangles: list = []
        stacked = stacked_regions()
        filtered_mask = np.zeros_like(combined_mask[0], dtype=bool)
        for region_mask, _name in stacked:
            filtered_mask |= region_mask

        y_coords, x_coords = np.where(filtered_mask)
        for y, x in zip(y_coords, x_coords):
            rect = Rectangle(
                (x - 0.5, y - 0.5),
                1,
                1,
                linewidth=0.5,
                edgecolor="blue",
                facecolor="none",
                zorder=10,
            )
            ax.add_patch(rect)
            rectangles.append(rect)

        crop_size = int(patch_size[0])
        for region_mask, name in stacked:
            stats = calculate_region_stats(region_mask, current_data)
            cy, cx = stats["centroid_y"], stats["centroid_x"]
            pixel_count = stats["pixel_count"]
            region_height = stats["height_pixels"]
            region_width = stats["width_pixels"]
            if is_palm_mask(region_mask):
                # Palm: outline the full irregular blob's bounding box; the
                # fixed crop square is meaningless for such a large region.
                bb_y0, bb_y1, bb_x0, bb_x1 = stats["bbox"]
                patch_rect = Rectangle(
                    (bb_x0 - 0.5, bb_y0 - 0.5),
                    bb_x1 - bb_x0 + 1,
                    bb_y1 - bb_y0 + 1,
                    linewidth=2,
                    edgecolor="cyan",
                    facecolor="none",
                    linestyle="-",
                    alpha=0.85,
                    zorder=11,
                )
                label_x = (bb_x0 + bb_x1) / 2
                label_y = bb_y0 - 1.2
            else:
                if pixel_count <= 2 and (region_height <= 2 or region_width <= 2):
                    offset_before = crop_size // 2 - 1 if crop_size > 2 else 0
                else:
                    offset_before = crop_size // 2
                patch_rect = Rectangle(
                    (cx - offset_before - 0.5, cy - offset_before - 0.5),
                    crop_size,
                    crop_size,
                    linewidth=2,
                    edgecolor="lime",
                    facecolor="none",
                    linestyle="--",
                    alpha=0.8,
                    zorder=11,
                )
                label_x = cx
                label_y = cy - offset_before - 1.2
            ax.add_patch(patch_rect)
            rectangles.append(patch_rect)
            label = ax.text(
                label_x,
                label_y,
                name,
                ha="center",
                va="bottom",
                fontsize=8,
                color="yellow",
                fontweight="bold",
                zorder=12,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.55, edgecolor="none"),
            )
            rectangles.append(label)

        region_overlay[0] = rectangles
        fig.canvas.draw_idle()

    def print_statistics(_event=None) -> None:
        if combined_mask[0] is None:
            print("\nNo regions selected.")
            return
        current_data = measured[current_frame[0]]
        stacked = stacked_regions()
        num_regions = len(stacked)
        print(f"\n{'=' * 60}")
        print(f"Region statistics — frame {current_frame[0] + 1}/{T}")
        print(f"Number of separate regions: {num_regions}")
        print(f"{'=' * 60}")
        if num_regions:
            region_masks = [mask for mask, _name in stacked]
            for idx, (region_mask, name) in enumerate(stacked, 1):
                stats = calculate_region_stats(region_mask, current_data)
                print_region_stats(stats, idx, num_regions, region_name=name)
            summary = calculate_summary_stats(region_masks, combined_mask[0], current_data)
            print_summary_stats(summary)

    def save_regions(_event=None) -> None:
        if combined_mask[0] is None:
            print("\nNo regions to save.")
            return

        sync_names_from_panel()
        stacked = stacked_regions()
        num_regions = len(stacked)
        if num_regions == 0:
            print("\nNo regions to save.")
            return

        region_names = finalize_region_names([name for _mask, name in stacked])
        for i, name in enumerate(region_names):
            mask, _old_name = region_stack[0][i]
            region_stack[0][i] = (mask, name)
        update_region_name_panel()
        update_overlay()
        stacked = stacked_regions()

        period_slices = resolve_save_period_slices()
        if not period_slices:
            print("\nInvalid save range: end must be after start (use [ and ] on the timeline).")
            return

        periods_csv = periods_from_draft_ranges(period_slices, csv_frame_ids)
        frame_indices = frame_indices_for_periods(csv_frame_ids, periods_csv)
        num_frames = len(frame_indices)
        start_frame = int(frame_indices[0])
        end_frame = int(frame_indices[-1])

        print("\nSaving regions:")
        for idx, name in enumerate(region_names):
            kind = "palm" if is_palm_mask(stacked[idx][0]) else "finger"
            print(f"  [{idx}] {name} ({kind})")
        if len(period_slices) == 1 and not bad_excludes:
            s0, e0 = period_slices[0]
            print(
                f"  Save range: frames {s0 + 1}–{e0}/{T}  "
                f"(CSV {start_frame}–{end_frame}, {num_frames} frames)"
            )
        else:
            global_start, global_end = resolve_save_range()
            print(
                f"  Global range: frames {global_start + 1}–{global_end}/{T}  "
                f"(CSV {int(csv_frame_ids[global_start])}–{int(csv_frame_ids[global_end - 1])})"
            )
            if bad_excludes:
                print(f"  Bad exclusions ({len(bad_excludes)}):")
                for n, (b0, b1) in enumerate(bad_excludes, 1):
                    print(
                        f"    [{n}] frames {b0 + 1}–{b1}/{T}  "
                        f"(CSV {int(csv_frame_ids[b0])}–{int(csv_frame_ids[b1 - 1])})"
                    )
            print(f"  Good periods ({len(period_slices)}):")
            for n, (s0, e0) in enumerate(period_slices, 1):
                print(
                    f"    [{n}] frames {s0 + 1}–{e0}/{T}  "
                    f"(CSV {int(csv_frame_ids[s0])}–{int(csv_frame_ids[e0 - 1])}, "
                    f"{e0 - s0} frames)"
                )
            print(f"  Total saved frames: {num_frames} (CSV {start_frame}–{end_frame}, discontinuous)")

        session_dir = Path(current_file[0])
        payload = save_regions_npz(
            session_dir,
            measured,
            csv_frame_ids,
            stacked,
            period_slices=period_slices,
            patch_size=int(patch_size[0]),
            exclude_slices=bad_excludes,
            tolerance=tolerance[0],
            source_file=str(current_file[0]),
        )
        print(f"Saved {num_regions} region(s) -> {session_dir / REGIONS_FILENAME}")
        if payload.get("cleared_quality_labels"):
            print("  Cleared region_quality.csv (regions re-saved; labels reset to unlabeled)")
        else:
            print("  Reset region_quality.csv to unlabeled for saved regions")

    def visible_file_rows() -> list[tuple[str, Path, int | None]]:
        """Flatten expandable directory groups into sidebar rows."""
        index_by_folder = {folder: index for index, folder in enumerate(available_folders)}
        rows: list[tuple[str, Path, int | None]] = []
        for root in data_roots:
            rows.append(("root", root, None))
            if not expanded_roots.get(root, True):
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

    def reveal_current_session(*, pin_near_top: bool = False) -> None:
        """Keep the current session in the sidebar viewport.

        ``pin_near_top`` jumps the list so the selected file is the first
        visible session (used when opening a named session from the CLI).
        Otherwise the offset only moves enough to bring an off-screen row
        into view (Up/Down and click navigation).
        """
        folder = available_folders[current_file_idx[0]]
        for root, sessions in sessions_by_root.items():
            if folder in sessions:
                expanded_roots[root] = True
                break
        row_index = selected_file_row()
        if row_index is None:
            return
        max_offset = max(0, len(visible_file_rows()) - max_visible_files)
        if pin_near_top:
            # Leave one row of context above when possible (often the folder).
            file_scroll_offset[0] = min(max(0, row_index - 1), max_offset)
            return
        if row_index < file_scroll_offset[0]:
            file_scroll_offset[0] = row_index
        elif row_index >= file_scroll_offset[0] + max_visible_files:
            file_scroll_offset[0] = max(0, row_index - max_visible_files + 1)

    def update_file_list_display() -> None:
        for rect in file_rects:
            rect.remove()
        for txt in file_text_items:
            txt.remove()
        file_rects.clear()
        file_text_items.clear()

        rows = visible_file_rows()
        max_offset = max(0, len(rows) - max_visible_files)
        file_scroll_offset[0] = min(file_scroll_offset[0], max_offset)
        start_idx = file_scroll_offset[0]
        end_idx = min(start_idx + max_visible_files, len(rows))
        for idx, row_index in enumerate(range(start_idx, end_idx)):
            kind, path, file_idx = rows[row_index]
            y_pos = max_visible_files - idx - 0.5
            selected = kind == "session" and file_idx == current_file_idx[0]
            is_root = kind == "root"
            rect = Rectangle(
                (0, y_pos - 0.4),
                0.98,
                0.8,
                facecolor="#d9e7f5" if is_root else "lightblue" if selected else "white",
                edgecolor="gray",
                linewidth=0.5,
                picker=True,
                gid=str(row_index),
            )
            file_list_ax.add_patch(rect)
            file_rects.append(rect)
            if is_root:
                marker = "▾" if expanded_roots.get(path, True) else "▸"
                label = f"{marker} {root_display_name(path, data_roots)} ({len(sessions_by_root.get(path, []))})"
            else:
                label = f"  {path.name}"
            if len(label) > 28:
                label = label[:25] + "..."
            txt = file_list_ax.text(
                0.03,
                y_pos,
                label,
                fontsize=8 if is_root else 7,
                va="center",
                fontweight="bold" if is_root or selected else "normal",
                color="#254b6e" if is_root else "#222222",
                picker=True,
                gid=str(row_index),
            )
            file_text_items.append(txt)

        if scrollbar_rect[0] is not None:
            scrollbar_rect[0].remove()
            scrollbar_rect[0] = None
        if scrollbar_track_rect[0] is not None:
            scrollbar_track_rect[0].remove()
            scrollbar_track_rect[0] = None

        if len(rows) > max_visible_files:
            scrollbar_height = max_visible_files / len(rows)
            scrollbar_position = 1.0 - (file_scroll_offset[0] / len(rows)) - scrollbar_height
            scrollbar_track_rect[0] = Rectangle(
                (0.1, 0), 0.8, 1.0, facecolor="lightgray", edgecolor="gray", linewidth=0.5, alpha=0.3, zorder=-1
            )
            scrollbar_ax.add_patch(scrollbar_track_rect[0])
            scrollbar_rect[0] = Rectangle(
                (0.1, scrollbar_position),
                0.8,
                scrollbar_height,
                facecolor="gray",
                edgecolor="darkgray",
                linewidth=1,
                alpha=0.7,
            )
            scrollbar_ax.add_patch(scrollbar_rect[0])
        fig.canvas.draw_idle()

    def reload_session(folder: Path, file_idx: int) -> None:
        nonlocal measured, elapsed_s, csv_frame_ids, T, H, W, vmin, vmax, norm

        measured, elapsed_s, _, csv_frame_ids = get_session_data(folder)
        T = measured.shape[0]
        current_file[0] = str(folder)
        current_file_idx[0] = file_idx
        stale_mask[0] = session_stale_mask(measured)

        vmin = max(float(np.min(measured)), COLOR_MIN)
        vmax = min(float(np.max(measured)), COLOR_MAX)
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        im.set_norm(norm)
        im.set_cmap(cmap)

        H, W = measured.shape[1], measured.shape[2]
        ax.set_xlim(-0.5, W - 0.5)
        ax.set_ylim(H - 0.5, -0.5)
        ax.set_xticks(np.arange(-0.5, W, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, H, 1), minor=True)

        for row in cell_texts:
            for txt in row:
                txt.remove()
        cell_texts.clear()
        for r in range(H):
            row_texts = []
            for c in range(W):
                row_texts.append(
                    ax.text(
                        c,
                        r,
                        "",
                        ha="center",
                        va="center",
                        fontsize=4,
                        color="black",
                        visible=show_labels[0],
                    )
                )
            cell_texts.append(row_texts)

        frame_diffs = compute_frame_diffs(measured)
        time_min, time_max = timeline_xlim(elapsed_s)
        diff_plot_ax.cla()
        diff_plot_ax.set_xlim(time_min, time_max)
        diff_plot_ax.set_ylabel("Δ/frame", fontsize=8)
        diff_plot_ax.set_xlabel("Time (s) (click to scrub)", fontsize=8)
        diff_plot_ax.tick_params(axis="both", which="major", labelsize=7)
        if len(frame_diffs):
            y_min, y_max = float(np.min(frame_diffs)), float(np.max(frame_diffs))
            pad = max((y_max - y_min) * 0.1, 1.0)
            diff_plot_ax.set_ylim(y_min - pad, y_max + pad)
            diff_plot_ax.plot(elapsed_s[1:], frame_diffs, color="steelblue", lw=1)
            diff_cursor[0] = diff_plot_ax.axvline(float(elapsed_s[0]), color="green", lw=1.5, alpha=0.85)
        else:
            diff_plot_ax.set_ylim(0, 1)
            diff_cursor[0] = None

        time_cursor[0] = setup_time_plot_ax(
            time_plot_ax,
            elapsed_s,
            get_session_ppg(folder),
            time_min=time_min,
            time_max=time_max,
            cursor_t=float(elapsed_s[0]),
        )

        reset_save_range(announce=False)
        clear_region_selection()
        reload_activity_labels(folder)
        redraw_activity_label_markers()

        reveal_current_session()
        update_file_list_display()
        update_frame(0)
        load_session_regions(folder)
        print(f"Loaded {folder.name}: {T} frames")
        print_staleness_report(analyze_staleness(measured, elapsed_s))

    def load_file_by_index(file_idx: int) -> None:
        if file_idx < 0 or file_idx >= len(available_folders):
            return
        reload_session(available_folders[file_idx], file_idx)

    def toggle_play_pause(_event=None) -> None:
        is_playing[0] = not is_playing[0]
        btn_play.label.set_text("Pause" if is_playing[0] else "Play")
        if is_playing[0]:
            if anim_timer[0] is None:
                anim_timer[0] = fig.canvas.new_timer(interval=250)
                anim_timer[0].add_callback(animate_step)
            anim_timer[0].start()
        elif anim_timer[0] is not None:
            anim_timer[0].stop()
        fig.canvas.draw_idle()

    def animate_step() -> bool:
        if not is_playing[0]:
            return True
        nxt = current_frame[0] + 1
        if nxt >= T:
            nxt = 0
        update_frame(nxt)
        return True

    def on_region_click(event) -> None:
        if event_on_widget(event, widget_axes, fig):
            return
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        x_click = int(event.xdata + 0.5)
        y_click = int(event.ydata + 0.5)
        current_data = measured[current_frame[0]]

        if event.button == 1:
            mask = flood_fill_region(current_data, y_click, x_click, tolerance[0])
            if mask is None or not mask.any():
                print("No region selected")
                return
            add_or_merge_region(mask, x_click=x_click, y_click=y_click)
            rebuild_combined_mask()
            update_region_name_panel()
            update_overlay()

        elif event.button == 3:
            if combined_mask[0] is None:
                print("No selection to deselect from")
                return
            if not combined_mask[0][y_click, x_click]:
                print("Clicked pixel is not selected")
                return
            for idx, (stacked_region, name) in enumerate(region_stack[0]):
                if stacked_region[y_click, x_click]:
                    region_stack[0].pop(idx)
                    rebuild_combined_mask()
                    if combined_mask[0] is None or not combined_mask[0].any():
                        clear_region_selection()
                    else:
                        update_region_name_panel()
                        update_overlay()
                    print(f"Removed '{name}'")
                    return

    def on_key(event) -> None:
        if region_name_box_editing():
            return
        if event.key == " ":
            toggle_play_pause()
        elif event.key == "d":
            update_frame(current_frame[0] + 1)
        elif event.key == "a":
            update_frame(current_frame[0] - 1)
        elif event.key == "up":
            load_file_by_index(current_file_idx[0] - 1)
        elif event.key == "down":
            load_file_by_index(current_file_idx[0] + 1)
        elif event.key == "h":
            print_help()
        elif event.key == "s":
            save_regions()
        elif event.key == "[":
            mark_save_start()
        elif event.key == "]":
            mark_save_end()
        elif event.key == "{":
            mark_bad_start()
        elif event.key == "}":
            mark_bad_end()
        elif event.key == "x":
            remove_bad_exclude()
        elif event.key == "\\":
            reset_save_range()
        elif event.key == "c":
            clear_region_selection()
            fig.canvas.draw_idle()
            print("Selection cleared")
        elif event.key == "u":
            if region_stack[0]:
                _removed_mask, removed_name = region_stack[0].pop()
                if region_stack[0]:
                    rebuild_combined_mask()
                    update_region_name_panel()
                    update_overlay()
                else:
                    clear_region_selection()
                    fig.canvas.draw_idle()
                print(f"Undid '{removed_name}'")
            else:
                print("Nothing to undo")
        elif event.key == "p":
            print_statistics()
        elif event.key in ("+", "=", "add"):
            tolerance[0] = min(tolerance[0] * 1.5, 1000.0)
            tolerance_text.set_text(f"Tolerance: {tolerance[0]:.1f}")
            fig.canvas.draw_idle()
        elif event.key in ("-", "_", "subtract"):
            tolerance[0] = max(tolerance[0] / 1.5, 0.0)
            tolerance_text.set_text(f"Tolerance: {tolerance[0]:.1f}")
            fig.canvas.draw_idle()

    def on_heatmap_scroll(event) -> None:
        if event_on_widget(event, widget_axes, fig):
            return
        if event.inaxes != ax:
            return
        if event.button == "up":
            tolerance[0] = min(tolerance[0] * 1.5, 1000.0)
        elif event.button == "down":
            tolerance[0] = max(tolerance[0] / 1.5, 0.0)
        else:
            return
        tolerance_text.set_text(f"Tolerance: {tolerance[0]:.1f}")
        fig.canvas.draw_idle()
        print(f"Tolerance: {tolerance[0]:.2f}")

    def on_file_click(event) -> None:
        if event_on_widget(event, widget_axes, fig):
            return
        if event.inaxes != file_list_ax:
            return
        for rect in file_rects:
            if not rect.contains(event)[0]:
                continue
            row_index = int(rect.get_gid())
            rows = visible_file_rows()
            if row_index >= len(rows):
                return
            kind, path, file_idx = rows[row_index]
            if kind == "root":
                expanded_roots[path] = not expanded_roots[path]
                update_file_list_display()
            elif file_idx is not None and file_idx != current_file_idx[0]:
                load_file_by_index(file_idx)
            return

    def on_timeline_click(event) -> None:
        if event_on_widget(event, widget_axes, fig):
            return
        if event.inaxes not in (diff_plot_ax, time_plot_ax):
            return
        if event.button != 1 or event.xdata is None:
            return
        update_frame(frame_idx_at_time(elapsed_s, event.xdata))

    def on_file_list_scroll(event) -> None:
        if event_on_widget(event, widget_axes, fig):
            return
        if event.inaxes not in (file_list_ax, scrollbar_ax):
            return
        step = 3
        if event.button == "up":
            file_scroll_offset[0] = max(0, file_scroll_offset[0] - step)
        elif event.button == "down":
            max_offset = max(0, len(visible_file_rows()) - max_visible_files)
            file_scroll_offset[0] = min(max_offset, file_scroll_offset[0] + step)
        else:
            return
        update_file_list_display()

    def on_labels_toggle(_event) -> None:
        show_labels[0] = not show_labels[0]
        btn_labels.label.set_text("Hide cell values" if show_labels[0] else "Show cell values")
        for row in cell_texts:
            for txt in row:
                txt.set_visible(show_labels[0])
        if show_labels[0]:
            update_cell_texts(current_frame[0])
        fig.canvas.draw_idle()

    def on_clear_selection(_event) -> None:
        clear_region_selection()
        fig.canvas.draw_idle()
        print("Selection cleared")

    def update_patchsize(val: float) -> None:
        patch_size[0] = int(val)
        print(f"Region crop size: {patch_size[0]}×{patch_size[0]}")
        if combined_mask[0] is not None:
            update_overlay()

    control_bg = fig.add_axes([0.01, 0.03, 0.20, 0.34], zorder=50)
    control_bg.set_facecolor("#f0f0f0")
    control_bg.set_xticks([])
    control_bg.set_yticks([])
    control_bg.set_navigate(False)
    for spine in control_bg.spines.values():
        spine.set_visible(False)
    control_bg.set_title("Controls", fontsize=9, pad=4)

    btn_play_ax = register_widget_axis(fig.add_axes(LAYOUT["btn_play"]), widget_axes)
    btn_play = Button(btn_play_ax, "Play")
    style_button(btn_play)
    btn_play.on_clicked(toggle_play_pause)

    btn_labels_ax = register_widget_axis(fig.add_axes(LAYOUT["btn_labels"]), widget_axes)
    btn_labels = Button(btn_labels_ax, "Show cell values")
    style_button(btn_labels)
    btn_labels.on_clicked(on_labels_toggle)

    btn_save_ax = register_widget_axis(fig.add_axes(LAYOUT["btn_save"]), widget_axes)
    btn_save = Button(btn_save_ax, "Save Regions")
    style_button(btn_save)
    btn_save.on_clicked(save_regions)

    btn_clear_ax = register_widget_axis(fig.add_axes(LAYOUT["btn_clear"]), widget_axes)
    btn_clear = Button(btn_clear_ax, "Clear Selection")
    style_button(btn_clear)
    btn_clear.on_clicked(on_clear_selection)

    # Button equivalents of the [ / ] / { / } keyboard shortcuts, since those keys
    # can be flaky to register depending on focus/OS.
    btn_mark_start_ax = register_widget_axis(fig.add_axes(LAYOUT["btn_mark_start"]), widget_axes)
    btn_mark_start = Button(btn_mark_start_ax, "Global Start [")
    style_button(btn_mark_start)
    btn_mark_start.label.set_fontsize(7)
    btn_mark_start.on_clicked(mark_save_start)

    btn_mark_end_ax = register_widget_axis(fig.add_axes(LAYOUT["btn_mark_end"]), widget_axes)
    btn_mark_end = Button(btn_mark_end_ax, "Global End ]")
    style_button(btn_mark_end)
    btn_mark_end.label.set_fontsize(7)
    btn_mark_end.on_clicked(mark_save_end)

    btn_bad_start_ax = register_widget_axis(fig.add_axes(LAYOUT["btn_bad_start"]), widget_axes)
    btn_bad_start = Button(btn_bad_start_ax, "Bad Start {")
    style_button(btn_bad_start)
    btn_bad_start.label.set_fontsize(7)
    btn_bad_start.on_clicked(mark_bad_start)

    btn_bad_end_ax = register_widget_axis(fig.add_axes(LAYOUT["btn_bad_end"]), widget_axes)
    btn_bad_end = Button(btn_bad_end_ax, "Bad End }")
    style_button(btn_bad_end)
    btn_bad_end.label.set_fontsize(7)
    btn_bad_end.on_clicked(mark_bad_end)

    btn_reset_range_ax = register_widget_axis(fig.add_axes(LAYOUT["btn_reset_range"]), widget_axes)
    btn_reset_range = Button(btn_reset_range_ax, "Reset")
    style_button(btn_reset_range)
    btn_reset_range.label.set_fontsize(8)
    btn_reset_range.on_clicked(reset_save_range)

    activity_label_ax = register_widget_axis(
        fig.add_axes([0.22, 0.095, 0.36, 0.04]),
        widget_axes,
    )
    activity_label_box = TextBox(activity_label_ax, "Label activity: ", initial="")
    activity_label_box.label.set_fontsize(8)
    extra_text_boxes.append(activity_label_box)

    activity_label_btn_ax = register_widget_axis(
        fig.add_axes([0.60, 0.095, 0.10, 0.04]),
        widget_axes,
    )
    activity_add_btn = Button(activity_label_btn_ax, "Add Label")
    style_button(activity_add_btn)

    def add_activity_label(_event=None) -> None:
        text = activity_label_box.text.strip()
        if not text:
            return
        elapsed = float(elapsed_s[current_frame[0]])
        activity_labels[0].append((elapsed, text))
        activity_labels[0].sort(key=lambda item: item[0])
        activity_label_box.set_val("")
        persist_activity_labels(Path(current_file[0]))
        redraw_activity_label_markers()
        fig.canvas.draw_idle()
        print(f"  Label @ t={elapsed:.2f}s (frame {current_frame[0] + 1}): {text}")

    activity_label_box.on_submit(add_activity_label)
    activity_add_btn.on_clicked(add_activity_label)

    slider_patch_ax = register_widget_axis(fig.add_axes(LAYOUT["slider_patch"]), widget_axes)
    slider_patch = Slider(
        slider_patch_ax,
        "Region size",
        MIN_PATCH_SIZE,
        MAX_PATCH_SIZE,
        valinit=patch_size[0],
        valstep=1,
    )
    slider_patch.on_changed(update_patchsize)

    region_panel_bg = register_widget_axis(fig.add_axes(LAYOUT["region_panel"]), widget_axes)
    region_panel_bg.set_facecolor("#f5f5f5")
    region_panel_bg.set_xticks([])
    region_panel_bg.set_yticks([])
    for spine in region_panel_bg.spines.values():
        spine.set_visible(False)
    region_panel_bg.set_title("Region names", fontsize=9, pad=6)

    panel_x, panel_y, panel_w, panel_h = LAYOUT["region_panel"]
    row_h = panel_h / (MAX_FINGER_SLOTS + 0.75)
    for i in range(MAX_FINGER_SLOTS):
        y = panel_y + panel_h - (i + 1.35) * row_h
        label_ax = register_widget_axis(
            fig.add_axes([panel_x + 0.01, y + 0.01, panel_w * 0.16, row_h * 0.78]),
            widget_axes,
        )
        label_ax.axis("off")
        slot_label = label_ax.text(
            0.5,
            0.5,
            f"○ {i + 1}",
            ha="center",
            va="center",
            fontsize=8,
            color="0.55",
        )
        region_slot_labels.append(slot_label)

        box_ax = register_widget_axis(
            fig.add_axes([panel_x + panel_w * 0.20, y, panel_w * 0.76, row_h * 0.82]),
            widget_axes,
        )
        text_box = TextBox(box_ax, "", initial="", textalignment="left")
        text_box.label.set_fontsize(8)
        region_name_boxes.append(text_box)
        text_box.on_submit(lambda text, slot=i: on_region_name_submit(slot, text))

    # Plot axes stay below widgets; create widgets after all plots
    for plot_ax in (ax, diff_plot_ax, time_plot_ax, file_list_ax, scrollbar_ax, cax):
        plot_ax.set_zorder(1)
        plot_ax.set_navigate(True)

    fig.canvas.draw()

    reveal_current_session(pin_near_top=True)
    update_file_list_display()
    update_frame(0)
    load_session_regions(start_folder)

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("button_press_event", on_region_click)
    fig.canvas.mpl_connect("button_press_event", on_file_click)
    fig.canvas.mpl_connect("button_press_event", on_timeline_click)
    fig.canvas.mpl_connect("scroll_event", on_file_list_scroll)
    fig.canvas.mpl_connect("scroll_event", on_heatmap_scroll)

    print(f"Loaded {start_folder.name}: {T} frames, Δ in [{np.min(measured):.1f}, {np.max(measured):.1f}]")
    print_staleness_report(analyze_staleness(measured, elapsed_s))
    plt.show()


if __name__ == "__main__":
    main()
