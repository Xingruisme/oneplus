"""Helpers for multi-period save windows in ``regions.npz``.

``measure_oneplus.py`` can record several disjoint frame ranges (e.g. to drop a
bad middle segment). Downstream code should treat each range as its own contiguous
period and must not interpolate or chunk across gaps.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.lib.npyio import NpzFile

REGIONS_FILENAME = "regions.npz"


def save_periods_csv_frames(npz: NpzFile | dict) -> list[tuple[int, int]]:
    """Inclusive CSV ``frame`` id pairs for each saved period.

    Falls back to legacy single ``start_frame``/``end_frame`` when ``save_periods``
    is absent.
    """
    if "save_periods" in npz:
        arr = np.asarray(npz["save_periods"], dtype=int)
        if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] > 0:
            return [(int(a), int(b)) for a, b in arr]
    if "start_frame" in npz and "end_frame" in npz:
        return [(int(npz["start_frame"]), int(npz["end_frame"]))]
    return []


def exclude_periods_csv_frames(npz: NpzFile | dict) -> list[tuple[int, int]]:
    """Inclusive CSV ``frame`` id pairs for excluded (bad) periods."""
    if "exclude_periods" not in npz:
        return []
    arr = np.asarray(npz["exclude_periods"], dtype=int)
    if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] > 0:
        return [(int(a), int(b)) for a, b in arr]
    return []


def save_periods_array_slices(
    frame_ids: np.ndarray,
    periods_csv: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Convert inclusive CSV-frame periods to half-open array-index slices."""
    if not periods_csv:
        return []
    fid = np.asarray(frame_ids, dtype=int)
    slices: list[tuple[int, int]] = []
    for start_f, end_f in periods_csv:
        if start_f > end_f:
            start_f, end_f = end_f, start_f
        in_period = (fid >= start_f) & (fid <= end_f)
        if not in_period.any():
            continue
        idx = np.flatnonzero(in_period)
        slices.append((int(idx[0]), int(idx[-1]) + 1))
    return slices


def frame_indices_for_periods(
    frame_ids: np.ndarray,
    periods_csv: list[tuple[int, int]],
) -> list[int]:
    """CSV frame ids for all periods, in recording order, without gap filling."""
    fid = np.asarray(frame_ids, dtype=int)
    out: list[int] = []
    for start_f, end_f in periods_csv:
        if start_f > end_f:
            start_f, end_f = end_f, start_f
        sel = fid[(fid >= start_f) & (fid <= end_f)]
        out.extend(int(x) for x in sel)
    return out


def periods_from_draft_ranges(
    draft_ranges: list[tuple[int, int]],
    csv_frame_ids: np.ndarray,
) -> list[tuple[int, int]]:
    """Convert half-open array-index draft ranges to inclusive CSV frame pairs."""
    periods: list[tuple[int, int]] = []
    for start_idx, end_idx in draft_ranges:
        if end_idx <= start_idx:
            continue
        periods.append((int(csv_frame_ids[start_idx]), int(csv_frame_ids[end_idx - 1])))
    return periods


def good_slices_after_excludes(
    global_start: int,
    global_end: int,
    bad_excludes: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Half-open good slices = global range minus bad exclude ranges."""
    if global_end <= global_start:
        return []
    good: list[tuple[int, int]] = [(global_start, global_end)]
    for bad_start, bad_end in sorted(bad_excludes):
        if bad_end <= bad_start:
            continue
        bad_start = max(bad_start, global_start)
        bad_end = min(bad_end, global_end)
        if bad_end <= bad_start:
            continue
        next_good: list[tuple[int, int]] = []
        for g0, g1 in good:
            if bad_end <= g0 or bad_start >= g1:
                next_good.append((g0, g1))
            else:
                if g0 < bad_start:
                    next_good.append((g0, bad_start))
                if bad_end < g1:
                    next_good.append((bad_end, g1))
        good = next_good
    return [(a, b) for a, b in good if b > a]


def load_regions_npz(session_dir: Path) -> np.lib.npyio.NpzFile:
    return np.load(session_dir / REGIONS_FILENAME, allow_pickle=True)
