"""Persist automatic and manually revised motion periods for saved regions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MOTION_PERIODS_FILENAME = "motion_periods.json"


def motion_periods_path(session_dir: Path | str) -> Path:
    return Path(session_dir) / MOTION_PERIODS_FILENAME


def normalize_intervals(
    intervals: list[tuple[float, float]] | list[list[float]],
    *,
    duration_s: float | None = None,
) -> list[tuple[float, float]]:
    """Sort, clamp, and merge overlapping elapsed-time intervals."""
    cleaned: list[tuple[float, float]] = []
    for raw_start, raw_stop in intervals:
        start, stop = sorted((float(raw_start), float(raw_stop)))
        start = max(0.0, start)
        if duration_s is not None:
            stop = min(float(duration_s), stop)
        if np.isfinite(start) and np.isfinite(stop) and stop > start:
            cleaned.append((start, stop))
    cleaned.sort()

    merged: list[tuple[float, float]] = []
    for start, stop in cleaned:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return merged


def intervals_to_mask(t_elapsed: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    """Convert inclusive elapsed-time intervals into a per-sample mask."""
    t_elapsed = np.asarray(t_elapsed, dtype=float)
    mask = np.zeros(len(t_elapsed), dtype=bool)
    for start, stop in intervals:
        mask |= (t_elapsed >= start) & (t_elapsed <= stop)
    return mask


def _load_document(session_dir: Path | str) -> dict:
    path = motion_periods_path(session_dir)
    if not path.is_file():
        return {"version": 1, "regions": {}}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": 1, "regions": {}}
    if not isinstance(document, dict) or not isinstance(document.get("regions"), dict):
        return {"version": 1, "regions": {}}
    return document


def _save_document(session_dir: Path | str, document: dict) -> None:
    path = motion_periods_path(session_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _saved_intervals(value: object) -> list[tuple[float, float]]:
    if not isinstance(value, list):
        return []
    intervals: list[tuple[float, float]] = []
    for item in value:
        if not isinstance(item, list) or len(item) != 2:
            continue
        try:
            intervals.append((float(item[0]), float(item[1])))
        except (TypeError, ValueError):
            continue
    return normalize_intervals(intervals)


def load_region_periods(
    session_dir: Path | str, region_idx: int
) -> tuple[list[tuple[float, float]], list[tuple[float, float]] | None]:
    """Return ``(automatic, manual)``; manual is None until explicitly edited."""
    document = _load_document(session_dir)
    region = document["regions"].get(str(int(region_idx)), {})
    if not isinstance(region, dict):
        return [], None
    automatic = _saved_intervals(region.get("automatic"))
    manual_raw = region.get("manual")
    manual = _saved_intervals(manual_raw) if isinstance(manual_raw, list) else None
    return automatic, manual


def save_automatic_periods(
    session_dir: Path | str,
    region_idx: int,
    region_name: str,
    intervals: list[tuple[float, float]],
) -> None:
    """Store the latest detector output without changing a manual override."""
    document = _load_document(session_dir)
    key = str(int(region_idx))
    region = document["regions"].setdefault(key, {})
    saved = [[round(start, 6), round(stop, 6)] for start, stop in normalize_intervals(intervals)]
    if region.get("region_name") == region_name and region.get("automatic") == saved:
        return
    region["region_name"] = region_name
    region["automatic"] = saved
    region.setdefault("manual", None)
    _save_document(session_dir, document)


def save_manual_periods(
    session_dir: Path | str,
    region_idx: int,
    region_name: str,
    intervals: list[tuple[float, float]],
) -> None:
    """Save an explicit manual override, including an intentionally empty one."""
    document = _load_document(session_dir)
    region = document["regions"].setdefault(str(int(region_idx)), {})
    region["region_name"] = region_name
    region["manual"] = [
        [round(start, 6), round(stop, 6)] for start, stop in normalize_intervals(intervals)
    ]
    _save_document(session_dir, document)


def clear_manual_periods(session_dir: Path | str, region_idx: int) -> None:
    """Return a region to its stored/recomputed automatic periods."""
    document = _load_document(session_dir)
    region = document["regions"].get(str(int(region_idx)))
    if not isinstance(region, dict) or region.get("manual") is None:
        return
    region["manual"] = None
    _save_document(session_dir, document)
