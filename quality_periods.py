"""Per-region good time stretches for a capacitance session.

``quality_periods.json`` is the editable record of which elapsed-time intervals
a human marked as good on each saved region. Times are elapsed seconds
from the aligned region start — the same clock ``oneplus_view.py`` plots and
``motion_periods.json`` uses.

``2`` / subtract mode cuts a stretch out of the good set. A leftover ``bad``
list is kept in the file for older marks but is not painted as a second class.
"""

from __future__ import annotations

import json
from pathlib import Path

from motion_periods import normalize_intervals

QUALITY_PERIODS_FILENAME = "quality_periods.json"
QUALITY_GOOD = "good"
QUALITY_BAD = "bad"
VALID_PERIOD_QUALITIES = frozenset({QUALITY_GOOD, QUALITY_BAD})


def quality_periods_path(session_dir: Path | str) -> Path:
    return Path(session_dir) / QUALITY_PERIODS_FILENAME


def subtract_interval(
    intervals: list[tuple[float, float]], span: tuple[float, float]
) -> list[tuple[float, float]]:
    """Remove ``span`` from each interval; leftover fragments are kept."""
    cut_start, cut_stop = sorted((float(span[0]), float(span[1])))
    remaining: list[tuple[float, float]] = []
    for start, stop in intervals:
        if stop <= cut_start or start >= cut_stop:
            remaining.append((start, stop))
            continue
        if start < cut_start:
            remaining.append((start, cut_start))
        if stop > cut_stop:
            remaining.append((cut_stop, stop))
    return normalize_intervals(remaining)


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


def _load_document(session_dir: Path | str) -> dict:
    path = quality_periods_path(session_dir)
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
    path = quality_periods_path(session_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def load_region_quality_periods(
    session_dir: Path | str, region_idx: int
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return ``(good, bad)`` intervals for one region."""
    document = _load_document(session_dir)
    region = document["regions"].get(str(int(region_idx)), {})
    if not isinstance(region, dict):
        return [], []
    return _saved_intervals(region.get("good")), _saved_intervals(region.get("bad"))


def load_all_region_quality_periods(
    session_dir: Path | str,
) -> dict[int, tuple[list[tuple[float, float]], list[tuple[float, float]]]]:
    """Return ``{region_idx: (good, bad)}`` for every region that has marks."""
    document = _load_document(session_dir)
    out: dict[int, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
    for key, region in document["regions"].items():
        try:
            region_idx = int(key)
        except (TypeError, ValueError):
            continue
        if not isinstance(region, dict):
            continue
        good = _saved_intervals(region.get("good"))
        bad = _saved_intervals(region.get("bad"))
        if good or bad:
            out[region_idx] = (good, bad)
    return out


def copy_quality_periods_to_regions(
    session_dir: Path | str,
    source_idx: int,
    dest_indices: list[int],
    dest_names: dict[int, str],
) -> list[int]:
    """Copy the source region's good/bad intervals onto each destination.

    Returns the destination indices that were written. The source region is
    skipped if it appears in ``dest_indices``.
    """
    good, bad = load_region_quality_periods(session_dir, source_idx)
    written: list[int] = []
    for dest_idx in dest_indices:
        dest_idx = int(dest_idx)
        if dest_idx == int(source_idx):
            continue
        save_region_quality_periods(
            session_dir,
            dest_idx,
            dest_names.get(dest_idx, f"region_{dest_idx}"),
            list(good),
            list(bad),
        )
        written.append(dest_idx)
    return written


def save_region_quality_periods(
    session_dir: Path | str,
    region_idx: int,
    region_name: str,
    good: list[tuple[float, float]],
    bad: list[tuple[float, float]],
) -> Path:
    document = _load_document(session_dir)
    document.setdefault("version", 1)
    document.setdefault(
        "time_reference",
        "elapsed seconds from the aligned region start",
    )
    document["regions"][str(int(region_idx))] = {
        "region_name": region_name,
        "good": [
            [round(start, 6), round(stop, 6)]
            for start, stop in normalize_intervals(good)
        ],
        "bad": [
            [round(start, 6), round(stop, 6)]
            for start, stop in normalize_intervals(bad)
        ],
    }
    _save_document(session_dir, document)
    return quality_periods_path(session_dir)


def add_quality_period(
    good: list[tuple[float, float]],
    bad: list[tuple[float, float]],
    quality: str,
    start: float,
    stop: float,
    *,
    duration_s: float | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Add a good stretch, or subtract that stretch from good.

    ``quality="good"`` unions ``[start, stop]`` into the good set.
    ``quality="bad"`` cuts ``[start, stop]`` out of good and does not add a
    separate bad mark.
    """
    span = normalize_intervals([(start, stop)], duration_s=duration_s)
    if not span or quality not in VALID_PERIOD_QUALITIES:
        return normalize_intervals(good), normalize_intervals(bad)
    marked = span[0]
    if quality == QUALITY_GOOD:
        return normalize_intervals(good + [marked]), subtract_interval(bad, marked)
    return subtract_interval(good, marked), normalize_intervals(bad)


def remove_quality_period_at(
    good: list[tuple[float, float]],
    bad: list[tuple[float, float]],
    when: float,
    *,
    quality: str | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], bool]:
    """Remove the good period covering ``when``.

    Both add-good and subtract modes edit the good set. Leftover ``bad``
    intervals are only cleared when ``quality`` is ``None``.
    """
    removed = False
    next_good = list(good)
    next_bad = list(bad)
    if quality in (None, QUALITY_GOOD, QUALITY_BAD):
        filtered = [
            interval for interval in next_good if not interval[0] <= when <= interval[1]
        ]
        removed = removed or len(filtered) != len(next_good)
        next_good = filtered
    if quality is None:
        filtered = [
            interval for interval in next_bad if not interval[0] <= when <= interval[1]
        ]
        removed = removed or len(filtered) != len(next_bad)
        next_bad = filtered
    return next_good, next_bad, removed
