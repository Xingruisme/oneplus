"""Per-region data quality labels for capacitance session recordings.

Sidecar file: ``region_quality.csv`` next to ``capacitance.csv`` with columns
``region_idx,region_name,quality``. Quality is ``good``, ``bad``, or empty
(unlabeled). Also mirrored into ``metadata.json`` under ``region_quality_labels``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from oneplus_strategies import region_count, region_label

QUALITY_FILENAME = "region_quality.csv"
QUALITY_GOOD = "good"
QUALITY_BAD = "bad"
VALID_QUALITIES = frozenset({QUALITY_GOOD, QUALITY_BAD})


def region_quality_path_for_session(session_dir: Path) -> Path:
    return session_dir / QUALITY_FILENAME


def load_region_quality_labels(session_dir: Path) -> dict[int, str]:
    """Return ``{region_idx: quality}`` for labeled regions only (good/bad)."""
    path = region_quality_path_for_session(session_dir)
    if not path.is_file():
        return {}
    out: dict[int, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            quality = (row.get("quality") or "").strip().lower()
            if quality not in VALID_QUALITIES:
                continue
            try:
                region_idx = int(row["region_idx"])
            except (KeyError, TypeError, ValueError):
                continue
            out[region_idx] = quality
    return out


def save_region_quality_labels(session_dir: Path, labels: dict[int, str]) -> None:
    path = region_quality_path_for_session(session_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    num_regions = region_count(session_dir)
    region_names = [region_label(session_dir, region_idx) for region_idx in range(num_regions)]
    _write_region_quality_csv(path, region_names, labels)


def _write_region_quality_csv(
    path: Path,
    region_names: list[str],
    labels: dict[int, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["region_idx", "region_name", "quality"])
        for region_idx, name in enumerate(region_names):
            quality = labels.get(region_idx, "")
            if quality not in VALID_QUALITIES:
                quality = ""
            writer.writerow([region_idx, name, quality])


def reset_region_quality_labels(
    session_dir: Path,
    *,
    region_names: list[str] | None = None,
) -> bool:
    """Clear all per-region quality labels after ``regions.npz`` is re-saved.

    Returns True if any good/bad labels were cleared.
    """
    session_dir = Path(session_dir)
    had_labels = bool(load_region_quality_labels(session_dir))
    if region_names is None:
        num_regions = region_count(session_dir)
        region_names = [region_label(session_dir, region_idx) for region_idx in range(num_regions)]
    _write_region_quality_csv(region_quality_path_for_session(session_dir), region_names, {})
    sync_metadata_region_quality_names(session_dir, region_names, {})
    return had_labels


def sync_metadata_region_quality_names(
    session_dir: Path,
    region_names: list[str],
    labels: dict[int, str],
) -> None:
    meta_path = session_dir / "metadata.json"
    if not meta_path.is_file():
        return
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    metadata["region_quality_labels"] = [
        {
            "region_idx": region_idx,
            "region_name": name,
            "quality": labels.get(region_idx, "") if labels.get(region_idx) in VALID_QUALITIES else "",
        }
        for region_idx, name in enumerate(region_names)
    ]
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def sync_metadata_region_quality(session_dir: Path, labels: dict[int, str]) -> None:
    num_regions = region_count(session_dir)
    region_names = [region_label(session_dir, region_idx) for region_idx in range(num_regions)]
    sync_metadata_region_quality_names(session_dir, region_names, labels)


def set_region_quality(
    labels: dict[int, str],
    region_idx: int,
    quality: str | None,
) -> dict[int, str]:
    """Set or clear quality for one region. Returns the updated labels dict."""
    updated = dict(labels)
    if quality in VALID_QUALITIES:
        updated[region_idx] = quality
    else:
        updated.pop(region_idx, None)
    return updated


def good_region_indices(session_dir: Path) -> list[int]:
    """Region indices labeled ``good`` in ``session_dir``."""
    labels = load_region_quality_labels(session_dir)
    return sorted(idx for idx, quality in labels.items() if quality == QUALITY_GOOD)


def quality_display(quality: str | None) -> str:
    if quality == QUALITY_GOOD:
        return "good"
    if quality == QUALITY_BAD:
        return "bad"
    return "unlabeled"
