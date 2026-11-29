"""Read and write the per-session ``regions.npz`` contact-region file.

``measure_oneplus.py``, ``oneplus_view.py``, and ``oneplus_curate.py`` share
this layout so a human save and a rewritten recording autosave stay interchangeable.
One region contributes:

  region_N_name / _kind / _mask / _coords   full-sensor identity and footprint
  region_N_crops                            (frames, h, w) delta stack actually analysed
  region_N_crop_mask / _crop_centroid / _crop_bounds
  region_N_frame_<csv frame>_stats          per-frame region statistics

Fingers are saved as a fixed square crop centred on the contact; a palm is saved
as its full blob bounding box, since an 8x8 square would truncate it.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from region_quality_labels import reset_region_quality_labels
from region_stats import (
    FINGER_DEFAULT_NAMES,
    auto_detect_touch_regions,
    calculate_region_stats,
    coalesce_bipolar_touch_regions,
    default_finger_name,
    default_palm_name,
    is_palm_mask,
    order_fingers_anatomically,
)
from regions_save_periods import (
    REGIONS_FILENAME,
    frame_indices_for_periods,
    periods_from_draft_ranges,
)

CAP_FILENAME = "capacitance.csv"

DEFAULT_PATCH_SIZE = 8


def _npz_flag(npz, key: str) -> bool:
    if key not in npz:
        return False
    val = np.asarray(npz[key]).reshape(-1)
    return bool(val[0]) if val.size else False


def is_manual_regions_npz(npz) -> bool:
    """True if a human tool wrote this file, not the end-of-recording autosave.

    Recording monitors stamp ``auto_detected=True`` (and often
    ``locked_at_record_start`` / ``detect_window_*``). ``measure_oneplus`` and
    ``oneplus_curate`` write per-frame stats and/or ``save_periods``, and now
    also ``auto_detected=False``.
    """
    if _npz_flag(npz, "locked_at_record_start"):
        # Live finger boxes the recorder froze — keep them. Rewriting with
        # measure's 8×8 abs-footprint crops drops Pixel 4 +/− dipoles and
        # is why oneplus_view looked worse than the live CPG traces.
        return True
    if _npz_flag(npz, "auto_detected"):
        return False
    keys = set(npz.files) if hasattr(npz, "files") else set(npz)
    if "save_periods" in keys or "exclude_periods" in keys:
        return True
    if any("frame_" in key and key.endswith("_stats") for key in keys):
        return True
    return "auto_detected" in keys


def is_auto_region_name(name: str) -> bool:
    """True if ``name`` is an auto-generated default (not a user-typed label).

    Auto names are the finger defaults (thumb…little), ``region_N`` fallbacks,
    and palm defaults (``palm`` / ``palm_N``). These get recomputed by kind on
    every auto-detect, so a stale finger-style default never sticks to a palm.
    """
    if name in FINGER_DEFAULT_NAMES:
        return True
    if re.fullmatch(r"region_\d+", name):
        return True
    return bool(re.fullmatch(r"palm(_\d+)?", name))


def mean_abs_footprint(measured: np.ndarray) -> np.ndarray:
    """Whole-recording mean |Δ| — the footprint ``measure_oneplus`` detects on."""
    return np.abs(np.asarray(measured)).mean(axis=0)


def detect_named_touch_regions(
    footprint: np.ndarray,
    *,
    preserved_names: list[str] | None = None,
    signed_footprint: np.ndarray | None = None,
) -> list[tuple[np.ndarray, str]]:
    """Detect fingers/palms and name them the same way ``measure_oneplus`` does.

    Detection runs on ``footprint`` (mean |Δ| over the recording). Fingers are
    ordered thumb→little by anatomy; palms left-to-right. A preserved name is
    kept only when it is a custom label, not an auto default such as ``region_6``.
    Pass ``signed_footprint`` on Pixel 4 so a +/− dipole stays one region.
    """
    finger_masks, palm_masks = auto_detect_touch_regions(footprint)
    if signed_footprint is not None:
        finger_masks, palm_masks = coalesce_bipolar_touch_regions(
            finger_masks, palm_masks, signed_footprint
        )
    if not finger_masks and not palm_masks:
        return []

    n_fingers = len(finger_masks)
    ordered = [
        ("finger", mask) for mask in order_fingers_anatomically(finger_masks, footprint)
    ]
    palms = sorted(
        palm_masks,
        key=lambda mask: calculate_region_stats(mask, footprint)["centroid_x"],
    )
    ordered += [("palm", mask) for mask in palms]

    regions: list[tuple[np.ndarray, str]] = []
    for idx, (kind, mask) in enumerate(ordered):
        default = (
            default_palm_name(idx - n_fingers)
            if kind == "palm"
            else default_finger_name(idx, n_fingers)
        )
        preserved = (
            preserved_names[idx]
            if preserved_names is not None and idx < len(preserved_names)
            else None
        )
        name = preserved if (preserved and not is_auto_region_name(preserved)) else default
        regions.append((mask.copy(), name))
    return regions


def session_has_manual_regions(session_dir: Path) -> bool:
    """True when ``regions.npz`` was written by measure/curate, not a recording lock."""
    path = Path(session_dir) / REGIONS_FILENAME
    if not path.is_file():
        return False
    try:
        npz = np.load(path, allow_pickle=True)
    except OSError:
        return False
    try:
        return is_manual_regions_npz(npz)
    finally:
        npz.close()


def ensure_measure_regions(session_dir: Path, *, verbose: bool = True) -> bool:
    """Make ``regions.npz`` match what ``measure_oneplus`` would show.

    Human-saved files and live ``locked_at_record_start`` boxes are left
    alone. Other recording autosaves are replaced with the same
    whole-recording detect + 8×8 crop save measure uses.

    Returns True when the file was rewritten.
    """
    session_dir = Path(session_dir)
    if session_has_manual_regions(session_dir):
        return False

    npz_path = session_dir / REGIONS_FILENAME
    if verbose:
        if npz_path.is_file():
            print(
                f"  {REGIONS_FILENAME} is a recording autosave — detecting "
                "regions the same way as measure_oneplus"
            )
        else:
            print(
                f"  No {REGIONS_FILENAME} — detecting regions the same way as "
                "measure_oneplus"
            )

    from oneplus_capacitance import load_capacitance_session

    csv_path = session_dir / CAP_FILENAME
    if not csv_path.is_file():
        if verbose:
            print(f"  Cannot detect regions: missing {csv_path.name}")
        return False

    try:
        session = load_capacitance_session(csv_path)
    except (OSError, ValueError) as exc:
        if verbose:
            print(f"  Cannot detect regions: {exc}")
        return False

    measured = session.delta.astype(np.float32, copy=False)
    if measured.size == 0:
        if verbose:
            print("  Auto-detect found no capacitance frames; leaving existing file")
        return False

    signed = None
    if measured.ndim == 3 and measured.shape[1:] == (15, 32):
        signed = np.asarray(measured).mean(axis=0)
    regions = detect_named_touch_regions(
        mean_abs_footprint(measured), signed_footprint=signed
    )
    if not regions:
        if verbose:
            print("  Auto-detect found no touch regions; leaving existing file")
        return False

    save_regions_npz(
        session_dir,
        measured,
        session.frame_ids.astype(np.int64),
        regions,
        period_slices=[(0, int(measured.shape[0]))],
        patch_size=DEFAULT_PATCH_SIZE,
        source_file=str(session_dir),
    )
    if verbose:
        names = ", ".join(name for _mask, name in regions)
        n_palm = sum(1 for mask, _name in regions if is_palm_mask(mask))
        n_fingers = len(regions) - n_palm
        print(
            f"  Saved {n_fingers} finger and {n_palm} palm region(s) "
            f"({names}) -> {npz_path}"
        )
    return True


def sanitize_region_name(name: str) -> str:
    """Keep alphanumeric, underscore, and hyphen; collapse other chars."""
    cleaned = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE)
    return cleaned[:64]


def finalize_region_names(names: list[str]) -> list[str]:
    """Ensure unique sanitized names (append _2, _3, … on collision)."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for name in names:
        base = sanitize_region_name(name) or "region"
        count = seen.get(base, 0) + 1
        seen[base] = count
        result.append(base if count == 1 else f"{base}_{count}")
    return result


def crop_bounds_for_region(
    region_mask: np.ndarray,
    reference_frame: np.ndarray,
    *,
    crop_size: int,
) -> tuple[tuple[int, int, int, int], int, tuple[int, int]]:
    """Crop window for one region: ``((y0, y1, x0, x1), offset_before, (cy, cx))``.

    ``offset_before`` is how far the window starts above/left of the centroid; the
    caller needs it to pad a crop clipped by the sensor edge back to full size.
    """
    img_h, img_w = reference_frame.shape
    y_coords, x_coords = np.where(region_mask)
    stats = calculate_region_stats(region_mask, reference_frame)
    cy, cx = stats["centroid_y"], stats["centroid_x"]

    if is_palm_mask(region_mask):
        # Palm: save the full blob bounding box, not a fixed square crop
        # (a 13x20 palm would be truncated by an 8x8 crop).
        bounds = (
            int(y_coords.min()),
            int(y_coords.max()) + 1,
            int(x_coords.min()),
            int(x_coords.max()) + 1,
        )
        return bounds, 0, (cy, cx)  # crops always match the bounds; no padding

    if stats["pixel_count"] <= 2 and (
        stats["height_pixels"] <= 2 or stats["width_pixels"] <= 2
    ):
        offset_before = crop_size // 2 - 1 if crop_size > 2 else 0
        offset_after = crop_size - offset_before
    else:
        offset_before = crop_size // 2
        offset_after = crop_size // 2
    bounds = (
        max(0, cy - offset_before),
        min(img_h, cy + offset_after),
        max(0, cx - offset_before),
        min(img_w, cx + offset_after),
    )
    return bounds, offset_before, (cy, cx)


def _pad_to_expected(
    crop: np.ndarray,
    expected_shape: tuple[int, int],
    *,
    offset_before: int,
    centroid: tuple[int, int],
) -> np.ndarray:
    """Place an edge-clipped crop back into a full-size window."""
    if crop.shape == expected_shape:
        return crop
    cy, cx = centroid
    padded = np.zeros(expected_shape, dtype=crop.dtype)
    y_offset = max(0, offset_before - cy)
    x_offset = max(0, offset_before - cx)
    padded[y_offset : y_offset + crop.shape[0], x_offset : x_offset + crop.shape[1]] = crop
    return padded


def build_regions_payload(
    measured: np.ndarray,
    csv_frame_ids: np.ndarray,
    regions: list[tuple[np.ndarray, str]],
    *,
    period_slices: list[tuple[int, int]],
    patch_size: int = DEFAULT_PATCH_SIZE,
    exclude_slices: list[tuple[int, int]] | None = None,
    tolerance: float = 1.0,
    source_file: str = "",
    selected_pixels: dict[int, list[tuple[int, int]]] | None = None,
) -> dict:
    """Assemble the ``regions.npz`` contents for one session.

    ``period_slices`` and ``exclude_slices`` are half-open indices into
    ``measured``; they are converted to inclusive CSV frame ids on the way out so
    the file stays valid even if the CSV is later re-read with different filtering.

    ``selected_pixels`` maps a region index to the ``(row, col)`` crop pixels a
    human chose to read that region from, overriding the automatic pick; stored
    flat (row-major into the crop) as ``region_N_selected_pixels``.
    """
    if not regions:
        raise ValueError("no regions to save")
    if not period_slices:
        raise ValueError("no save periods: end must be after start")

    region_names = finalize_region_names([name for _mask, name in regions])
    periods_csv = periods_from_draft_ranges(period_slices, csv_frame_ids)
    frame_indices = frame_indices_for_periods(csv_frame_ids, periods_csv)
    if not frame_indices:
        raise ValueError("save periods contain no frames")

    combined_mask = np.zeros_like(regions[0][0], dtype=bool)
    for mask, _name in regions:
        combined_mask |= mask

    payload: dict = {
        "combined_mask": combined_mask,
        "num_regions": len(regions),
        "region_names": np.array(region_names, dtype=object),
        "tolerance": tolerance,
        "source_file": source_file,
        "start_frame": int(frame_indices[0]),
        "end_frame": int(frame_indices[-1]),
        "num_frames_captured": len(frame_indices),
        "frame_indices": np.array(frame_indices),
        "save_periods": np.array(periods_csv, dtype=int),
        "num_save_periods": len(period_slices),
        "exclude_periods": np.array(
            periods_from_draft_ranges(list(exclude_slices or []), csv_frame_ids),
            dtype=int,
        ),
        "auto_detected": False,
    }

    crop_size = int(patch_size)
    first_frame = measured[period_slices[0][0]]
    for idx, ((region_mask, _old_name), name) in enumerate(zip(regions, region_names)):
        y_coords, x_coords = np.where(region_mask)
        palm_region = is_palm_mask(region_mask)
        payload[f"region_{idx}_name"] = name
        payload[f"region_{idx}_kind"] = "palm" if palm_region else "finger"
        payload[f"region_{idx}_mask"] = region_mask
        payload[f"region_{idx}_coords"] = np.column_stack((y_coords, x_coords))

        bounds, offset_before, centroid = crop_bounds_for_region(
            region_mask, first_frame, crop_size=crop_size
        )
        y_min, y_max, x_min, x_max = bounds
        expected_shape = (
            (y_max - y_min, x_max - x_min) if palm_region else (crop_size, crop_size)
        )

        crops = []
        for slice_start, slice_end in period_slices:
            for array_idx in range(slice_start, slice_end):
                frame_data = measured[array_idx]
                crops.append(
                    _pad_to_expected(
                        frame_data[y_min:y_max, x_min:x_max],
                        expected_shape,
                        offset_before=offset_before,
                        centroid=centroid,
                    )
                )
                csv_frame = int(csv_frame_ids[array_idx])
                payload[f"region_{idx}_frame_{csv_frame}_stats"] = calculate_region_stats(
                    region_mask, frame_data
                )

        payload[f"region_{idx}_crops"] = np.stack(crops, axis=0)
        payload[f"region_{idx}_crop_mask"] = _pad_to_expected(
            region_mask[y_min:y_max, x_min:x_max],
            expected_shape,
            offset_before=offset_before,
            centroid=centroid,
        )
        payload[f"region_{idx}_crop_centroid"] = centroid
        payload[f"region_{idx}_crop_bounds"] = (y_min, y_max, x_min, x_max)
        chosen = (selected_pixels or {}).get(idx)
        if chosen:
            width = expected_shape[1]
            payload[f"region_{idx}_selected_pixels"] = np.array(
                sorted(int(row) * width + int(col) for row, col in chosen), dtype=int
            )
    return payload


def save_regions_npz(
    session_dir: Path,
    measured: np.ndarray,
    csv_frame_ids: np.ndarray,
    regions: list[tuple[np.ndarray, str]],
    *,
    period_slices: list[tuple[int, int]],
    patch_size: int = DEFAULT_PATCH_SIZE,
    exclude_slices: list[tuple[int, int]] | None = None,
    tolerance: float = 1.0,
    source_file: str | None = None,
    selected_pixels: dict[int, list[tuple[int, int]]] | None = None,
    reset_quality_labels: bool = True,
) -> dict:
    """Write ``regions.npz`` and reset the now-stale per-region quality labels.

    Returns the payload so the caller can report what it wrote without reloading.
    """
    session_dir = Path(session_dir)
    payload = build_regions_payload(
        measured,
        csv_frame_ids,
        regions,
        period_slices=period_slices,
        patch_size=patch_size,
        exclude_slices=exclude_slices,
        tolerance=tolerance,
        source_file=source_file if source_file is not None else str(session_dir),
        selected_pixels=selected_pixels,
    )
    np.savez(session_dir / REGIONS_FILENAME, **payload)
    if reset_quality_labels:
        region_names = [str(name) for name in payload["region_names"]]
        payload["cleared_quality_labels"] = reset_region_quality_labels(
            session_dir, region_names=region_names
        )
    return payload


def load_saved_regions(session_dir: Path) -> list[tuple[np.ndarray, str, str]]:
    """Return ``(full-sensor mask, name, kind)`` for each saved region, or []."""
    path = Path(session_dir) / REGIONS_FILENAME
    if not path.is_file():
        return []
    npz = np.load(path, allow_pickle=True)
    regions: list[tuple[np.ndarray, str, str]] = []
    for idx in range(int(npz["num_regions"]) if "num_regions" in npz.files else 0):
        mask_key = f"region_{idx}_mask"
        if mask_key not in npz.files:
            continue
        name_key = f"region_{idx}_name"
        kind_key = f"region_{idx}_kind"
        mask = np.asarray(npz[mask_key], dtype=bool)
        name = str(npz[name_key]) if name_key in npz.files else f"region_{idx}"
        kind = str(npz[kind_key]) if kind_key in npz.files else (
            "palm" if is_palm_mask(mask) else "finger"
        )
        regions.append((mask, name, kind))
    return regions
