#!/usr/bin/env python3
"""Auto-save detected touch regions after a live recording session.

Running ``measure_oneplus.py`` by hand to draw regions after every capture is
tedious. This module reproduces exactly what ``measure_oneplus.py`` writes to
``regions.npz`` — same schema, same crop geometry — but sources the
regions from the automatic whole-hand detector (``auto_detect_touch_regions``)
instead of the interactive UI, and does it unattended at session end.

Detection runs on the mean-absolute footprint over a stable middle window of
the recording (``[start_s, total − tail_trim_s]`` by default 20 s … end−10 s),
which skips the noisy settle-in at the start and any lift-off at the end.
Fingers are named anatomically (thumb→little via ``order_fingers_anatomically``)
and palms as ``palm``, matching the live monitors and the manual tool.

The resulting NPZ is a drop-in for ``oneplus_view.py`` and
``oneplus_strategies.py`` (both re-read pixels from ``capacitance.csv`` using
the saved crop bounds + mask, so palm CPG extraction stays mask-aware).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from oneplus_capacitance import load_capacitance_session
from region_stats import (
    auto_detect_touch_regions,
    calculate_region_stats,
    coalesce_bipolar_touch_regions,
    default_finger_name,
    default_palm_name,
    is_palm_mask,
    order_fingers_anatomically,
)

CAP_CSV_NAME = "capacitance.csv"
REGIONS_FILENAME = "regions.npz"

# Default detection window: skip the first ``START_S`` seconds (hand settling)
# and the last ``TAIL_TRIM_S`` seconds (lift-off), matching the user's request.
DEFAULT_START_S = 20.0
DEFAULT_TAIL_TRIM_S = 10.0
DEFAULT_PATCH_SIZE = 6


def _resolve_window(
    elapsed: np.ndarray, start_s: float, tail_trim_s: float
) -> tuple[int, int] | None:
    """Return ``[start_idx, end_idx)`` for elapsed ∈ [start_s, total−tail_trim_s].

    Returns ``None`` when the recording is too short to leave a usable middle
    window (e.g. under ~start_s+tail_trim_s seconds).
    """
    if elapsed.size == 0:
        return None
    total = float(elapsed[-1])
    end_cutoff = total - tail_trim_s
    if end_cutoff <= start_s:
        return None
    start_idx = int(np.searchsorted(elapsed, start_s, side="left"))
    end_idx = int(np.searchsorted(elapsed, end_cutoff, side="right"))
    if end_idx - start_idx < 2:
        return None
    return start_idx, end_idx


def _crop_bounds_for_region(
    region_mask: np.ndarray,
    stats: dict,
    *,
    palm_region: bool,
    crop_size: int,
    img_h: int,
    img_w: int,
) -> tuple[int, int, int, int, int]:
    """Bounding box for a region's crop, mirroring measure_oneplus.save_regions."""
    cy, cx = stats["centroid_y"], stats["centroid_x"]
    pixel_count = stats["pixel_count"]
    region_height = stats["height_pixels"]
    region_width = stats["width_pixels"]
    if palm_region:
        y_coords, x_coords = np.where(region_mask)
        y_min = int(y_coords.min())
        y_max = int(y_coords.max()) + 1
        x_min = int(x_coords.min())
        x_max = int(x_coords.max()) + 1
        offset_before = 0
    elif pixel_count <= 2 and (region_height <= 2 or region_width <= 2):
        offset_before = crop_size // 2 - 1 if crop_size > 2 else 0
        offset_after = crop_size - offset_before
        y_min = max(0, cy - offset_before)
        y_max = min(img_h, cy + offset_after)
        x_min = max(0, cx - offset_before)
        x_max = min(img_w, cx + offset_after)
    else:
        offset_before = crop_size // 2
        offset_after = crop_size // 2
        y_min = max(0, cy - offset_before)
        y_max = min(img_h, cy + offset_after)
        x_min = max(0, cx - offset_before)
        x_max = min(img_w, cx + offset_after)
    return y_min, y_max, x_min, x_max, offset_before


def build_regions_npz(
    run_dir: Path,
    *,
    start_s: float = DEFAULT_START_S,
    tail_trim_s: float = DEFAULT_TAIL_TRIM_S,
    patch_size: int = DEFAULT_PATCH_SIZE,
    verbose: bool = True,
) -> Path | None:
    """Detect touch regions and save ``regions.npz`` for ``run_dir``.

    Returns the written path, or ``None`` when nothing was saved (no capacitance
    CSV, recording too short for the window, or no touch region detected).
    """
    run_dir = Path(run_dir)
    csv_path = run_dir / CAP_CSV_NAME
    if not csv_path.is_file():
        if verbose:
            print(f"Auto-save skipped: {csv_path} not found.")
        return None

    try:
        session = load_capacitance_session(csv_path)
    except (ValueError, OSError) as exc:
        if verbose:
            print(f"Auto-save skipped: could not read {csv_path.name} ({exc}).")
        return None

    delta = session.delta  # (T, H, W)
    elapsed = session.elapsed_s
    frame_ids = session.frame_ids
    if delta.shape[0] == 0:
        if verbose:
            print("Auto-save skipped: no capacitance frames.")
        return None

    window = _resolve_window(elapsed, start_s, tail_trim_s)
    if window is None:
        if verbose:
            print(
                f"Auto-save skipped: recording too short for a "
                f"[{start_s:.0f}s, end−{tail_trim_s:.0f}s] window "
                f"(total {float(elapsed[-1]):.1f}s)."
            )
        return None
    start_idx, end_idx = window

    footprint = np.abs(delta[start_idx:end_idx]).mean(axis=0)
    finger_masks, palm_masks = auto_detect_touch_regions(footprint)
    # Pixel 4 15×32 STM FTS: each fingertip is a +/− dipole. Merge split
    # lobes so saved regions match the live bipolar detector.
    if delta.shape[1:] == (15, 32):
        signed_footprint = delta[start_idx:end_idx].mean(axis=0)
        finger_masks, palm_masks = coalesce_bipolar_touch_regions(
            finger_masks, palm_masks, signed_footprint
        )
    if not finger_masks and not palm_masks:
        if verbose:
            print("Auto-save skipped: no touch region detected in the window.")
        return None

    n_fingers = len(finger_masks)
    ordered: list[tuple[str, np.ndarray]] = [
        ("finger", mask) for mask in order_fingers_anatomically(finger_masks, footprint)
    ]

    def palm_centroid_x(mask: np.ndarray) -> float:
        return calculate_region_stats(mask, footprint)["centroid_x"]

    ordered += [("palm", mask) for mask in sorted(palm_masks, key=palm_centroid_x)]

    names: list[str] = []
    for idx, (kind, _mask) in enumerate(ordered):
        if kind == "palm":
            names.append(default_palm_name(idx - n_fingers))
        else:
            names.append(default_finger_name(idx, n_fingers))

    img_h, img_w = delta.shape[1], delta.shape[2]
    crop_size = int(patch_size)
    num_frames = end_idx - start_idx
    frame_indices = frame_ids[start_idx:end_idx].astype(int)
    start_frame = int(frame_ids[start_idx])
    end_frame = int(frame_ids[end_idx - 1])

    combined_mask = np.zeros((img_h, img_w), dtype=bool)
    for _kind, mask in ordered:
        combined_mask |= mask

    region_data: dict = {
        "combined_mask": combined_mask,
        "num_regions": len(ordered),
        "region_names": np.array(names, dtype=object),
        "tolerance": 1.0,
        "source_file": str(run_dir),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "num_frames_captured": num_frames,
        "frame_indices": np.array(frame_indices),
        "auto_detected": True,
        "detect_window_start_s": float(start_s),
        "detect_window_tail_trim_s": float(tail_trim_s),
    }

    for idx, ((kind, region_mask), name) in enumerate(zip(ordered, names)):
        palm_region = kind == "palm" or is_palm_mask(region_mask)
        y_coords, x_coords = np.where(region_mask)
        region_data[f"region_{idx}_name"] = name
        region_data[f"region_{idx}_kind"] = "palm" if palm_region else "finger"
        region_data[f"region_{idx}_mask"] = region_mask
        region_data[f"region_{idx}_coords"] = np.column_stack((y_coords, x_coords))

        stats_first = calculate_region_stats(region_mask, delta[start_idx])
        cy, cx = stats_first["centroid_y"], stats_first["centroid_x"]
        y_min, y_max, x_min, x_max, offset_before = _crop_bounds_for_region(
            region_mask,
            stats_first,
            palm_region=palm_region,
            crop_size=crop_size,
            img_h=img_h,
            img_w=img_w,
        )
        expected_shape = (
            (y_max - y_min, x_max - x_min) if palm_region else (crop_size, crop_size)
        )

        crops = []
        for array_idx in range(start_idx, end_idx):
            crop = delta[array_idx][y_min:y_max, x_min:x_max]
            if crop.shape != expected_shape:
                padded = np.zeros(expected_shape, dtype=crop.dtype)
                y_off = max(0, offset_before - cy)
                x_off = max(0, offset_before - cx)
                padded[y_off : y_off + crop.shape[0], x_off : x_off + crop.shape[1]] = crop
                crop = padded
            crops.append(crop)
        region_data[f"region_{idx}_crops"] = np.stack(crops, axis=0)

        crop_region_mask = region_mask[y_min:y_max, x_min:x_max]
        if crop_region_mask.shape != expected_shape:
            padded_mask = np.zeros(expected_shape, dtype=crop_region_mask.dtype)
            y_off = max(0, offset_before - cy)
            x_off = max(0, offset_before - cx)
            padded_mask[
                y_off : y_off + crop_region_mask.shape[0],
                x_off : x_off + crop_region_mask.shape[1],
            ] = crop_region_mask
            crop_region_mask = padded_mask
        region_data[f"region_{idx}_crop_mask"] = crop_region_mask
        region_data[f"region_{idx}_crop_centroid"] = (cy, cx)
        region_data[f"region_{idx}_crop_bounds"] = (y_min, y_max, x_min, x_max)

    output_file = run_dir / REGIONS_FILENAME
    np.savez(output_file, **region_data)

    if verbose:
        window_desc = (
            f"frames {start_frame}–{end_frame} "
            f"({elapsed[start_idx]:.1f}–{elapsed[end_idx - 1]:.1f}s, {num_frames} frames)"
        )
        summary = ", ".join(
            f"{name} ({'palm' if kind == 'palm' or is_palm_mask(mask) else 'finger'})"
            for (kind, mask), name in zip(ordered, names)
        )
        print(f"Auto-saved {len(ordered)} region(s) [{window_desc}] -> {output_file}")
        print(f"  Regions: {summary}")

    return output_file


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", type=Path, help="Session directory containing capacitance.csv")
    parser.add_argument("--start-s", type=float, default=DEFAULT_START_S)
    parser.add_argument("--tail-trim-s", type=float, default=DEFAULT_TAIL_TRIM_S)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    ns = parser.parse_args()
    result = build_regions_npz(
        ns.session_dir,
        start_s=ns.start_s,
        tail_trim_s=ns.tail_trim_s,
        patch_size=ns.patch_size,
    )
    raise SystemExit(0 if result is not None else 1)
