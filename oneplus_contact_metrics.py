#!/usr/bin/env python3
"""Derive OnePlus touch-like contact metrics from live capacitance delta maps."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from oneplus_capacitance import COLS, ROWS
from region_stats import auto_detect_finger_regions, default_finger_name

# Approximate display mapping (cap grid → screen pixels).
DISPLAY_WIDTH = 2000
DISPLAY_HEIGHT = 2800

# Empirical firmware pressure range from combined touch+cap sessions.
FIRMWARE_PRESSURE_MIN = 5
FIRMWARE_PRESSURE_MAX = 24
SUM_POS_LO = 5000.0
SUM_POS_HI = 22000.0

CONTACT_METRICS_FIELDS = (
    "timestamp_ms",
    "elapsed_s",
    "frame",
    "contact_index",
    "name",
    "centroid_row",
    "centroid_col",
    "x_px",
    "y_px",
    "area_pixels",
    "width_pixels",
    "height_pixels",
    "sum_pos",
    "peak_delta",
    "pressure_est",
    "touch_major_est",
)

CONTACT_OVERLAY_COLORS = (
    "#00e5ff",
    "#ff9100",
    "#76ff03",
    "#e040fb",
    "#ff5252",
)


@dataclass(frozen=True)
class ContactRegion:
    """One detected contact blob and derived metrics."""

    index: int
    name: str
    centroid_row: float
    centroid_col: float
    x_px: int
    y_px: int
    area_pixels: int
    width_pixels: int
    height_pixels: int
    sum_pos: float
    peak_delta: float
    mean_delta: float
    pressure_est: int
    touch_major_est: int
    bbox: tuple[int, int, int, int]  # y_min, y_max, x_min, x_max
    mask: np.ndarray = field(repr=False, compare=False)


def cap_coord_to_display_px(row: float, col: float) -> tuple[int, int]:
    """Map cap-grid centroid to approximate display pixels."""
    x_px = int(round(col * (DISPLAY_WIDTH - 1) / max(COLS - 1, 1)))
    y_px = int(round(row * (DISPLAY_HEIGHT - 1) / max(ROWS - 1, 1)))
    return x_px, y_px


def estimate_firmware_pressure(integrated_delta: float) -> int:
    """Map integrated |Δ| in blob to NT36532-style pressure (~5–24)."""
    if integrated_delta <= 0:
        return 0
    frac = np.clip(
        (integrated_delta - SUM_POS_LO) / max(SUM_POS_HI - SUM_POS_LO, 1.0),
        0.0,
        1.0,
    )
    return int(round(FIRMWARE_PRESSURE_MIN + frac * (FIRMWARE_PRESSURE_MAX - FIRMWARE_PRESSURE_MIN)))


def estimate_touch_major(area_pixels: int, width_pixels: int, height_pixels: int) -> int:
    """Contact-size proxy aligned with ABS_MT_TOUCH_MAJOR scale (~5–24)."""
    if area_pixels <= 0:
        return 0
    from_diameter = 2.0 * np.sqrt(area_pixels / np.pi)
    from_bbox = float(np.hypot(width_pixels, height_pixels))
    raw = 0.65 * from_diameter + 0.35 * from_bbox
    return int(round(np.clip(raw, FIRMWARE_PRESSURE_MIN, FIRMWARE_PRESSURE_MAX)))


def _integrated_blob_delta(blob_values: np.ndarray, delta_threshold: float) -> float:
    """Sum |Δ| for blob pixels above threshold on either polarity."""
    active = blob_values[np.abs(blob_values) > delta_threshold]
    if active.size == 0:
        active = blob_values
    return float(np.abs(active).sum()) if active.size else 0.0


def _weighted_centroid(mask: np.ndarray, data: np.ndarray) -> tuple[float, float]:
    rows, cols = np.where(mask)
    if rows.size == 0:
        return 0.0, 0.0
    weights = np.abs(data[mask])
    total = float(weights.sum())
    if total <= 0:
        return float(rows.mean()), float(cols.mean())
    return float((rows * weights).sum() / total), float((cols * weights).sum() / total)


def contact_from_mask(
    mask: np.ndarray,
    data: np.ndarray,
    *,
    index: int,
    name: str,
    delta_threshold: float,
) -> ContactRegion:
    rows, cols = np.where(mask)
    y_min, y_max = int(rows.min()), int(rows.max())
    x_min, x_max = int(cols.min()), int(cols.max())
    width_pixels = x_max - x_min + 1
    height_pixels = y_max - y_min + 1
    area_pixels = int(mask.sum())

    blob_values = data[mask]
    sum_pos = _integrated_blob_delta(blob_values, delta_threshold)
    peak_delta = float(np.max(np.abs(blob_values))) if blob_values.size else 0.0
    mean_delta = float(np.mean(np.abs(blob_values))) if blob_values.size else 0.0

    centroid_row, centroid_col = _weighted_centroid(mask, data)
    x_px, y_px = cap_coord_to_display_px(centroid_row, centroid_col)

    return ContactRegion(
        index=index,
        name=name,
        centroid_row=centroid_row,
        centroid_col=centroid_col,
        x_px=x_px,
        y_px=y_px,
        area_pixels=area_pixels,
        width_pixels=width_pixels,
        height_pixels=height_pixels,
        sum_pos=sum_pos,
        peak_delta=peak_delta,
        mean_delta=mean_delta,
        pressure_est=estimate_firmware_pressure(sum_pos),
        touch_major_est=estimate_touch_major(area_pixels, width_pixels, height_pixels),
        bbox=(y_min, y_max, x_min, x_max),
        mask=mask,
    )


def detect_contact_regions(
    data: np.ndarray,
    *,
    z_threshold: float = 2.0,
    min_size: int = 3,
    delta_threshold: float = 5.0,
) -> list[ContactRegion]:
    """Detect contact blobs and compute touch-like metrics for each."""
    masks = auto_detect_finger_regions(
        data,
        z_threshold=z_threshold,
        min_size=min_size,
    )
    if not masks:
        return []

    provisional: list[tuple[float, ContactRegion]] = []
    for mask in masks:
        region = contact_from_mask(
            mask,
            data,
            index=0,
            name="",
            delta_threshold=delta_threshold,
        )
        provisional.append((region.centroid_col, region))

    provisional.sort(key=lambda item: item[0])
    count = len(provisional)
    return [
        ContactRegion(
            index=idx,
            name=default_finger_name(idx, count),
            centroid_row=region.centroid_row,
            centroid_col=region.centroid_col,
            x_px=region.x_px,
            y_px=region.y_px,
            area_pixels=region.area_pixels,
            width_pixels=region.width_pixels,
            height_pixels=region.height_pixels,
            sum_pos=region.sum_pos,
            peak_delta=region.peak_delta,
            mean_delta=region.mean_delta,
            pressure_est=region.pressure_est,
            touch_major_est=region.touch_major_est,
            bbox=region.bbox,
            mask=region.mask,
        )
        for idx, (_col, region) in enumerate(provisional)
    ]


class ContactRegionTracker:
    """Keep stable contact ids across frames via nearest-centroid matching."""

    def __init__(self, max_contacts: int = 5) -> None:
        self.max_contacts = max_contacts
        self._prev_centroids: list[tuple[float, float]] = []
        self._slot_names: list[str] = []

    def update(self, regions: list[ContactRegion]) -> list[ContactRegion]:
        if not regions:
            self._prev_centroids = []
            return []

        unmatched = list(regions)
        matched: list[tuple[int, ContactRegion]] = []

        for slot, prev in enumerate(self._prev_centroids):
            if not unmatched:
                break
            dists = [
                (idx, (region.centroid_row - prev[0]) ** 2 + (region.centroid_col - prev[1]) ** 2)
                for idx, region in enumerate(unmatched)
            ]
            best_idx, _ = min(dists, key=lambda item: item[1])
            matched.append((slot, unmatched.pop(best_idx)))

        start_slot = len(self._prev_centroids)
        for region in unmatched:
            while len(self._slot_names) <= start_slot:
                self._slot_names.append(f"contact_{len(self._slot_names) + 1}")
            matched.append((start_slot, region))
            start_slot += 1

        matched.sort(key=lambda item: item[0])
        out: list[ContactRegion] = []
        new_centroids: list[tuple[float, float]] = []
        for slot, region in matched[: self.max_contacts]:
            while len(self._slot_names) <= slot:
                self._slot_names.append(f"contact_{len(self._slot_names) + 1}")
            name = self._slot_names[slot]
            out.append(
                ContactRegion(
                    index=slot,
                    name=name,
                    centroid_row=region.centroid_row,
                    centroid_col=region.centroid_col,
                    x_px=region.x_px,
                    y_px=region.y_px,
                    area_pixels=region.area_pixels,
                    width_pixels=region.width_pixels,
                    height_pixels=region.height_pixels,
                    sum_pos=region.sum_pos,
                    peak_delta=region.peak_delta,
                    mean_delta=region.mean_delta,
                    pressure_est=region.pressure_est,
                    touch_major_est=region.touch_major_est,
                    bbox=region.bbox,
                    mask=region.mask,
                )
            )
            new_centroids.append((region.centroid_row, region.centroid_col))

        self._prev_centroids = new_centroids
        return out


class ContactMetricsLogger:
    """Append per-frame contact metrics to contact_metrics.csv."""

    def __init__(self, run_dir: Path) -> None:
        self.path = run_dir / "contact_metrics.csv"
        self._ready = False

    def write_frame(
        self,
        *,
        timestamp_ms: int,
        elapsed_s: float,
        frame: int,
        regions: list[ContactRegion],
    ) -> None:
        if not regions:
            return
        mode = "a" if self._ready else "w"
        with self.path.open(mode, newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if not self._ready:
                writer.writerow(CONTACT_METRICS_FIELDS)
                self._ready = True
            for region in regions:
                writer.writerow(
                    [
                        timestamp_ms,
                        f"{elapsed_s:.6f}",
                        frame,
                        region.index,
                        region.name,
                        f"{region.centroid_row:.2f}",
                        f"{region.centroid_col:.2f}",
                        region.x_px,
                        region.y_px,
                        region.area_pixels,
                        region.width_pixels,
                        region.height_pixels,
                        f"{region.sum_pos:.1f}",
                        f"{region.peak_delta:.1f}",
                        region.pressure_est,
                        region.touch_major_est,
                    ]
                )


def format_contact_summary(regions: list[ContactRegion]) -> str:
    if not regions:
        return "No contacts"
    parts = []
    for region in regions:
        parts.append(
            f"{region.name}: P≈{region.pressure_est} "
            f"size≈{region.touch_major_est} "
            f"({region.x_px},{region.y_px}) "
            f"ΣΔ={region.sum_pos:.0f}"
        )
    return "  |  ".join(parts)
