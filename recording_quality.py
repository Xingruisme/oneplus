#!/usr/bin/env python3
"""Automatic per-region CPG/PPG spectral quality and disturbance assessment.

Rejection includes bit-identical stale capacitance frames and motion. Motion
detection looks for *sustained disturbances* rather than single-sample
derivative spikes: an amplitude burst in the pulse band, or a fast baseline
excursion, each measured as a ratio against that recording's own robust median.
A high-threshold seed grows outward while the ratio stays above a lower
threshold, so a whole placement transient is excluded, not just its sharpest edge.

The quality score answers "does this finger's capacitance show the same pulse as
the camera PPG?" in three parts: the CPG peak must land on the PPG heart rate,
the CPG band power must be as concentrated at that rate as the PPG's own is, and
enough of the recording must survive motion rejection.

The same scoring runs two ways: over a whole saved session
(``analyze_recording``), and over a trailing window of a session still being
recorded (``score_window``), so the live viewer can show a number that means the
same thing as the one on the score card at the end.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import integrate, signal

from motion_periods import (
    intervals_to_mask,
    load_region_periods,
    save_automatic_periods,
)

QUALITY_CSV_NAME = "recording_quality.csv"
QUALITY_JSON_NAME = "recording_quality.json"
RESAMPLE_HZ = 10.0
PULSE_BAND_HZ = (0.5, 4.0)
HR_BAND_HZ = (0.5, 3.0)
MIN_SAMPLES = 80

# Motion detection: (seed, grow) ratios against each channel's robust median.
CAP_BURST_RATIO = (4.5, 2.0)
CAP_DRIFT_RATIO = (6.0, 2.5)
PPG_BURST_RATIO = (4.5, 2.0)
PPG_DRIFT_RATIO = (12.0, 4.0)
PIXEL_QUANTILE = 75.0  # a real contact change moves most pixels, not just one
MOTION_PAD_S = 0.6
MOTION_BRIDGE_S = 2.0
MOTION_MIN_S = 0.6
MOTION_EDGE_SNAP_S = 2.0

# Quality score shape.
PEAK_TOLERANCE_BPM = 3.0  # peak match is "exact" inside this
PEAK_DECAY_BPM = 8.0
HARMONIC_CREDIT = 0.85  # CPG locked to half/double HR is still cardiac
CONCENTRATION_HALFWIDTH_BPM = 8.0
# Calibrated so regions hand-labelled "good" land in the 70-95 band, with the
# strongest (middle-finger) traces at the top; a mismatched peak floors rather
# than zeroes the score, since quality is a gradient, not a verdict.
PURITY_EXPONENT = 0.45
PEAK_MISMATCH_FLOOR = 0.25
MIN_CLEAN_FRACTION = 0.75  # below this, the score is scaled down

# Live scoring: a trailing window re-scored while the recording runs. 45 s is
# where a weak finger's cardiac peak becomes resolvable — at 30 s the spectral
# peak of a marginal region wanders off the true HR often enough to make the
# reading swing by tens of points between updates, while 60 s only smooths the
# strong regions further and costs responsiveness.
LIVE_WINDOW_S = 45.0
LIVE_UPDATE_S = 5.0
LIVE_MIN_SPAN_S = 20.0  # score sooner on a partial window rather than show nothing


def _butter(band, btype: str, order: int, fs: float):
    return signal.butter(order, band, btype=btype, fs=fs, output="sos")


def _moving_average(values: np.ndarray, fs: float, window_s: float) -> np.ndarray:
    width = max(1, int(round(window_s * fs)))
    kernel = np.ones(width) / width
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return np.convolve(values, kernel, mode="same")
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, values)


def _pulse_band(values: np.ndarray, fs: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    centered = values - np.mean(values, axis=0)
    return signal.sosfiltfilt(_butter(PULSE_BAND_HZ, "bandpass", 3, fs), centered, axis=0)


def burst_ratio(values: np.ndarray, fs: float = RESAMPLE_HZ) -> np.ndarray:
    """Pulse-band amplitude envelope divided by its own median (1.0 = typical)."""
    envelope = _moving_average(
        np.abs(signal.hilbert(_pulse_band(values, fs), axis=0)), fs, 1.0
    )
    return envelope / np.maximum(np.median(envelope, axis=0), 1e-12)


def drift_ratio(values: np.ndarray, fs: float = RESAMPLE_HZ) -> np.ndarray:
    """Baseline slope divided by its own median — catches contact steps and ramps."""
    baseline = signal.sosfiltfilt(
        _butter(0.4, "lowpass", 2, fs), np.asarray(values, dtype=float), axis=0
    )
    slope = np.abs(np.gradient(baseline, 1.0 / fs, axis=0))
    return _moving_average(slope / np.maximum(np.median(slope, axis=0), 1e-12), fs, 1.0)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index ranges of consecutive True samples."""
    edges = np.diff(np.pad(np.asarray(mask, dtype=bool).astype(np.int8), (1, 1)))
    return [
        (int(start), int(stop))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]


def _hysteresis(ratio: np.ndarray, seed_level: float, grow_level: float) -> np.ndarray:
    """Flag every above-``grow_level`` run that contains an above-``seed_level`` sample."""
    seed = ratio > seed_level
    flagged = np.zeros(len(ratio), dtype=bool)
    if not seed.any():
        return flagged
    for start, stop in _runs(ratio > grow_level):
        if seed[start:stop].any():
            flagged[start:stop] = True
    return flagged


def _consolidate(mask: np.ndarray, fs: float) -> np.ndarray:
    """Pad, bridge near-touching events, drop blips, and snap to recording edges."""
    if not mask.any():
        return mask
    total = len(mask)
    pad = int(round(MOTION_PAD_S * fs))
    if pad:
        mask = np.convolve(mask.astype(int), np.ones(2 * pad + 1, dtype=int), "same") > 0
    bridge = int(round(MOTION_BRIDGE_S * fs))
    for start, stop in _runs(~mask):
        if start > 0 and stop < total and stop - start <= bridge:
            mask[start:stop] = True
    minimum = int(round(MOTION_MIN_S * fs))
    for start, stop in _runs(mask):
        if stop - start < minimum:
            mask[start:stop] = False
    # An event that starts (ends) near the edge almost certainly began (ended)
    # outside the recording, so extend it to the edge.
    snap = int(round(MOTION_EDGE_SNAP_S * fs))
    for start, stop in _runs(mask):
        if start <= snap:
            mask[:start] = True
        if total - stop <= snap:
            mask[stop:] = True
    return mask


def _apply_channels(channels, length: int) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(length, dtype=bool)
    motion_index = np.zeros(length, dtype=float)
    for ratio, (seed_level, grow_level) in channels:
        mask |= _hysteresis(ratio, seed_level, grow_level)
        motion_index = np.maximum(motion_index, ratio / seed_level)
    return mask, motion_index


def stale_frame_mask(cap_pixels: np.ndarray) -> np.ndarray:
    """Flag repeated frames while retaining the first copy of each frame."""
    pixels = np.asarray(cap_pixels)
    stale = np.zeros(len(pixels), dtype=bool)
    if len(pixels) > 1:
        stale[1:] = np.all(pixels[1:] == pixels[:-1], axis=1)
    return stale


def detect_motion_mask(
    cap_pixels: np.ndarray,
    ppg: np.ndarray | None,
    *,
    fs: float = RESAMPLE_HZ,
    threshold_scale: float = 1.0,
    pixel_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Flag stale frames and samples disturbed by motion or contact changes.

    Detection runs in two passes. The first uses whole-region statistics, which
    catch contact changes that move the entire finger. The second re-runs on the
    handful of pixels this region is actually scored on: an artefact confined to
    those pixels is invisible in any region-wide aggregate (four bad pixels out
    of sixty-four barely move the median) yet dominates the analysed trace, so
    each region ends up with a mask specific to the samples it depends on.

    A capacitance frame that is pixel-for-pixel identical to its predecessor is
    stale and joins the same rejection mask. Returns the per-sample mask plus the
    underlying rejection index (at least 1.0 for every rejected sample).

    ``threshold_scale`` multiplies every seed/grow ratio, so values above 1.0
    only reject stronger disturbances. An infinite scale leaves nothing but the
    stale frames, which are a hardware fact rather than a judgement call.
    """
    pixels = np.asarray(cap_pixels, dtype=float)
    stale_mask = stale_frame_mask(pixels)
    region = np.median(pixels, axis=1)
    scale = lambda levels: tuple(level * threshold_scale for level in levels)
    cap_burst, cap_drift = scale(CAP_BURST_RATIO), scale(CAP_DRIFT_RATIO)
    channels = [
        (burst_ratio(region, fs), cap_burst),
        (drift_ratio(region, fs), cap_drift),
        (np.percentile(burst_ratio(pixels, fs), PIXEL_QUANTILE, axis=1), cap_burst),
        (np.percentile(drift_ratio(pixels, fs), PIXEL_QUANTILE, axis=1), cap_drift),
    ]
    if ppg is not None:
        ppg = np.asarray(ppg, dtype=float)
        channels.append((burst_ratio(ppg, fs), scale(PPG_BURST_RATIO)))
        channels.append((drift_ratio(ppg, fs), scale(PPG_DRIFT_RATIO)))

    mask, motion_index = _apply_channels(channels, len(region))
    mask = _consolidate(mask, fs)

    if ppg is not None:
        # Choosing the pixels on first-pass-clean data keeps a placement
        # transient from steering the selection.
        trace, _selected = matched_pixel_trace(
            pixels, ppg, mask, fs=fs, pixel_indices=pixel_indices
        )
        if trace is not None:
            trace_mask, trace_index = _apply_channels(
                [
                    (burst_ratio(trace, fs), cap_burst),
                    (drift_ratio(trace, fs), cap_drift),
                ],
                len(region),
            )
            mask = _consolidate(mask | trace_mask, fs)
            motion_index = np.maximum(motion_index, trace_index)
    mask |= stale_mask
    motion_index[mask] = np.maximum(motion_index[mask], 1.0)
    return mask, motion_index


def clean_slices(mask: np.ndarray, *, min_samples: int = 1) -> list[tuple[int, int]]:
    """Half-open contiguous ranges containing no motion-contaminated samples."""
    return [
        (start, stop)
        for start, stop in _runs(~np.asarray(mask, dtype=bool))
        if stop - start >= min_samples
    ]


def motion_intervals(t: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Convert a sample mask to shaded time intervals."""
    half_sample = 0.5 / RESAMPLE_HZ
    return [
        (
            max(float(t[0]), float(t[start]) - half_sample),
            min(float(t[-1]), float(t[stop - 1]) + half_sample),
        )
        for start, stop in _runs(np.asarray(mask, dtype=bool))
    ]


def _bandpass_clean_segments(
    values: np.ndarray, motion_mask: np.ndarray, fs: float = RESAMPLE_HZ
) -> np.ndarray:
    """Filter clean segments independently and leave excluded samples as NaN."""
    values = np.asarray(values, dtype=float)
    output = np.full(values.shape, np.nan, dtype=float)
    for start, stop in clean_slices(motion_mask, min_samples=40):
        segment = values[start:stop]
        output[start:stop] = signal.sosfiltfilt(
            _butter(PULSE_BAND_HZ, "bandpass", 3, fs),
            segment - segment.mean(axis=0),
            axis=0,
        )
    return output


def pixel_pulse_correlations(
    cap_pixels: np.ndarray,
    ppg: np.ndarray,
    motion_mask: np.ndarray,
    *,
    fs: float = RESAMPLE_HZ,
    signed: bool = False,
) -> np.ndarray | None:
    """Correlation of each pixel's pulse band against the reference PPG.

    The ranking behind "Top-N PPG-corr mean"; returned in full so a viewer can
    show *why* a pixel was picked. Magnitude by default, since selection does
    not care about polarity — pass ``signed=True`` to keep the sign, which a
    display wants: an anti-correlated pixel carries the pulse inverted, not
    absent. ``None`` means too little clean data to rank.
    """
    cap_filtered = _bandpass_clean_segments(cap_pixels, motion_mask, fs)
    ppg_filtered = _bandpass_clean_segments(ppg, motion_mask, fs)
    valid = np.isfinite(ppg_filtered) & np.all(np.isfinite(cap_filtered), axis=1)
    if valid.sum() < MIN_SAMPLES:
        return None
    cap_valid = cap_filtered[valid] - cap_filtered[valid].mean(axis=0)
    ppg_valid = ppg_filtered[valid] - ppg_filtered[valid].mean()
    correlations = (
        cap_valid.T
        @ ppg_valid
        / (np.linalg.norm(cap_valid, axis=0) * np.linalg.norm(ppg_valid) + 1e-12)
    )
    return correlations if signed else np.abs(correlations)


def _allowed_pixel_indices(n_pixels: int, allowed: np.ndarray | None) -> np.ndarray:
    if allowed is None:
        return np.arange(n_pixels, dtype=int)
    arr = np.asarray(allowed)
    if arr.dtype == bool or arr.dtype == np.bool_:
        idx = np.flatnonzero(arr.reshape(-1))
    else:
        idx = np.asarray(arr, dtype=int)
    return idx[(idx >= 0) & (idx < n_pixels)]


def select_pulse_pixels(
    cap_pixels: np.ndarray,
    ppg: np.ndarray,
    motion_mask: np.ndarray,
    *,
    fs: float = RESAMPLE_HZ,
    count: int = 4,
    allowed: np.ndarray | None = None,
) -> np.ndarray | None:
    """Pick up to ``count`` pulse pixels, taking both +/− lobes when present.

    Pixel 4 contact is a dipole. Ranking the whole crop by |r| often returns
    four pixels on the stronger lobe; averaging those is not the finger CPG
    and the PSD peak drifts to ~40–50 bpm. When the allowed pool has both
    polarities, half the slots come from each side.
    """
    pixels = np.asarray(cap_pixels, dtype=float)
    pool = _allowed_pixel_indices(pixels.shape[1], allowed)
    if pool.size == 0:
        return None
    abs_r = pixel_pulse_correlations(pixels, ppg, motion_mask, fs=fs)
    if abs_r is None:
        return None
    dc = np.nanmean(pixels, axis=0)
    pos = pool[dc[pool] > 0]
    neg = pool[dc[pool] < 0]
    if pos.size >= 1 and neg.size >= 1 and count >= 2:
        n_neg = min(neg.size, count // 2)
        n_pos = min(pos.size, count - n_neg)
        leftover = count - n_pos - n_neg
        if leftover > 0 and pos.size > n_pos:
            take = min(leftover, pos.size - n_pos)
            n_pos += take
            leftover -= take
        if leftover > 0 and neg.size > n_neg:
            n_neg += min(leftover, neg.size - n_neg)
        pos_sel = pos[np.argsort(abs_r[pos])[-n_pos:]]
        neg_sel = neg[np.argsort(abs_r[neg])[-n_neg:]]
        return np.concatenate([pos_sel, neg_sel])
    take = min(count, pool.size)
    return pool[np.argsort(abs_r[pool])[-take:]]


def matched_pixel_trace(
    cap_pixels: np.ndarray,
    ppg: np.ndarray,
    motion_mask: np.ndarray,
    *,
    fs: float = RESAMPLE_HZ,
    count: int = 4,
    pixel_indices: np.ndarray | None = None,
    allowed: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Raw constructive mean of the pixels whose pulse best matches the PPG.

    The same extraction the viewer plots, so the sidebar score, the score
    strip, and the PSD describe one signal. ``allowed`` limits the pool
    (contact mask). ``pixel_indices`` is a human override from curate.
    """
    pixels = np.asarray(cap_pixels, dtype=float)
    from region_stats import constructive_pixel_mean

    if pixel_indices is not None and len(pixel_indices):
        chosen = np.asarray(pixel_indices, dtype=int)
        chosen = chosen[(chosen >= 0) & (chosen < pixels.shape[1])]
        if chosen.size:
            return constructive_pixel_mean(pixels, chosen), chosen
    selected = select_pulse_pixels(
        pixels, ppg, motion_mask, fs=fs, count=count, allowed=allowed
    )
    if selected is None:
        return None, None
    signed = pixel_pulse_correlations(
        pixels, ppg, motion_mask, fs=fs, signed=True
    )
    return constructive_pixel_mean(pixels, selected, signed_correlations=signed), selected


def combine_strategy_pixels(
    cap_pixels: np.ndarray,
    indices: np.ndarray,
    ppg: np.ndarray | None,
    motion_mask: np.ndarray | None,
    *,
    fs: float = RESAMPLE_HZ,
) -> np.ndarray:
    """Reconstruct the plotted CPG from a stored pixel set.

    Uses signed PPG correlation when a reference exists so a +/− dipole
    adds; otherwise flips by DC sign. Same rule as ``matched_pixel_trace``.
    """
    from region_stats import constructive_pixel_mean

    pixels = np.asarray(cap_pixels, dtype=float)
    idx = np.asarray(indices, dtype=int)
    signed = None
    if ppg is not None and motion_mask is not None:
        signed = pixel_pulse_correlations(
            pixels, np.asarray(ppg, dtype=float), motion_mask, fs=fs, signed=True
        )
    return constructive_pixel_mean(pixels, idx, signed_correlations=signed)


def _clean_psd(values: np.ndarray, motion_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Duration-weighted Welch PSD over clean segments; never joins across motion."""
    power_sum: np.ndarray | None = None
    frequencies: np.ndarray | None = None
    total_weight = 0
    for start, stop in clean_slices(motion_mask, min_samples=64):
        segment = np.asarray(values)[start:stop]
        segment = segment[np.isfinite(segment)]
        if len(segment) < 64:
            continue
        frequencies, segment_power = signal.welch(
            segment,
            fs=RESAMPLE_HZ,
            nperseg=min(512, max(64, len(segment) // 3)),
            nfft=4096,
        )
        power_sum = (
            segment_power * len(segment)
            if power_sum is None
            else power_sum + segment_power * len(segment)
        )
        total_weight += len(segment)
    if frequencies is None or power_sum is None or total_weight == 0:
        raise ValueError("Too little clean data after motion exclusion")
    power = power_sum / total_weight
    keep = (frequencies >= HR_BAND_HZ[0]) & (frequencies <= HR_BAND_HZ[1])
    frequencies, power = frequencies[keep], power[keep]
    return frequencies, power / max(
        float(integrate.trapezoid(power, frequencies)), 1e-30
    )


def pulse_psd(
    values: np.ndarray, motion_mask: np.ndarray, *, fs: float = RESAMPLE_HZ
) -> tuple[np.ndarray, np.ndarray]:
    """Scorer PSD for a raw trace, preserving clean segments across motion gaps."""
    filtered = _bandpass_clean_segments(values, motion_mask, fs)
    return _clean_psd(filtered, motion_mask)


def _concentration(
    frequencies: np.ndarray, density: np.ndarray, centre_hz: float
) -> float:
    """Share of band power within the tolerance of a rate and its 2nd harmonic."""
    halfwidth = CONCENTRATION_HALFWIDTH_BPM / 60.0
    total = 0.0
    for peak_hz in (centre_hz, 2.0 * centre_hz):
        window = np.abs(frequencies - peak_hz) <= halfwidth
        if window.sum() >= 2:
            total += float(
                integrate.trapezoid(density[window], frequencies[window])
            )
    return total


def _peak_agreement(cpg_hz: float, ppg_hz: float) -> tuple[float, float]:
    """Credit for the CPG peak landing on the PPG rate (or its half/double)."""
    candidates = [
        (abs(cpg_hz - ppg_hz), 1.0),
        (abs(cpg_hz - 2.0 * ppg_hz), HARMONIC_CREDIT),
        (abs(cpg_hz - 0.5 * ppg_hz), HARMONIC_CREDIT),
    ]
    error_hz, credit = min(candidates)
    error_bpm = error_hz * 60.0
    if error_bpm <= PEAK_TOLERANCE_BPM:
        return credit, error_bpm
    excess = (error_bpm - PEAK_TOLERANCE_BPM) / PEAK_DECAY_BPM
    return credit * float(np.exp(-(excess**2))), error_bpm


def _score_label(score: float) -> str:
    if score >= 85.0:
        return "excellent"
    if score >= 70.0:
        return "good"
    if score >= 50.0:
        return "fair"
    return "poor"


def overall_quality(results: list[dict[str, object]]) -> dict[str, object]:
    """Collapse the per-region scores into one headline number for the session.

    Palm regions are excluded from the average: they rarely carry a readable
    pulse, so including them would mark down a hand recording whose fingers are
    all excellent. If a recording has nothing but palms, they are all that is
    left to judge it by.
    """
    scored = [row for row in results if row.get("region_kind") != "palm"] or results
    scores = [float(row["quality_score"]) for row in scored]
    best = max(scored, key=lambda row: float(row["quality_score"]))
    mean = float(np.mean(scores))
    return {
        "overall_score": round(mean, 1),
        "overall_label": _score_label(mean),
        "scored_region_count": len(scored),
        "excluded_region_count": len(results) - len(scored),
        "best_region": str(best["region_name"]),
        "best_region_score": float(best["quality_score"]),
        "worst_region_score": round(min(scores), 1),
        "mean_motion_percent": round(
            float(np.mean([float(row["motion_percent"]) for row in scored])), 1
        ),
    }


def score_trace(
    trace: np.ndarray,
    ppg: np.ndarray,
    motion_mask: np.ndarray,
    *,
    fs: float = RESAMPLE_HZ,
) -> dict[str, object]:
    """Score one already-chosen CPG trace against the reference PPG.

    Split out of ``score_region`` so a caller that fixes the pixel selection once
    — a sliding-window score over a recording, say — gets the identical number
    the whole-session card reports, without reselecting pixels per window.
    """
    motion_mask = np.asarray(motion_mask, dtype=bool)
    clean_fraction = float((~motion_mask).mean())
    frequencies, ppg_density = pulse_psd(ppg, motion_mask, fs=fs)
    _, cpg_density = pulse_psd(trace, motion_mask, fs=fs)
    ppg_hz = float(frequencies[int(np.argmax(ppg_density))])
    cpg_hz = float(frequencies[int(np.argmax(cpg_density))])

    peak_credit, peak_error_bpm = _peak_agreement(cpg_hz, ppg_hz)
    peak_factor = PEAK_MISMATCH_FLOOR + (1.0 - PEAK_MISMATCH_FLOOR) * peak_credit
    # Normalising by the PPG's own concentration removes the width the Welch
    # window imposes on any real pulse peak, so 1.0 means "as sharp as the PPG".
    ppg_concentration = _concentration(frequencies, ppg_density, ppg_hz)
    cpg_concentration = _concentration(frequencies, cpg_density, ppg_hz)
    purity = float(np.clip(cpg_concentration / max(ppg_concentration, 1e-9), 0.0, 1.0))
    coverage = float(min(1.0, clean_fraction / MIN_CLEAN_FRACTION))
    score = float(
        np.clip(100.0 * peak_factor * purity**PURITY_EXPONENT * coverage, 0.0, 100.0)
    )

    overlap = float(
        integrate.trapezoid(np.minimum(ppg_density, cpg_density), frequencies)
    )
    return {
        "quality_score": round(score, 1),
        "quality_label": _score_label(score),
        "pulse_purity": round(purity, 3),
        "peak_agreement": round(peak_credit, 3),
        "spectral_overlap": round(overlap, 3),
        "motion_percent": round(100.0 * (1.0 - clean_fraction), 1),
        "ppg_peak_bpm": round(ppg_hz * 60.0, 1),
        "cpg_peak_bpm": round(cpg_hz * 60.0, 1),
        "peak_error_bpm": round(peak_error_bpm, 1),
    }


def score_region(
    cap_pixels: np.ndarray,
    ppg: np.ndarray,
    *,
    fs: float = RESAMPLE_HZ,
    motion_mask: np.ndarray | None = None,
    pixel_indices: np.ndarray | None = None,
    allowed: np.ndarray | None = None,
) -> dict[str, object]:
    """Motion-reject, extract the PPG-matched CPG trace, and score the agreement.

    ``pixel_indices`` scores a hand-picked pixel set instead of the top-4 match.
    ``allowed`` is the contact mask (or flat index list) the viewer uses.
    """
    if motion_mask is None:
        motion_mask, _motion_index = detect_motion_mask(
            cap_pixels, ppg, fs=fs, pixel_indices=pixel_indices
        )
    else:
        motion_mask = np.asarray(motion_mask, dtype=bool)
        if motion_mask.shape != (len(cap_pixels),):
            raise ValueError("Motion mask length does not match the region samples")

    trace, selected = matched_pixel_trace(
        cap_pixels,
        ppg,
        motion_mask,
        fs=fs,
        pixel_indices=pixel_indices,
        allowed=allowed,
    )
    if trace is None or selected is None:
        raise ValueError("Too little clean data to score")
    result = score_trace(trace, ppg, motion_mask, fs=fs)
    result["selected_pixel_count"] = int(len(selected))
    return result


def score_window(
    cap_times: np.ndarray,
    cap_pixels: np.ndarray,
    ppg_times: np.ndarray,
    ppg_values: np.ndarray,
    *,
    window_s: float = LIVE_WINDOW_S,
    end_s: float | None = None,
) -> dict[str, object] | None:
    """Score the trailing ``window_s`` of a still-running region, or None.

    The live capacitance and camera streams arrive on their own irregular
    clocks; resampling both onto the same uniform grid the saved-session loader
    builds is what makes a live reading comparable to the final score. ``None``
    means "not enough overlapping data yet", not "bad".
    """
    cap_times = np.asarray(cap_times, dtype=float)
    cap_pixels = np.asarray(cap_pixels, dtype=float)
    ppg_times = np.asarray(ppg_times, dtype=float)
    ppg_values = np.asarray(ppg_values, dtype=float)
    if cap_times.size < 2 or ppg_times.size < 2 or cap_pixels.ndim != 2:
        return None
    if cap_pixels.shape[0] != cap_times.size:
        return None

    end = float(min(cap_times[-1], ppg_times[-1]))
    if end_s is not None:
        end = min(end, float(end_s))
    start = max(end - window_s, float(cap_times[0]), float(ppg_times[0]))
    if end - start < LIVE_MIN_SPAN_S:
        return None
    grid = np.arange(start, end, 1.0 / RESAMPLE_HZ)
    if grid.size < MIN_SAMPLES:
        return None

    cap_uniform = np.column_stack(
        [np.interp(grid, cap_times, column) for column in cap_pixels.T]
    )
    ppg_uniform = np.interp(grid, ppg_times, ppg_values)
    if not (np.all(np.isfinite(cap_uniform)) and np.all(np.isfinite(ppg_uniform))):
        return None
    try:
        return score_region(cap_uniform, ppg_uniform)
    except ValueError:
        return None


def analyze_recording(
    session_dir: Path | str,
    *,
    save: bool = True,
    ppg_filename: str = "ppg_green.csv",
    ppg_column: str = "green",
) -> dict[str, object]:
    """Calculate and optionally save automatic quality for every saved region."""
    # Deferred: the loader drags in matplotlib and selects a GUI backend, which
    # the live recorder must not trigger merely by importing the scorer.
    from oneplus_strategies import load_aligned_region

    session_dir = Path(session_dir).resolve()
    if not (session_dir / "regions.npz").is_file():
        raise FileNotFoundError(f"Missing {session_dir / 'regions.npz'}")
    if not (session_dir / ppg_filename).is_file():
        raise FileNotFoundError(f"Missing {session_dir / ppg_filename}")

    results: list[dict[str, object]] = []
    duration_s = 0.0
    region_idx = 0
    while True:
        try:
            region = load_aligned_region(
                session_dir,
                region_idx=region_idx,
                verbose=False,
                ppg_filename=ppg_filename,
                ppg_column=ppg_column,
            )
        except (ValueError, KeyError):
            break
        if region.ppg is None:
            raise ValueError(f"{session_dir} has no reference PPG to score against")
        duration_s = max(duration_s, float(region.t[-1] - region.t[0]))
        row: dict[str, object] = {
            "region_idx": region_idx,
            "region_name": region.region_name,
            "region_kind": region.region_kind,
        }
        cap_pixels = region.cap[region.pixel_cols].values.astype(float)
        automatic_mask, _motion_index = detect_motion_mask(
            cap_pixels, region.ppg, pixel_indices=region.selected_pixels
        )
        t_elapsed = region.t - float(region.t[0])
        automatic_intervals = motion_intervals(t_elapsed, automatic_mask)
        save_automatic_periods(
            session_dir,
            region_idx,
            region.region_name,
            automatic_intervals,
        )
        _stored_automatic, manual_intervals = load_region_periods(
            session_dir, region_idx
        )
        active_mask = (
            intervals_to_mask(t_elapsed, manual_intervals)
            if manual_intervals is not None
            else automatic_mask
        )
        row["motion_source"] = (
            "manual" if manual_intervals is not None else "automatic"
        )
        row.update(
            score_region(
                cap_pixels,
                region.ppg,
                motion_mask=active_mask,
                pixel_indices=region.selected_pixels,
                allowed=region.pixel_mask,
            )
        )
        results.append(row)
        region_idx += 1
        if region_idx >= region.num_regions:
            break
    if not results:
        raise ValueError(f"No scorable regions in {session_dir}")

    report: dict[str, object] = {
        "method": (
            "0-100 score = peak agreement (CPG spectral peak vs PPG heart rate) "
            f"x pulse purity^{PURITY_EXPONENT} (CPG band-power concentration at "
            "that rate, relative to the PPG's own) x clean-data coverage; the "
            "overall session score is the mean over non-palm regions"
        ),
        "motion_detection": (
            "pixel-identical stale capacitance frames, pulse-band amplitude "
            "bursts, and baseline drift above a robust per-recording median; "
            "automatic intervals are persisted, and manually revised intervals "
            "take precedence when present"
        ),
        "analysis_duration_s": round(duration_s, 3),
        "overall": overall_quality(results),
        "regions": results,
    }
    if save:
        _save_report(session_dir, report)
    return report


def _save_report(session_dir: Path, report: dict[str, object]) -> None:
    json_path = session_dir / QUALITY_JSON_NAME
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rows = report["regions"]
    assert isinstance(rows, list)
    with (session_dir / QUALITY_CSV_NAME).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metadata_path = session_dir / "metadata.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["automatic_recording_quality"] = report
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            pass


def format_quality_summary(report: dict[str, object]) -> str:
    rows = report.get("regions", [])
    overall = report.get("overall", {})
    lines = ["Automatic recording quality (CPG pulse vs camera PPG):"]
    if isinstance(overall, dict) and overall:
        lines.append(
            f"  OVERALL {float(overall['overall_score']):.1f}/100 "
            f"({overall['overall_label']}) over "
            f"{overall['scored_region_count']} region(s); best "
            f"{overall['best_region']} {float(overall['best_region_score']):.1f}, "
            f"mean motion {float(overall['mean_motion_percent']):.1f}%"
        )
    for row in rows if isinstance(rows, list) else []:
        lines.append(
            f"  {row['region_name']:<8} {row['quality_score']:>5.1f}/100 "
            f"({row['quality_label']}); purity {row['pulse_purity']:.2f}, "
            f"peaks {row['ppg_peak_bpm']:.1f}/{row['cpg_peak_bpm']:.1f} bpm, "
            f"motion {row['motion_percent']:.1f}%"
        )
    return "\n".join(lines)


SCORE_COLORS = {
    "excellent": "#1B5E20",
    "good": "#2E7D32",
    "fair": "#EF6C00",
    "poor": "#C62828",
}


def show_quality_summary(
    report: dict[str, object] | None,
    *,
    title: str,
    error: str = "",
    block: bool = True,
) -> None:
    """Pop up the score card shown after Stop Recording.

    Any figures the recorder left open (per-finger pixel-stream popups) are
    closed first, otherwise ``show`` would bring the whole finished session back
    on screen. Matplotlib is imported here rather than at module scope so the
    analysis stays usable from headless batch runs.
    """
    import matplotlib.pyplot as plt

    plt.close("all")
    raw_rows = report.get("regions", []) if isinstance(report, dict) else []
    rows = raw_rows if isinstance(raw_rows, list) else []
    raw_overall = report.get("overall", {}) if isinstance(report, dict) else {}
    overall = raw_overall if isinstance(raw_overall, dict) else {}

    excluded = int(overall.get("excluded_region_count", 0) or 0)
    header_in = 1.95
    row_in = 0.26
    height_in = header_in + row_in * (len(rows) + 1 + bool(excluded)) + 0.25
    figure = plt.figure(figsize=(8.0, height_in))
    manager = getattr(figure.canvas, "manager", None)
    if manager is not None:
        manager.set_window_title(f"Recording quality — {title}")

    def at(inches_from_top: float) -> float:
        return 1.0 - inches_from_top / height_in

    figure.text(0.5, at(0.25), title, ha="center", va="center", fontsize=11, color="#444444")
    if not overall:
        figure.text(
            0.5,
            at(0.5 * height_in),
            error or "Quality could not be scored for this recording.",
            ha="center",
            va="center",
            fontsize=11,
            color=SCORE_COLORS["poor"],
            wrap=True,
        )
        plt.show(block=block)
        return

    label = str(overall["overall_label"])
    color = SCORE_COLORS.get(label, "#444444")
    figure.text(
        0.5,
        at(0.95),
        f"{float(overall['overall_score']):.1f} / 100",
        ha="center",
        va="center",
        fontsize=32,
        fontweight="bold",
        color=color,
    )
    figure.text(
        0.5,
        at(1.45),
        f"{label.upper()}  ·  best {overall['best_region']} "
        f"{float(overall['best_region_score']):.1f}  ·  "
        f"{overall['scored_region_count']} region(s) scored  ·  "
        f"mean motion {float(overall['mean_motion_percent']):.1f}%",
        ha="center",
        va="center",
        fontsize=10,
        color=color,
    )

    columns = "{:<10}{:>7}  {:<11}{:>7}{:>10}{:>9}"
    figure.text(
        0.05,
        at(header_in),
        columns.format("region", "score", "label", "purity", "CPG bpm", "motion"),
        ha="left",
        va="center",
        fontsize=9,
        family="monospace",
        color="#666666",
    )
    for index, row in enumerate(rows):
        skipped = excluded and row.get("region_kind") == "palm"
        figure.text(
            0.05,
            at(header_in + row_in * (index + 1)),
            columns.format(
                str(row["region_name"]) + ("*" if skipped else ""),
                f"{float(row['quality_score']):.1f}",
                str(row["quality_label"]),
                f"{float(row['pulse_purity']):.2f}",
                f"{float(row['cpg_peak_bpm']):.1f}",
                f"{float(row['motion_percent']):.1f}%",
            ),
            ha="left",
            va="center",
            fontsize=9,
            family="monospace",
            color=SCORE_COLORS.get(str(row["quality_label"]), "#444444"),
        )
    if excluded:
        figure.text(
            0.05,
            at(header_in + row_in * (len(rows) + 1)),
            "* palm — listed but left out of the overall score",
            ha="left",
            va="center",
            fontsize=8,
            family="monospace",
            color="#888888",
        )
    plt.show(block=block)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    report = analyze_recording(args.session, save=not args.no_save)
    print(format_quality_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
