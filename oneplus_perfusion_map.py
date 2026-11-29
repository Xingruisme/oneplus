#!/usr/bin/env python3
"""CPG imaging: one per-pixel cardiac-pulse score across the whole touch matrix.

What this produces
------------------
ONE map, ``cpg_map`` -- the signed pulse amplitude at every pixel of the 38x54
capacitance matrix, in controller units, with every pixel that fails a
surrogate-null significance test set to exactly 0. Read it as an image of where
the hand's pulse couples into the screen:

    +large   strong pulse, in phase with the reference PPG (finger contact rims)
    ~0       no cardiac pulse here (background, palm, a moving stylus, motion)
    -large   strong pulse in ANTI-phase (saturated contact centres -- see below)

Everything else the script computes (r, z, spectral amplitude, SNR, DC contact)
is a diagnostic behind ``--diagnostics`` or a click, not a second answer.

Why not just correlate each pixel with the PPG?
----------------------------------------------
That is exactly the right core idea, and it is what ``cpg_map`` is built on --
but raw Pearson r fails in four specific ways, and each one is fixed here:

1. **No null.** r's chance level is set by the number of *effective* independent
   samples, ~2*BW*T, not by T. The old ``lock_map`` band-passed both signals to
   f_hr +/- 0.12 Hz, which manufactures a sinusoid in whatever you feed it; two
   sinusoids at one frequency correlate as cos(dphi), so |r| routinely reached
   0.3-0.6 on pixels touching nothing and the old ``lock > 0.3`` "real pixel"
   threshold sat BELOW its own chance level.
   Fix: a circular-shift surrogate null. The reference is cyclically shifted
   (>=1.2 beats, independently per clean run) and r recomputed N times. This
   preserves BOTH signals' exact spectra and autocorrelation -- including a
   pixel's own -- and destroys only the beat alignment. The score is
   z = (r - mean(null)) / sd(null). Measured null sd is 0.027-0.039, i.e.
   2.4-3x the naive 1/sqrt(T) = 0.012-0.015. That factor is the whole problem.

2. **Broadband r is dominated by drift, not pulse.** Capacitance has large
   1/f contact-settling drift and the PPG has baseline wander; they correlate
   for non-cardiac reasons. Fix: restrict to a BROAD cardiac band (0.7-3.0 Hz) --
   wide enough to keep pulse shape and harmonic content, far too wide to conjure
   a tone.

3. **Broadband motion looks like "strong heart rate".** A moving stylus has
   power at f_hr like it has power everywhere, so HR-band amplitude and
   peak-vs-floor SNR both flag it. But it cannot be locked to individual
   systoles. The surrogate null kills it outright: measured on these sessions
   the loudest far-field pixels carry 10-12 controller units of band power --
   ~10x a real finger pulse -- and score z = -0.9 .. +2.6, i.e. nothing. Every
   run prints the far-field false-positive rate as a built-in specificity check.

4. **Zero lag is the wrong lag.** Cap and the MAX30101 sit on different clocks
   (see the clock audit) and there is a real pulse-transit delay on top. One
   GLOBAL lag is estimated from the strongest pixels and applied to every pixel;
   a per-pixel lag search would just be another way to manufacture a match.

5. **A peak at the heart rate is not the same question as broadband power.**
   Per-pixel PSD purity (power inside f_hr +/- 0.12 Hz over the whole cardiac
   band) is computed and reported, but is NOT used as a gate: measured on these
   sessions it is perfectly specific (0.0% false positives on far field and on
   stylus pixels alike) and far too blunt -- ``purity > 0.35`` admits only
   0.4-15.4% of true contact pixels, because one pixel's CPG simply is not very
   pure. The part of the same spectral information that is worth acting on is
   the complementary one: OFF-peak band power relative to the quiet background.
   Contact pixels sit at 1.5-3.3x background, stylus pixels at 6.3-102x, so a
   10x veto removes movers at no measured cost in sensitivity.

Then ``cpg_map = 2*sqrt(2) * r * sd_band``, i.e. r converted back into the
peak-to-peak controller units of the pixel component that actually tracks the
pulse.

``--gate`` controls only what the MAP shows; the statistics above are computed
and printed either way.

  ``none`` (default) raw projection, nothing suppressed -- every pixel shows
                     its measured value including the noise floor.
  ``hard``           zero every pixel below |z| = 3. Crisp claim, but ~95% of
                     the map becomes exactly 0 and a pixel crossing the
                     threshold jumps straight to full amplitude.
  ``soft``           ramp amplitude in over |z| 2.0-3.5 instead of stepping.

Every run prints the far-field false-positive rate the gate would achieve
(0-1% measured, 0.00% on 7 of 8 sessions once isolated pixels are dropped).

About the negative pixels
-------------------------
They are mostly REAL, not a sign bug and not a sync error:

* Clocks are sound. Capacitance and camera PPG are stamped with the tablet's own
  clock against one shared anchor (residual < 0.5 ms), the MAX30101 is stamped
  on the host clock, and the two differ by a per-session CONSTANT of 50-100 ms
  with < 8 ms drift over 4-6 minutes. The measured cap->PPG lag is +0.00..+0.10 s,
  under 15% of a beat -- nowhere near enough to invert anything. ``--audit-clocks``
  prints all of this; a short version prints on every run.

There are TWO separate real ones, plus chance:

* **Finger contact cores invert.** Grouping pixels by DC delta inside each
  finger blob, the top-15% DC pixels (the saturated core) are 83-91%
  negative-polarity with beat-triggered z ~ 3-7, while the rim is ~90% positive
  with z ~ 8-31 and 2-3x the amplitude. Per-blob, 50-100% of a finger's
  anti-phase pixels lie in its own DC core, in every session tested. Each
  systole swells the finger pad and spreads its footprint, so the rim gains
  coupling while the already-saturated core dips: the pulse modulates contact
  AREA/pressure, not bulk permittivity. A ring, not a disc, is the correct
  picture, so the map is left signed to show it.

* **The palm is broadly anti-phase**, and this is a different effect -- in the
  whole-hand benchmarks the palm blob is 33-65% anti-phase but only 20-40% of
  those pixels are in its DC core, so it is not the core mechanism. It is also
  weak (see ``oneplus_pulse_test.py``: palm beat-triggered z sits at or near its
  own far-field control, unlike the fingers), so treat a negative palm as a
  marginal detection rather than an imaging result.

* The remaining +/- speckle away from the hand is chance, and is what the null
  removes: far-field lock was a coin flip (median 0.00, 47% negative), and after
  gating the measured far-field false-positive rate is 0-1%.

``print_contact_blob_report`` prints this split per contact blob on every run.

Usage
-----
    python3 oneplus_perfusion_map.py data_oneplus/user-study/siqi-1
    python3 oneplus_perfusion_map.py <session> --diagnostics    # r / z / spectral panels
    python3 oneplus_perfusion_map.py <session> --audit-clocks   # full sync report, then exit
    python3 oneplus_perfusion_map.py <session> --ppg-source auto
    python3 oneplus_perfusion_map.py <session> --no-show --all  # PNGs only
    python3 oneplus_perfusion_map.py <session> --no-kamshilin   # skip the extra lock-in views

Requires ``regions.npz``: analysis uses only its saved period(s).

Outputs, which never overwrite each other:
  ``perfusion_map.png``          signed CPG + unsigned |CPG| + DC (default run)
  ``perfusion_abs_dc.png``       DC + |CPG| only (inferno)
  ``perfusion_diagnostics.png``  the debug figure (``--diagnostics``)
  ``perfusion_<name>.png``       each map alone, for figures (``--all``)
  ``cpg_map.npz``                the score itself, so figure and training code
                                 need not recompute it (``--no-npz`` to skip)
  Kamshilin-style extras (same preprocessing; new filenames, never clobber the above):
  ``kamshilin_acdc.png``         |AC|/DC %, signed AC/DC %, phase -- external PPG
                                 lock-in vs self-referenced lock-in
  ``kamshilin_phases.png``       one-beat stills of the reconstructed pulse wave
  ``kamshilin_cycle.gif``        movie of that reconstructed beat (Eq. 6)
  ``kamshilin_bta.gif``          movie of the phase-folded real average beat
  ``kamshilin_cycle_pedestal.gif``  same beat on a display pedestal (no zero crossing)
  ``kamshilin_bta_pedestal.gif``    same folded beat on a pedestal
  ``kamshilin_multibeat.gif``    ~20 s of the real recording, beat after beat
  ``kamshilin_multibeat_bta.gif``  the averaged beat replayed at the real beat times
  ``kamshilin_lockin.npz``       complex amplitude / AC-DC / phase arrays
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import interpolate, ndimage, signal, stats

from oneplus_capacitance import load_capacitance_session
from motion_periods import (
    intervals_to_mask,
    load_region_periods,
    motion_periods_path,
    normalize_intervals,
)
from oneplus_strategies import (
    CAP_FILENAME,
    HR_HIGH,
    HR_LOW,
    RESAMPLE_HZ,
    TRIM_END_S,
    align_cap_ppg_to_wall_clock,
    load_ppg,
)
from ppg_sources import (
    CAMERA_LABEL,
    CAMERA_PPG_FILENAME,
    MAX30101_LABEL,
    available_ppg_sources,
    ppg_value_column,
)
from recording_quality import clean_slices, detect_motion_mask
from regions_save_periods import save_periods_array_slices, save_periods_csv_frames

# FFT / correlation floors after motion exclusion (samples at RESAMPLE_HZ).
# Matches recording_quality: do not join clean runs across a motion gap.
FFT_MIN_SAMPLES = 80   # 8 s at 10 Hz
CORR_MIN_SAMPLES = 40

DEFAULT_SESSION = "data_oneplus/user-study/siqi-1"
OUTPUT_FILENAME = "perfusion_map.png"
# --diagnostics writes its own file, so the one-map deliverable is never
# silently replaced by an 8-panel debug figure (and vice versa).
DIAGNOSTICS_FILENAME = "perfusion_diagnostics.png"
# Two-panel DC + |CPG|; never overwrites OUTPUT_FILENAME.
ABS_DC_FILENAME = "perfusion_abs_dc.png"
# Kamshilin 2011/2015 extras. Separate names so they cannot clobber the CPG maps.
KAMSHILIN_ACDC_FILENAME = "kamshilin_acdc.png"
KAMSHILIN_PHASES_FILENAME = "kamshilin_phases.png"
KAMSHILIN_CYCLE_FILENAME = "kamshilin_cycle.gif"
KAMSHILIN_BTA_FILENAME = "kamshilin_bta.gif"
# Pedestal variants and the multi-beat replay. New names: the zero-centred
# movies above stay exactly as they are.
KAMSHILIN_CYCLE_PEDESTAL_FILENAME = "kamshilin_cycle_pedestal.gif"
KAMSHILIN_BTA_PEDESTAL_FILENAME = "kamshilin_bta_pedestal.gif"
KAMSHILIN_MULTIBEAT_FILENAME = "kamshilin_multibeat.gif"
KAMSHILIN_MULTIBEAT_BTA_FILENAME = "kamshilin_multibeat_bta.gif"
KAMSHILIN_NPZ_FILENAME = "kamshilin_lockin.npz"
# Frames in one reconstructed / folded cardiac cycle.
CYCLE_FRAMES = 24
# A band-passed movie swings 0 +/- A, so every pixel crosses zero twice a beat
# and the frame goes blank mid-systole. Adding PEDESTAL_MULTIPLE x (display
# scale) back puts the level at 2A +/- A, where the eye reads brightness
# instead of a sign flip. This is a DISPLAY offset, not the measured DC: the
# real DC is ~250x the AC here (AC/DC ~ 0.4%), so drawing the true level would
# make the beat invisible. The pedestal is global, so a strong pixel still
# swings further than a weak one -- a per-pixel 2A offset would flatten exactly
# the amplitude contrast the map exists to show.
PEDESTAL_MULTIPLE = 2.0
# Seconds of real recording in the multi-beat movie.
MULTIBEAT_SECONDS = 20.0
# Width of the scrolling trace window under it -- a few beats, readable.
MULTIBEAT_VIEW_S = 6.0
# Optional blur for the per-pixel panel of the multi-beat movie. Sensor noise
# is independent pixel to pixel and the pulse is not, so it does help: 0.8 px
# lifts per-pixel |r| vs the PPG from 0.34 to 0.46 on contact while the
# FAR-FIELD floor stays at 0.21. It is NOT the default, because that panel's
# job is to show what one pixel of un-averaged data actually delivers; the
# region panel beside it is where the pulse is meant to be visible.
MULTIBEAT_SMOOTH_PX = 0.0
# DC below this (controller units) makes AC/DC undefined -- dividing pulse
# noise by a near-zero background pixel. Contact rims sit well above this.
DC_ACDC_MIN = 50.0

# HR search band (Hz) for the legacy spectral maps.
HR_LO_HZ, HR_HI_HZ = HR_LOW, HR_HIGH

# --- CPG score parameters ------------------------------------------------- #
# Broad cardiac band. Deliberately NOT f_hr +/- a few bins: a narrow band turns
# any input into a sinusoid at f_hr and the correlation that follows measures
# only phase. 0.7 Hz (42 bpm) also keeps contact-settling drift out, which
# HR_LOW = 0.5 Hz does not.
CARDIAC_LO_HZ, CARDIAC_HI_HZ = 0.7, 3.0
# sosfiltfilt rings for seconds at these corners; trim inside every clean run.
EDGE_TRIM_S = 5.0
# A run must survive the edge trim with enough beats to carry a correlation.
MIN_RUN_S = 12.0
# Circular-shift surrogates per pixel. 200 gives sd(z) stable to ~5%.
N_SURROGATES = 200
# Shifts stay at least this many beats away from the true alignment.
SURROGATE_GUARD_BEATS = 1.2
# Significance. A fixed |z| floor, NOT Benjamini-Hochberg -- measured, not
# assumed. BH is a step-up cascade over the whole p-value distribution, so on a
# marginal session its threshold is unstable: re-drawing the surrogates alone
# moved siqi-wholehand-5 between 1% and 8% of contact pixels, while |z| >= 3 held
# at 7-8% over the same draws. BH also bought nothing: at |z| >= 3 the measured
# far-field false-positive rate is 0-1% on every session tested, which is the
# specificity claim BH would only have estimated. The far-field control is
# printed on every run so this stays a measurement rather than a promise.
MIN_ABS_Z = 3.0
# Reported alongside, never used to gate: BH's rejection count and the
# family-wise |z| that would put ~1 expected false pixel in the whole map.
FDR_Q = 0.05
EXPECTED_FALSE_PIXELS = 1.0

# Spatial coherence. A finger's fringing field couples into several pixels, so a
# significant pixel with no significant 8-neighbour is almost certainly chance.
# Measured: dropping singletons took the far-field false-positive rate to 0.00%
# in 7 of 8 sessions (from 0.09-0.94%) and cost NOTHING on the four five-finger
# sessions or on wholehand-3; only the three weakest whole-hand sessions lost
# 3-4 percentage points, and those pixels were marginal anyway.
REQUIRE_NEIGHBOUR = True

# Gate shape. "hard" sets every pixel below Z_GATE to exactly 0 -- an honest
# binary claim, but it makes a ~0.4-unit pixel jump out of a field of exact
# zeros the moment |z| crosses 3, which reads as speckle rather than an image.
# "soft" ramps the amplitude in over |z| in [SOFT_Z_LO, SOFT_Z_HI] instead, so
# confidence shows as brightness and the background still bottoms out at 0.
SOFT_Z_LO, SOFT_Z_HI = 2.0, 3.5
# Global cap->PPG lag search half-width (s). The rig constant is ~0.05-0.10 s.
LAG_SEARCH_S = 0.5
# Half-width (Hz) of the "is the peak really at the heart rate" window used by
# the spectral diagnostics. Only ever used to describe a pixel, never to filter
# one in -- see PURITY_NOTE in compute_spectral_quality.
PEAK_HALF_HZ = 0.12
# Broadband-motion veto. A pixel carrying more than this multiple of the quiet
# background's OFF-PEAK cardiac-band power is a mover, not a pulse, whatever its
# correlation says. Measured: real contact pixels sit at 1.5-3.3x (p95 3.3-5.9x)
# while stylus pixels sit at 6.3-102x, so 10x separates them with no measured
# cost in sensitivity.
BROADBAND_VETO_X = 10.0
# Reference PPG must clear this in-band SNR or the whole map is noise.
REF_MIN_SNR_DB = 5.0
# "Far field" control: pixels this many dilations away from any contact.
FAR_FIELD_DILATIONS = 4

# Soft PPG-lock gate, kept for oneplus_perfusion_monitor (live rolling window).
LOCK_LO = 0.15
LOCK_HI = 0.40

# Color scale for amplitude: 0 .. this percentile of positive pixels.
AMP_VMIN = 0.0
AMP_VMAX_PERCENTILE = 90.0

# The headline panel. One map, one answer.
CPG_PANEL = ("cpg", "cpg_map", "CPG pulse amplitude (p-p units)", "RdBu_r", "cpg")
# Same values with the sign dropped, so inverted cores read as amplitude too.
ABS_CPG_PANEL = ("cpg_abs", "cpg_abs_map", "|CPG| pulse amplitude (p-p units)", "inferno", "amp")

# Diagnostics: shown with --diagnostics, saved with --all.
DIAGNOSTIC_PANELS = (
    ("r", "r_map", "PPG correlation r (lag-aligned)", "RdBu_r", (-1.0, 1.0)),
    ("z", "z_map", "surrogate-null z", "RdBu_r", "sym"),
    ("amp", "amp_map", "HR-band amp (ungated)", "inferno", "amp"),
    ("snr", "snr_map", "HR-band SNR (dB, ungated)", "viridis", None),
    ("dc", "dc_map", "DC capacitance (mean)", "inferno", "amp"),
    ("purity", "purity_map", "PSD purity at f_hr", "magma", (0.0, 0.5)),
    ("broadband", "bb_excess_map", "broadband excess (x background)", "cividis", (0.0, 10.0)),
)

# Legacy panel table, still used by importers of the spectral maps.
HEATMAP_PANELS = (
    ("amp", "amp_map", "HR-band amp", "inferno", "amp"),
    ("snr", "snr_map", "HR-band SNR (dB)", "viridis", None),
    ("lock", "lock_map", "PPG phase-lock r", "RdBu_r", (-1.0, 1.0)),
    ("corr", "corr_map", "PPG correlation r", "RdBu_r", (-1.0, 1.0)),
)
ALL_ONLY_PANELS = (("dc", "dc_map", "DC capacitance (mean)", "inferno", "amp"),)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_camera_ppg(session_dir: Path, channel: str = "green") -> pd.DataFrame:
    """Front-camera PPG on the shared session clock (t_s, value).

    Prefers ``camera_ppg.csv`` (true red/green/blue ROI means); falls back to
    ``ppg_green.csv`` (legacy camera *red* stored under a ``green`` header).
    """
    cam = session_dir / CAMERA_PPG_FILENAME
    if cam.is_file():
        df = pd.read_csv(cam)
        if channel not in df.columns:
            raise ValueError(f"{cam} has no '{channel}' column (have {list(df.columns)})")
        if "t_s" not in df.columns:
            raise ValueError(f"{cam} needs a t_s column")
        return pd.DataFrame({"t_s": df["t_s"].to_numpy(float), "value": df[channel].to_numpy(float)})

    green = session_dir / "ppg_green.csv"
    if green.is_file():
        df = pd.read_csv(green)
        tcol = "t_s" if "t_s" in df.columns else "elapsed_s"
        print("  [ppg] camera_ppg.csv missing; using ppg_green.csv (legacy red channel)")
        return pd.DataFrame({"t_s": df[tcol].to_numpy(float), "value": df["green"].to_numpy(float)})

    raise FileNotFoundError(f"No camera_ppg.csv or ppg_green.csv in {session_dir}")


def load_max30101_ppg(session_dir: Path, channel: str = "green") -> tuple[pd.DataFrame, str]:
    """MAX30101 fingertip PPG on the shared session clock (t_s, value)."""
    hit = next(
        (item for item in available_ppg_sources(session_dir) if item[0] == MAX30101_LABEL),
        None,
    )
    if hit is None:
        raise FileNotFoundError(
            f"No MAX30101 PPG in {session_dir} (need serial_ppg.csv, or "
            f"ppg_green.csv from a sensor-only recording)"
        )
    label, filename = hit
    col = channel or ppg_value_column(label)
    ppg = load_ppg(session_dir, filename=filename, value_column=col)
    if ppg is None or ppg.empty:
        raise FileNotFoundError(f"{filename} is empty in {session_dir}")
    return (
        pd.DataFrame({
            "t_s": ppg["t_s"].to_numpy(float),
            "value": ppg["green"].to_numpy(float),
        }),
        f"{label} ({filename}:{col})",
    )


def load_reference_ppg(session_dir: Path, source: str, channel: str = "green"):
    """Reference pulse trace, chosen by ``source`` in {max30101, camera, auto}.

    ``auto`` scores every available reference by its own in-band pulse SNR and
    keeps the best. That matters: on these sessions the camera PPG reads
    5.1-13.6 dB and reports a heart rate 30 bpm wrong on two of the whole-hand
    benchmarks, while the MAX30101 reads 19-34 dB on all of them. Nothing else
    in the pipeline flags a dead reference, and a dead reference makes every
    pixel of this map meaningless rather than obviously wrong.
    """
    candidates: list[tuple[pd.DataFrame, str]] = []
    if source in ("max30101", "auto"):
        try:
            candidates.append(load_max30101_ppg(session_dir, channel=channel))
        except (FileNotFoundError, ValueError) as exc:
            if source == "max30101":
                raise
            print(f"  [ppg] MAX30101 unavailable: {exc}")
    if source in ("camera", "auto"):
        try:
            cam = load_camera_ppg(session_dir, channel=channel)
            candidates.append((cam, f"{CAMERA_LABEL} ({CAMERA_PPG_FILENAME}:{channel})"))
        except (FileNotFoundError, ValueError) as exc:
            if source == "camera":
                raise
            print(f"  [ppg] camera PPG unavailable: {exc}")
    if not candidates:
        raise FileNotFoundError(f"No usable reference PPG in {session_dir}")
    if len(candidates) == 1:
        df, label = candidates[0]
        print(f"  [ppg] reference: {label}")
        return df, label

    scored = []
    for df, label in candidates:
        snr, f_hr = _trace_pulse_snr(df["t_s"].to_numpy(float), df["value"].to_numpy(float))
        scored.append((snr, f_hr, df, label))
        print(f"  [ppg] candidate {label}: in-band SNR {snr:5.1f} dB, HR {f_hr * 60:5.1f} bpm")
    scored.sort(key=lambda item: item[0], reverse=True)
    snr, _, df, label = scored[0]
    print(f"  [ppg] reference: {label}  (best in-band SNR, {snr:.1f} dB)")
    return df, label


def _trace_pulse_snr(t: np.ndarray, v: np.ndarray, fs: float = 20.0) -> tuple[float, float]:
    """In-band pulse SNR (dB) and peak frequency of an irregularly sampled trace."""
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    good = np.isfinite(t) & np.isfinite(v)
    t, v = t[good], v[good]
    if len(t) < 100:
        return -np.inf, float("nan")
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    x = np.interp(grid, t, v)
    sos = signal.butter(3, [CARDIAC_LO_HZ, CARDIAC_HI_HZ], btype="band", fs=fs, output="sos")
    edge = min(int(EDGE_TRIM_S * fs), len(x) // 4)
    xb = signal.sosfiltfilt(sos, x - x.mean())[edge:len(x) - edge]
    if len(xb) < 200:
        return -np.inf, float("nan")
    f, p = signal.welch(xb, fs=fs, nperseg=min(1024, len(xb) // 4))
    band = (f >= CARDIAC_LO_HZ) & (f <= CARDIAC_HI_HZ)
    f_hr = float(f[band][np.argmax(p[band])])
    d = np.abs(f - f_hr)
    floor = np.median(p[(d > 0.25) & (d <= 0.6)]) + 1e-30
    return float(10.0 * np.log10(p[d <= 0.12].max() / floor)), f_hr


# --------------------------------------------------------------------------- #
# Clock audit -- "are the three streams actually synced?"
# --------------------------------------------------------------------------- #
def audit_session_clocks(session_dir: Path) -> dict:
    """Check the recorder's clock topology from the files themselves.

    The recorders (``oneplus_ppg_monitor`` / ``oneplus_cap_camera_thermal_monitor``)
    stamp capacitance and camera PPG with the TABLET's clock, rebased on one
    ``device_epoch_anchor_ms`` read over adb at session start; the serial
    MAX30101 is stamped with the HOST monotonic clock. So:

      * cap <-> camera:  exact by construction (same anchor, same device clock)
      * cap <-> serial:  offset by however long the adb anchor read took,
                         constant for the session, no drift

    This measures all three residuals so the offset is a reported number rather
    than an assumption.
    """
    out: dict = {"session": session_dir.name}
    meta_path = session_dir / "metadata.json"
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    anchor = meta.get("device_epoch_anchor_ms")
    out["device_epoch_anchor_ms"] = anchor

    cap = load_capacitance_session(session_dir / CAP_FILENAME)
    ts = cap.timestamp_ms.astype(float)
    el = cap.elapsed_s.astype(float)
    out["cap_frames"] = int(len(el))
    out["cap_fs_hz"] = float(1.0 / np.median(np.diff(el))) if len(el) > 1 else float("nan")
    flat = cap.delta.reshape(len(el), -1)
    out["cap_stale_pct"] = (
        100.0 * float(np.mean(np.all(np.isclose(np.diff(flat, axis=0), 0.0), axis=1)))
        if len(el) > 1 else 0.0
    )
    if anchor:
        # elapsed_s should BE (device_ts - anchor)/1000 to sub-ms.
        out["cap_device_clock_residual_ms"] = float(
            np.abs(el - (ts - anchor) / 1000.0).max() * 1000.0
        )
    # Each stream implies a host-epoch t0 = timestamp_ms - t_s*1000. Its drift
    # across the session is the clock-rate mismatch; its value is the offset.
    implied: dict[str, np.ndarray] = {}
    for name, filename, col in (
        ("serial", "serial_ppg.csv", "green"),
        ("camera", CAMERA_PPG_FILENAME, "green"),
    ):
        path = session_dir / filename
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if "t_s" not in df.columns or "timestamp_ms" not in df.columns or df.empty:
            continue
        t0 = df["timestamp_ms"].to_numpy(float) - df["t_s"].to_numpy(float) * 1000.0
        implied[name] = t0
        out[f"{name}_samples"] = int(len(df))
        out[f"{name}_fs_hz"] = (
            float(1.0 / np.median(np.diff(df["t_s"].to_numpy(float)))) if len(df) > 1 else float("nan")
        )
        out[f"{name}_t0_drift_ms"] = float(t0[-1] - t0[0])
        out[f"{name}_span_s"] = (float(df["t_s"].iloc[0]), float(df["t_s"].iloc[-1]))
        if col in df.columns:
            snr, f_hr = _trace_pulse_snr(df["t_s"].to_numpy(float), df[col].to_numpy(float))
            out[f"{name}_snr_db"] = snr
            out[f"{name}_hr_bpm"] = f_hr * 60.0
    if "serial" in implied and "camera" in implied:
        # Camera's implied host t0 carries adb transport latency on top of the
        # anchor error, so this is an upper bound on the cap<->serial offset.
        out["serial_vs_camera_offset_ms"] = (
            float(implied["camera"][0] - implied["serial"][0]),
            float(implied["camera"][-1] - implied["serial"][-1]),
        )
    out["cap_span_s"] = (float(el[0]), float(el[-1]))
    return out


def print_clock_audit(audit: dict, verbose: bool = False) -> None:
    """One compact block on every run; the full table with --audit-clocks."""
    fs = audit.get("cap_fs_hz", float("nan"))
    resid = audit.get("cap_device_clock_residual_ms")
    print("  [clocks] cap {:.2f} Hz ({} frames, {:.1f}% stale)".format(
        fs, audit.get("cap_frames", 0), audit.get("cap_stale_pct", 0.0)))
    if resid is not None:
        verdict = "device clock, exact" if resid < 2.0 else f"UNEXPECTED residual {resid:.1f} ms"
        print(f"  [clocks] cap elapsed_s vs device_epoch_anchor_ms: {resid:.3f} ms -> {verdict}")
    else:
        print("  [clocks] no device_epoch_anchor_ms: cap elapsed is host-arrival time "
              "(older recorder); expect a larger, still constant, offset")
    for name in ("serial", "camera"):
        if f"{name}_samples" not in audit:
            continue
        drift = audit.get(f"{name}_t0_drift_ms", float("nan"))
        snr = audit.get(f"{name}_snr_db", float("nan"))
        hr = audit.get(f"{name}_hr_bpm", float("nan"))
        print(f"  [clocks] {name:<6} {audit[f'{name}_samples']:6d} samples @ "
              f"{audit.get(f'{name}_fs_hz', float('nan')):5.1f} Hz | implied-t0 drift "
              f"{drift:+.0f} ms over the session | pulse SNR {snr:5.1f} dB, HR {hr:5.1f} bpm")
    off = audit.get("serial_vs_camera_offset_ms")
    if off is not None:
        print(f"  [clocks] host-clock (serial) vs device-clock (cap/camera) offset: "
              f"{off[0]:+.0f} ms at start, {off[1]:+.0f} ms at end "
              f"-> constant to {abs(off[1] - off[0]):.0f} ms, no drift")
    if verbose:
        for key in sorted(audit):
            print(f"      {key}: {audit[key]}")


# --------------------------------------------------------------------------- #
# Motion exclusion
# --------------------------------------------------------------------------- #
def _saved_session_motion_intervals(session_dir: Path) -> tuple[list[tuple[float, float]], str] | None:
    """Union of per-region saved periods (manual wins per region), else None."""
    if not motion_periods_path(session_dir).is_file():
        return None
    intervals: list[tuple[float, float]] = []
    n_manual = 0
    n_auto = 0
    for idx in range(64):
        automatic, manual = load_region_periods(session_dir, idx)
        if manual is not None:
            intervals.extend(manual)
            n_manual += 1
        elif automatic:
            intervals.extend(automatic)
            n_auto += 1
    if not n_manual and not n_auto:
        return None
    source = "manual" if n_manual else "automatic"
    return normalize_intervals(intervals), source


def session_motion_mask(
    session_dir: Path,
    t: np.ndarray,
    cap_u: np.ndarray,
    ppg_u: np.ndarray,
    fs: float,
    contact_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, str, list[tuple[float, float]]]:
    """Same motion mask as ``oneplus_view`` / ``train_hr_prediction``.

    Prefer saved ``motion_periods.json`` (union across regions). Otherwise run
    ``detect_motion_mask`` on contact pixels plus the reference trace.

    ``motion_periods.json`` intervals are seconds from the *downstream* origin --
    max(first frame of the first regions.npz period, PPG t_s min) -- which is
    exactly ``t[0]`` here, not the start of the recording.
    """
    t = np.asarray(t, float)
    t_elapsed = t - float(t[0])
    saved = _saved_session_motion_intervals(session_dir)
    if saved is not None:
        intervals, source = saved
        mask = intervals_to_mask(t_elapsed, intervals)
    else:
        if contact_mask is not None and np.asarray(contact_mask).any():
            pixels = cap_u[:, np.asarray(contact_mask, dtype=bool)]
        else:
            pixels = cap_u.reshape(len(t), -1)
        mask, _ = detect_motion_mask(pixels, ppg_u, fs=fs)
        source = "detected"
    mask = np.asarray(mask, dtype=bool) | ~np.isfinite(ppg_u)
    intervals = [
        (float(t_elapsed[lo]), float(t_elapsed[hi - 1]))
        for lo, hi in clean_slices(~mask, min_samples=1)
    ]
    return mask, source, intervals


# --------------------------------------------------------------------------- #
# Session / region loading
# --------------------------------------------------------------------------- #
def load_full_frame(session_dir: Path):
    """Load the whole delta matrix as (T, n_y, n_x) plus per-frame time stamps."""
    session = load_capacitance_session(session_dir / CAP_FILENAME)
    grid = session.delta.astype(np.float64)  # (T, n_y, n_x)
    return session.elapsed_s, session.timestamp_ms, session.frame_ids, grid


def load_contact_mask(session_dir: Path, shape) -> np.ndarray | None:
    """Optional saved contact mask (regions.npz combined_mask) for a contour overlay."""
    npz_path = session_dir / "regions.npz"
    if not npz_path.is_file():
        return None
    try:
        npz = np.load(npz_path, allow_pickle=False)
    except (ValueError, OSError):
        return None
    if "combined_mask" not in npz.files:
        return None
    mask = np.asarray(npz["combined_mask"], dtype=bool)
    return mask if mask.shape == shape else None


def load_regions_period_slices(session_dir: Path, frame_ids: np.ndarray) -> list[tuple[int, int]]:
    """Half-open array slices for the save period(s) recorded in ``regions.npz``."""
    npz_path = session_dir / "regions.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"regions.npz required (defines the analysis period): {npz_path}"
        )
    npz = np.load(npz_path, allow_pickle=False)
    periods_csv = save_periods_csv_frames(npz)
    slices = save_periods_array_slices(frame_ids, periods_csv)
    if not slices and "frame_indices" in npz.files:
        want = set(np.asarray(npz["frame_indices"], dtype=int).tolist())
        sel = np.array([i for i, fid in enumerate(frame_ids) if int(fid) in want])
        if len(sel) > 1:
            slices = [(int(sel[0]), int(sel[-1]) + 1)]
    if not slices:
        raise ValueError(f"regions.npz in {session_dir} has no usable save period")
    return slices


# --------------------------------------------------------------------------- #
# Resampling to a uniform grid (FFT needs even sampling; cap stream is ~6-7 Hz)
# --------------------------------------------------------------------------- #
def _resample_segment(t_frames, grid, t_ppg, v_ppg, fs, start=None, end=None):
    """Uniform resample of one contiguous period; None if too short."""
    t_lo = max(float(t_frames[0]), float(t_ppg[0]))
    t_hi = min(float(t_frames[-1]), float(t_ppg[-1])) - TRIM_END_S
    if start is not None:
        t_lo = max(t_lo, float(start))
    if end is not None:
        t_hi = min(t_hi, float(end))
    if t_hi - t_lo < 5.0:
        return None

    t_common = np.arange(t_lo, t_hi, 1.0 / fs)
    cap_fn = interpolate.interp1d(
        t_frames, grid, axis=0, kind="linear",
        bounds_error=False, fill_value=(grid[0], grid[-1]),
    )
    ppg_fn = interpolate.interp1d(
        t_ppg, v_ppg, kind="linear", bounds_error=False, fill_value=(v_ppg[0], v_ppg[-1])
    )
    return t_common, cap_fn(t_common), ppg_fn(t_common)


def resample_uniform(elapsed, ts_ms, grid, ppg_df, fs, period_slices, start=None, end=None):
    """Put cap frames and PPG on a uniform ``fs`` Hz grid within regions.npz periods.

    Each saved period is resampled on its own so gaps are never interpolated
    across. Returns ``(t, cap, ppg, period_bounds)`` where ``period_bounds`` are
    half-open index ranges into the concatenated arrays -- the CPG score must not
    correlate across them either.
    """
    t_frames, ppg_df = align_cap_ppg_to_wall_clock(ts_ms, elapsed, ppg_df)
    t_frames = np.asarray(t_frames, float)
    t_ppg = ppg_df["t_s"].to_numpy(float)
    v_ppg = ppg_df["value"].to_numpy(float)

    t_parts: list[np.ndarray] = []
    cap_parts: list[np.ndarray] = []
    ppg_parts: list[np.ndarray] = []
    bounds: list[tuple[int, int]] = []
    cursor = 0
    for lo, hi in period_slices:
        if hi <= lo:
            continue
        seg = _resample_segment(
            t_frames[lo:hi], grid[lo:hi], t_ppg, v_ppg, fs, start=start, end=end
        )
        if seg is None:
            continue
        t_seg, cap_seg, ppg_seg = seg
        t_parts.append(t_seg)
        cap_parts.append(cap_seg)
        ppg_parts.append(ppg_seg)
        bounds.append((cursor, cursor + len(t_seg)))
        cursor += len(t_seg)

    if not t_parts:
        raise ValueError("Usable regions.npz period overlap too short (<5 s)")
    if len(t_parts) > 1:
        print(f"  {len(t_parts)} disjoint save periods (resampled separately, not bridged)")

    return np.concatenate(t_parts), np.concatenate(cap_parts), np.concatenate(ppg_parts), bounds


# --------------------------------------------------------------------------- #
# The CPG score: lag-aligned correlation with a circular-shift surrogate null
# --------------------------------------------------------------------------- #
def analysis_runs(
    motion_mask: np.ndarray,
    period_bounds: list[tuple[int, int]],
    fs: float,
) -> list[tuple[int, int]]:
    """Motion-free stretches, clipped to save periods and edge-trimmed.

    Three separate reasons a sample cannot be used:
      * it is inside a motion interval,
      * it is in a different save period from its neighbour (never bridge), and
      * it is within ``EDGE_TRIM_S`` of a run boundary, where ``sosfiltfilt``
        rings hard enough to dominate a correlation and inflate a null.
    """
    edge = int(round(EDGE_TRIM_S * fs))
    need = int(round(MIN_RUN_S * fs))
    runs: list[tuple[int, int]] = []
    for p_lo, p_hi in period_bounds:
        sub = np.asarray(motion_mask[p_lo:p_hi], dtype=bool)
        for lo, hi in clean_slices(sub, min_samples=1):
            a, b = p_lo + lo + edge, p_lo + hi - edge
            if b - a >= need:
                runs.append((a, b))
    return runs


def bandpass_runs(x: np.ndarray, runs: list[tuple[int, int]], fs: float,
                  lo_hz: float = CARDIAC_LO_HZ, hi_hz: float = CARDIAC_HI_HZ,
                  edge_s: float = EDGE_TRIM_S) -> list[np.ndarray]:
    """Band-pass each run independently, then drop its filter-transient edges.

    ``runs`` are the POST-trim ranges from ``analysis_runs``; the filter is
    applied to the untrimmed run so the discarded transient is real data, not
    zero padding.
    """
    edge = int(round(edge_s * fs))
    hi_hz = min(hi_hz, 0.45 * fs)
    sos = signal.butter(3, [lo_hz, hi_hz], btype="band", fs=fs, output="sos")
    out = []
    for a, b in runs:
        seg = x[a - edge:b + edge]
        y = signal.sosfiltfilt(sos, seg - seg.mean(axis=0, keepdims=True), axis=0)
        out.append(y[edge:len(y) - edge])
    return out


def _pooled_z(segments: list[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """Per-run z-scoring, plus the pooled within-run sd in original units.

    Each run is standardised on its own so a run with more contact drift cannot
    outvote a quieter one, and so the pooled correlation is the sample-weighted
    mean of the per-run correlations.
    """
    zs = []
    ss = 0.0
    n = 0
    for seg in segments:
        centred = seg - seg.mean(axis=0, keepdims=True)
        sd = centred.std(axis=0)
        zs.append(centred / (sd + 1e-12))
        ss = ss + (centred ** 2).sum(axis=0)
        n += len(seg)
    return zs, np.sqrt(ss / max(n, 1))


def estimate_global_lag(cap_zs, ppg_zs, fs: float, f_hr: float,
                        contact_mask=None, search_s: float = LAG_SEARCH_S) -> tuple[int, float]:
    """One cap->PPG lag for the whole hand, in samples (positive = cap later).

    Two things make this identifiable rather than a wish:

    * **Seed pixels are chosen lag-invariantly**, by in-band spectral power
      ratio, NOT by zero-lag correlation. Seeding on zero-lag r is circular --
      it can only find a lag that is already small, which is precisely the case
      where you do not need it.
    * **The search window is narrower than half a beat**
      (``0.4 / f_hr`` seconds, capped at ``search_s``). On a quasi-periodic
      pulse the anti-phase alignment half a beat away scores just as well under
      ``|xcorr|``, so a wide unconstrained search flips lag and polarity at will;
      inside a sub-beat window only one alignment exists, and ``argmax|xcorr|``
      is then correct whatever the reference's polarity happens to be.

    The lag is applied globally. A per-pixel search would let every pixel pick
    whichever offset flatters it, which on a periodic signal is always available.
    """
    half_beat_s = 0.4 / max(f_hr, 0.5)
    n_lag = max(int(round(min(search_s, half_beat_s) * fs)), 1)

    # Lag-invariant seed selection: band power concentrated near f_hr.
    power = None
    total = 0
    for cz in cap_zs:
        n = len(cz)
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        spec = np.abs(np.fft.rfft(cz, axis=0)) ** 2
        peak = np.abs(freqs - f_hr) <= 0.12
        band = (freqs >= CARDIAC_LO_HZ) & (freqs <= min(CARDIAC_HI_HZ, 0.45 * fs))
        ratio = spec[peak].sum(axis=0) / (spec[band].sum(axis=0) + 1e-30)
        power = ratio * n if power is None else power + ratio * n
        total += n
    power = power / max(total, 1)

    pool = power if contact_mask is None else np.where(contact_mask, power, -np.inf)
    finite = pool[np.isfinite(pool)]
    if finite.size == 0:
        return 0, 0.0
    top = np.isfinite(pool) & (pool >= np.percentile(finite, 99.0))
    if top.sum() < 2:
        top = np.isfinite(pool) & (pool >= np.percentile(finite, 95.0))

    # Sign-align the seeds to the single best one. Neighbouring cap pixels share
    # a lag to well within a sample, so aligning them at zero lag is sound --
    # unlike aligning cap to the PPG, which is the quantity being estimated.
    best = np.unravel_index(int(np.argmax(np.where(top, pool, -np.inf))), pool.shape)
    num = np.zeros(2 * n_lag + 1)
    total = 0
    for cz, pz in zip(cap_zs, ppg_zs):
        seeds = cz[:, top]
        anchor = cz[:, best[0], best[1]]
        sign = np.sign(
            (seeds * anchor[:, None]).mean(axis=0)
        )
        sign[sign == 0] = 1.0
        ref = (seeds * sign).mean(axis=1)
        ref = (ref - ref.mean()) / (ref.std() + 1e-12)
        full = signal.correlate(ref, pz, mode="full")
        lags = signal.correlation_lags(len(ref), len(pz), mode="full")
        keep = np.abs(lags) <= n_lag
        num += np.interp(np.arange(-n_lag, n_lag + 1), lags[keep], full[keep])
        total += len(ref)
    curve = num / max(total, 1)
    best_lag = int(np.argmax(np.abs(curve))) - n_lag
    return best_lag, float(curve[best_lag + n_lag])


def _pooled_corr(cap_zs, ppg_zs) -> np.ndarray:
    """Sample-weighted mean of the per-run Pearson r maps."""
    acc = None
    n = 0
    for cz, pz in zip(cap_zs, ppg_zs):
        contrib = np.tensordot(pz, cz, axes=(0, 0))
        acc = contrib if acc is None else acc + contrib
        n += len(pz)
    return acc / max(n, 1)


def compute_cpg_score(
    cap_u: np.ndarray,
    ppg_u: np.ndarray,
    fs: float,
    runs: list[tuple[int, int]],
    f_hr: float,
    contact_mask: np.ndarray | None = None,
    n_surrogates: int = N_SURROGATES,
    z_gate: float = MIN_ABS_Z,
    gate: str = "none",
    require_neighbour: bool = REQUIRE_NEIGHBOUR,
    lag_samples: int | None = None,
    broadband_veto_x: float = BROADBAND_VETO_X,
    edge_s: float = EDGE_TRIM_S,
    rng: np.random.Generator | None = None,
) -> dict:
    """One signed, null-calibrated pulse-amplitude map plus its diagnostics.

    The null is the whole point. Circularly shifting the reference inside each
    run keeps both signals' spectra and autocorrelation EXACTLY and destroys
    only the alignment to individual beats, so ``sd(null)`` is that pixel's own
    chance level -- large for a narrowband or broadband-motion pixel, small for
    a quiet one. A stylus therefore scores z ~ 0 no matter how loud it is.
    """
    rng = rng or np.random.default_rng(0)
    # ``edge_s`` MUST match the trim ``runs`` was built with (``analysis_runs``
    # offline, ``live_runs`` in the monitor): ``bandpass_runs`` reaches back
    # ``edge_s`` before each run start for filter context, so a smaller trim
    # would index before the array and silently wrap around from its end.
    cap_segs = bandpass_runs(cap_u, runs, fs, edge_s=edge_s)
    ppg_segs = bandpass_runs(ppg_u, runs, fs, edge_s=edge_s)
    if not cap_segs:
        raise ValueError(
            f"No motion-free run survives the {edge_s:.0f}s edge trim at "
            f">= {MIN_RUN_S:.0f}s. Curate the session or widen --min-run-s."
        )
    cap_zs, sd_band = _pooled_z(cap_segs)
    ppg_zs, _ = _pooled_z(ppg_segs)

    if lag_samples is None:
        lag_samples, _ = estimate_global_lag(cap_zs, ppg_zs, fs, f_hr, contact_mask)
    # Positive lag = the capacitive pulse arrives AFTER the reference systole,
    # so the reference is delayed to meet it.
    ppg_lag = [np.roll(pz, lag_samples) for pz in ppg_zs]

    r_map = _pooled_corr(cap_zs, ppg_lag)

    # --- circular-shift surrogate null ------------------------------------- #
    guard = max(int(round(SURROGATE_GUARD_BEATS / max(f_hr, 0.5) * fs)), 2)
    shape = r_map.shape
    null = np.zeros((n_surrogates,) + shape)
    n_total = sum(len(pz) for pz in ppg_lag)
    for cz, pz in zip(cap_zs, ppg_lag):
        n = len(pz)
        hi = n - guard
        if hi <= guard:
            shifts = rng.integers(1, max(n - 1, 2), size=n_surrogates)
        else:
            shifts = rng.integers(guard, hi, size=n_surrogates)
        # (n_surrogates, n) @ (n, n_pixels): one BLAS call per run.
        surr = np.stack([np.roll(pz, int(s)) for s in shifts])
        null += (surr @ cz.reshape(n, -1)).reshape((n_surrogates,) + shape)
    null /= max(n_total, 1)

    null_mu = null.mean(axis=0)
    null_sd = null.std(axis=0) + 1e-12
    z_map = (r_map - null_mu) / null_sd

    # Two-sided normal p. The surrogate distribution is Gaussian to within
    # skew ~0.12 / excess kurtosis ~ -0.13 on these sessions, which 200 draws
    # cannot resolve empirically but a normal tail can.
    p_map = 2.0 * stats.norm.sf(np.abs(z_map))

    # Spectral shape, as a complement to the correlation. The veto is the only
    # part that changes the answer; purity and peak position are reported.
    spec = compute_spectral_quality(cap_segs, fs, f_hr)
    moving = spec["bb_excess_map"] > broadband_veto_x

    sig_map = (np.abs(z_map) >= z_gate) & ~moving
    if require_neighbour:
        sig_map = _drop_isolated(sig_map)
    # Reported for context only -- see the MIN_ABS_Z comment for why neither of
    # these is the gate.
    bh_map = _benjamini_hochberg(p_map, FDR_Q) & (np.abs(z_map) >= z_gate) & ~moving
    z_familywise = float(
        stats.norm.isf(EXPECTED_FALSE_PIXELS / (2.0 * z_map.size))
    )

    # r * sd_band is the rms of the pixel component that tracks the pulse;
    # x 2*sqrt(2) states it as the peak-to-peak of an equivalent sinusoid, the
    # convention the rest of the CPG work quotes amplitudes in.
    amp_signed = 2.0 * np.sqrt(2.0) * r_map * sd_band
    if gate == "none":
        # Raw: no z gate, no broadband veto, no coherence rule. Every pixel
        # shows its measured projection onto the pulse, including the noise
        # floor. sig_map / moving_map are still computed and reported so the
        # statistics stay available, they just do not touch the map.
        cpg_map = amp_signed
    elif gate == "soft":
        # Smoothstep in |z| so the detection boundary is a ramp, not a cliff.
        u = np.clip((np.abs(z_map) - SOFT_Z_LO) / (SOFT_Z_HI - SOFT_Z_LO), 0.0, 1.0)
        weight = u * u * (3.0 - 2.0 * u)
        # The veto and the coherence rule stay hard: those are "this pixel is a
        # mover" and "this pixel stands alone", not "how confident are we".
        weight = np.where(moving, 0.0, weight)
        if require_neighbour:
            weight = np.where(_drop_isolated(np.abs(z_map) >= SOFT_Z_LO), weight, 0.0)
        cpg_map = amp_signed * weight
    else:
        cpg_map = np.where(sig_map, amp_signed, 0.0)

    return dict(
        cpg_map=cpg_map,
        cpg_amp_ungated=amp_signed,
        moving_map=moving,
        gate=gate,
        require_neighbour=bool(require_neighbour),
        bh_map=bh_map,
        z_gate=float(z_gate),
        z_familywise=z_familywise,
        broadband_veto_x=broadband_veto_x,
        **{k: v for k, v in spec.items()},
        r_map=r_map,
        z_map=z_map,
        p_map=p_map,
        sig_map=sig_map,
        null_sd=null_sd,
        sd_band=sd_band,
        lag_samples=int(lag_samples),
        lag_s=float(lag_samples / fs),
        n_runs=len(cap_segs),
        n_samples=int(n_total),
        analysed_s=float(n_total / fs),
        naive_sd=float(1.0 / np.sqrt(max(n_total, 1))),
        cap_segs=cap_segs,
        ppg_segs=ppg_segs,
        runs=runs,
        f_hr=f_hr,
        fs=fs,
    )


def compute_spectral_quality(cap_segs, fs: float, f_hr: float,
                             peak_half_hz: float = PEAK_HALF_HZ) -> dict:
    """Per-pixel PSD shape: does this pixel have a narrow peak AT the heart rate?

    Run-length-weighted Welch PSD over the same motion-free, edge-trimmed runs
    the correlation uses, then three descriptors:

      ``purity``    fraction of 0.7-3 Hz power inside f_hr +/- 0.12 Hz
      ``peak_bpm``  where the pixel's own cardiac-band peak actually sits
      ``bb_excess`` off-peak cardiac-band power / the quiet background's

    PURITY_NOTE -- purity is a DIAGNOSTIC here, not a gate, and the measurement
    is why. As a gate it is perfectly specific (0.0% false positives on the
    far field AND on the loudest stylus pixels in all sessions tested) but far
    too blunt: ``purity > 0.35`` admits only 0.4-15.4% of true contact pixels
    against 17.8-78.2% for the surrogate-null test, because one pixel's CPG is
    simply not very pure -- most of its in-band power is the sensor's own broad
    noise. Even ``purity > 0.20`` throws away half the real pixels.

    ``bb_excess`` is the part of the same spectral information that is worth
    acting on. It asks the complementary question -- not "is there a peak?" but
    "is this pixel ALSO carrying gross broadband power?" -- and on these sessions
    contact pixels sit at 1.5-3.3x background while stylus pixels sit at
    6.3-102x. Vetoing above ``BROADBAND_VETO_X`` cost 0.0-0.3 percentage points
    of contact sensitivity and took the stylus false-positive rate from 17.6% to
    0.0%. That veto is applied in ``compute_cpg_score``.
    """
    freqs = None
    psd = None
    total = 0
    # Longest run first: it sets the frequency grid the others interpolate onto,
    # so a short run can never coarsen the resolution below f_hr +/- 0.12 Hz.
    for seg in sorted(cap_segs, key=len, reverse=True):
        nper = min(1024, max(len(seg) // 4, 64))
        f, p_seg = signal.welch(seg, fs=fs, nperseg=nper, axis=0)
        if psd is None:
            freqs, psd = f, p_seg * len(seg)
        else:
            psd = psd + _interp_spectrum(f, p_seg, freqs) * len(seg)
        total += len(seg)
    psd = psd / max(total, 1)

    band = (freqs >= CARDIAC_LO_HZ) & (freqs <= min(CARDIAC_HI_HZ, 0.45 * fs))
    peak = band & (np.abs(freqs - f_hr) <= peak_half_hz)
    if not peak.any():
        peak = band & (np.abs(freqs - f_hr) <= np.abs(freqs[band] - f_hr).min() + 1e-9)

    band_power = psd[band].sum(axis=0) + 1e-30
    peak_power = psd[peak].sum(axis=0)
    off_peak = band_power - peak_power
    purity = peak_power / band_power
    # The quiet background: most of a 38x54 matrix is untouched, so the median
    # off-peak power over all pixels is the noise floor without needing a mask.
    background = float(np.median(off_peak)) + 1e-30
    bb_excess = off_peak / background
    peak_bpm = freqs[band][np.argmax(psd[band], axis=0)] * 60.0

    ring = band & (np.abs(freqs - f_hr) > 0.25) & (np.abs(freqs - f_hr) <= 0.6)
    floor = np.median(psd[ring], axis=0) + 1e-30 if ring.sum() >= 3 else off_peak + 1e-30
    snr_db = 10.0 * np.log10(psd[peak].max(axis=0) / floor)

    return dict(
        psd=psd, psd_freqs=freqs,
        purity_map=purity,
        bb_excess_map=bb_excess,
        peak_bpm_map=peak_bpm,
        psd_snr_map=snr_db,
        background_off_peak=background,
    )


def _drop_isolated(mask: np.ndarray) -> np.ndarray:
    """Keep only pixels with at least one 8-connected neighbour also set.

    Physical, not cosmetic: the touch controller's fringing field spreads one
    contact over several nodes, so a real pulse never occupies exactly one
    pixel, while chance survivors are scattered singletons. Measured on the
    eight reference sessions this removed 100% of the far-field false positives
    in seven of them at no cost to contact sensitivity.
    """
    mask = np.asarray(mask, dtype=bool)
    neighbours = ndimage.convolve(
        mask.astype(np.int16), np.ones((3, 3), np.int16), mode="constant"
    ) - mask
    return mask & (neighbours >= 1)


def _benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """BH step-up over every pixel. Returns the rejection mask."""
    flat = np.asarray(p, float).ravel()
    order = np.argsort(flat)
    ranked = flat[order]
    m = len(ranked)
    below = ranked <= q * np.arange(1, m + 1) / m
    keep = np.zeros(m, dtype=bool)
    if below.any():
        keep[order[: int(np.max(np.where(below)[0])) + 1]] = True
    return keep.reshape(np.asarray(p).shape)


def beat_triggered_average(cap_segs, ppg_segs, fs, f_hr, pre_s=0.3, post_s=0.7):
    """Average every pixel around each reference systole. Diagnostic / figure use.

    Independent of the correlation score and of any narrowband filter: over
    hundreds of beats a real pulse builds a waveform and anything else averages
    away. Returns ``(lag_s, mean (win, n_y, n_x), n_beats)``.
    """
    a, b = int(round(pre_s * fs)), int(round(post_s * fs))
    segs = []
    for cap_seg, ppg_seg in zip(cap_segs, ppg_segs):
        pz = ppg_seg / (ppg_seg.std() + 1e-12)
        peaks, _ = signal.find_peaks(
            pz, distance=max(int(0.6 / max(f_hr, 0.5) * fs), 2), prominence=0.3
        )
        for k in peaks:
            if k - a >= 0 and k + b < len(cap_seg):
                segs.append(cap_seg[k - a:k + b])
    if len(segs) < 10:
        return np.arange(-a, b) / fs, None, 0
    stack = np.asarray(segs)
    stack = stack - stack.mean(axis=1, keepdims=True)
    return np.arange(-a, b) / fs, stack.mean(axis=0), len(stack)


# --------------------------------------------------------------------------- #
# Kamshilin lock-in (Biomed. Opt. Express 2:996, 2011; Sci. Rep. 5:10494, 2015)
#
# Same motion-free, band-passed runs as ``compute_cpg_score``. What changes is
# the *score* at each pixel:
#   * complex lock-in (in-phase + Hilbert quadrature) so a pixel that peaks
#     mid-beat is not scored as zero
#   * amplitude as cosine A, then AC/DC = A / mean(cap) as a percent -- their
#     quantity, not our peak-to-peak controller units
#   * a second reference built from the image itself (spatial mean of contact,
#     then the hottest spots) with a piecewise cosine locked to each beat
#   * a one-cycle movie HC = Re[S] cos φ + Im[S] sin φ
# These write their own files. They do not replace ``cpg_map``.
# --------------------------------------------------------------------------- #
def _amplitude_weight(score: dict) -> np.ndarray:
    """0..1 map-weight already applied to ``cpg_map`` (1.0 when gate is none)."""
    ungated = np.asarray(score["cpg_amp_ungated"], float)
    gated = np.asarray(score["cpg_map"], float)
    w = np.zeros_like(ungated)
    nz = np.abs(ungated) > 1e-12
    w[nz] = gated[nz] / ungated[nz]
    return np.clip(np.abs(w), 0.0, 1.0)


def _zscore_1d(segments: list[np.ndarray]) -> list[np.ndarray]:
    out = []
    for seg in segments:
        x = np.asarray(seg, float)
        x = x - x.mean()
        out.append(x / (x.std() + 1e-12))
    return out


def _hilbert_quad(ref_zs: list[np.ndarray]) -> list[np.ndarray]:
    """Unit-variance 90° companion of each reference run."""
    quad = []
    for ref in ref_zs:
        q = np.imag(signal.hilbert(ref))
        q = q - q.mean()
        quad.append(q / (q.std() + 1e-12))
    return quad


def _lockin_complex(cap_zs, ref_zs) -> tuple[np.ndarray, np.ndarray]:
    """Pearson r against a reference and against its Hilbert quadrature."""
    r_i = _pooled_corr(cap_zs, ref_zs)
    r_q = _pooled_corr(cap_zs, _hilbert_quad(ref_zs))
    return r_i, r_q


def _lockin_cos_sin(cap_zs, cos_zs, sin_zs) -> tuple[np.ndarray, np.ndarray]:
    return _pooled_corr(cap_zs, cos_zs), _pooled_corr(cap_zs, sin_zs)


def _spatial_mean_ref(cap_segs, mask: np.ndarray) -> list[np.ndarray]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("self-reference mask is empty")
    return [np.asarray(seg, float)[:, mask].mean(axis=1) for seg in cap_segs]


def _adaptive_cos_sin(ref_segs, fs: float, f_hr: float):
    """Kamshilin adaptive reference: one cosine/sine per beat, phase-locked
    to the raw reference so a wandering heart rate does not smear the lock-in.

    Each inter-peak interval becomes one cycle of cos/sin. Tails before the
    first peak and after the last are left at 0. If a run has too few peaks,
    fall back to the Hilbert pair of that run.
    """
    dist = max(int(0.6 / max(f_hr, 0.5) * fs), 2)
    min_peaks = 4
    cos_out, sin_out = [], []
    for ref in ref_segs:
        z = np.asarray(ref, float)
        z = z - z.mean()
        z = z / (z.std() + 1e-12)
        peaks, _ = signal.find_peaks(z, distance=dist, prominence=0.3)
        c = np.zeros_like(z)
        s = np.zeros_like(z)
        if len(peaks) < min_peaks:
            h = signal.hilbert(z)
            c, s = np.real(h), np.imag(h)
        else:
            for a, b in zip(peaks[:-1], peaks[1:]):
                n = int(b) - int(a)
                if n < 2:
                    continue
                phi = 2.0 * np.pi * np.arange(n) / n
                c[int(a):int(b)] = np.cos(phi)
                s[int(a):int(b)] = np.sin(phi)
        c = c - c.mean()
        s = s - s.mean()
        cos_out.append(c / (c.std() + 1e-12))
        sin_out.append(s / (s.std() + 1e-12))
    return cos_out, sin_out


def _contact_like_mask(dc_map: np.ndarray, contact_mask: np.ndarray | None,
                       min_dc: float = DC_ACDC_MIN) -> np.ndarray:
    """Pixels whose DC is large enough that AC/DC is a real ratio, not a blow-up."""
    dc = np.asarray(dc_map, float)
    ok = np.isfinite(dc) & (dc >= min_dc)
    if contact_mask is not None:
        ok = ok | np.asarray(contact_mask, dtype=bool)
        # Still refuse near-zero DC even inside the drawn mask -- a mask halo
        # with DC ~ 0 would dominate the colour scale.
        ok = ok & np.isfinite(dc) & (np.abs(dc) >= min_dc)
    return ok


def _pack_lockin(r_i, r_q, sd_band, dc_map, weight) -> dict:
    """Cosine amplitude A, phase, AC/DC % from a complex correlation pair.

    ``I = A cos(ωt + ψ) + B``. Then
        A cos ψ = √2 r_I σ        A sin ψ  from r_Q
        A       = √2 |r| σ        AC/DC = 100 · A / B
    Peak-to-peak is 2A; that is the existing CPG unit, recovered when r_Q = 0
    as ``2√2 r σ``.

    Every pixel keeps a value, including the far-field noise floor -- same
    rule as ``--gate none`` on ``cpg_map``. DC in the denominator is floored
    at ``DC_ACDC_MIN`` so a background pixel with DC ~ 0 cannot explode to
    a fake 50% AC/DC; it still shows as speckle, just not as a hotspot.
    """
    r_c = np.hypot(r_i, r_q)
    inphase = np.sqrt(2.0) * r_i * sd_band * weight
    quad = np.sqrt(2.0) * r_q * sd_band * weight
    amp = np.sqrt(2.0) * r_c * sd_band * weight  # A, always >= 0
    dc_abs = np.maximum(np.abs(np.asarray(dc_map, float)), DC_ACDC_MIN)
    ac_dc = 100.0 * amp / dc_abs
    ac_dc_signed = 100.0 * inphase / dc_abs
    phase = np.degrees(np.arctan2(r_q, r_i))
    return dict(
        r_i=r_i, r_q=r_q, r_c=r_c,
        inphase=inphase, quad=quad, amp=amp,
        ac_dc=ac_dc, ac_dc_signed=ac_dc_signed, phase=phase,
    )


def compute_kamshilin(score: dict, dc_map: np.ndarray,
                      contact_mask: np.ndarray | None = None) -> dict:
    """Complex lock-in + AC/DC + self-reference, on the CPG score's own runs."""
    cap_segs = score["cap_segs"]
    ppg_segs = score["ppg_segs"]
    fs = float(score["fs"])
    f_hr = float(score["f_hr"])
    lag = int(score["lag_samples"])
    sd_band = np.asarray(score["sd_band"], float)
    weight = _amplitude_weight(score)
    valid = _contact_like_mask(dc_map, contact_mask)

    cap_zs, _ = _pooled_z(cap_segs)
    ppg_zs, _ = _pooled_z(ppg_segs)
    ppg_lag = [np.roll(p, lag) for p in ppg_zs]
    ppg_raw_lag = [np.roll(p, lag) for p in ppg_segs]

    r_i, r_q = _lockin_complex(cap_zs, ppg_lag)
    ext = _pack_lockin(r_i, r_q, sd_band, dc_map, weight)

    # Self-reference. First pass: every contact-like pixel. Second pass: the
    # hottest 10% of that amplitude map, which is how they rebuilt RC(t) from
    # the spots that actually pulsate rather than from the whole palm.
    if valid.any():
        self_mask = valid
    elif contact_mask is not None and np.asarray(contact_mask).any():
        self_mask = np.asarray(contact_mask, dtype=bool)
    else:
        self_mask = dc_map >= np.percentile(dc_map, 80)

    self_ref = _spatial_mean_ref(cap_segs, self_mask)
    cos_z, sin_z = _adaptive_cos_sin(self_ref, fs, f_hr)
    r_i_s, r_q_s = _lockin_cos_sin(cap_zs, cos_z, sin_z)
    amp_s = np.hypot(r_i_s, r_q_s)
    if self_mask.any():
        hot = self_mask & (amp_s >= np.percentile(amp_s[self_mask], 90))
    else:
        hot = self_mask
    if int(hot.sum()) >= 8:
        self_ref = _spatial_mean_ref(cap_segs, hot)
        cos_z, sin_z = _adaptive_cos_sin(self_ref, fs, f_hr)
        r_i_s, r_q_s = _lockin_cos_sin(cap_zs, cos_z, sin_z)
        self_source = f"hottest {int(hot.sum())} px of contact"
    else:
        self_source = f"all {int(self_mask.sum())} contact-like px"

    self = _pack_lockin(r_i_s, r_q_s, sd_band, dc_map, weight)

    # Full-field maps, including the noise floor. ``valid`` is only used to
    # *build* the self-reference (average the hand, not the empty screen) and
    # to pick hottest-spot numbers in the report -- it does not punch holes
    # in the image.
    cycle_ext = _cycle_from_lockin(ext["inphase"], ext["quad"], CYCLE_FRAMES)
    cycle_self = _cycle_from_lockin(self["inphase"], self["quad"], CYCLE_FRAMES)
    bta, n_beats = fold_beat_cycle(
        cap_segs, ppg_raw_lag, fs, f_hr, n_phase=CYCLE_FRAMES
    )

    return dict(
        ext=ext, self=self, self_source=self_source,
        valid=valid, weight=weight, hot_mask=hot,
        cycle_ext=cycle_ext, cycle_self=cycle_self,
        bta=bta, n_beats=int(n_beats),
        f_hr=f_hr, fs=fs,
    )


def _cycle_from_lockin(inphase: np.ndarray, quad: np.ndarray, n_frames: int) -> np.ndarray:
    """HC(φ) = Re[S] cos φ + Im[S] sin φ over one beat. Shape (n_frames, n_y, n_x)."""
    phi = np.linspace(0.0, 2.0 * np.pi, n_frames, endpoint=False)
    return (inphase[None, ...] * np.cos(phi)[:, None, None]
            + quad[None, ...] * np.sin(phi)[:, None, None])


def fold_beat_cycle(cap_segs, ref_segs, fs: float, f_hr: float,
                    n_phase: int = CYCLE_FRAMES):
    """Resample every ref-peak-to-peak interval onto ``n_phase`` bins and average.

    This is the non-sinusoidal movie: a sawtooth stays a sawtooth, an inverted
    core stays inverted, instead of being forced through a single cosine.
    """
    dist = max(int(0.6 / max(f_hr, 0.5) * fs), 2)
    min_len = max(int(0.5 / max(f_hr, 0.5) * fs), 3)
    max_len = max(int(1.6 / max(f_hr, 0.5) * fs), min_len + 1)
    phase_dst = np.linspace(0.0, 1.0, n_phase, endpoint=False)
    acc = None
    n = 0
    for cap, ref in zip(cap_segs, ref_segs):
        z = np.asarray(ref, float)
        z = z - z.mean()
        z = z / (z.std() + 1e-12)
        peaks, _ = signal.find_peaks(z, distance=dist, prominence=0.3)
        cap = np.asarray(cap, float)
        for a, b in zip(peaks[:-1], peaks[1:]):
            a, b = int(a), int(b)
            L = b - a
            if L < min_len or L > max_len:
                continue
            src = cap[a:b] - cap[a:b].mean(axis=0, keepdims=True)
            t = np.linspace(0.0, 1.0, L, endpoint=False)
            folded = interpolate.interp1d(
                t, src, axis=0, kind="linear", assume_sorted=True, fill_value="extrapolate"
            )(phase_dst)
            acc = folded if acc is None else acc + folded
            n += 1
    if acc is None or n < 5:
        return None, 0
    return acc / n, n


def far_field_mask(contact_mask: np.ndarray | None, shape,
                   dilations: int = FAR_FIELD_DILATIONS) -> np.ndarray | None:
    """Pixels far enough from contact that any pulse there is a false positive.

    The 1-2 px halo around a finger is NOT a control: the fringing field means
    it really does carry the pulse.
    """
    if contact_mask is None or not np.asarray(contact_mask).any():
        return None
    near = ndimage.binary_dilation(np.asarray(contact_mask, dtype=bool), iterations=dilations)
    far = ~near
    return far if far.sum() >= 50 else None


# --------------------------------------------------------------------------- #
# Legacy spectral maps
#
# Kept because ``oneplus_perfusion_monitor`` scores 12 s rolling windows live,
# where a 200-surrogate null has neither the beats nor the time budget. Offline
# these are DIAGNOSTICS, not answers: amp and snr are blind to whether the
# energy is the pulse, and ``lock_map`` is the narrowband correlation whose
# chance level the CPG score exists to replace.
# --------------------------------------------------------------------------- #
def single_sided_amplitude(x, window, axis=0):
    """Coherent-gain-corrected single-sided amplitude spectrum along ``axis``."""
    X = np.fft.rfft(x, axis=axis)
    amp = 2.0 * np.abs(X) / window.sum()
    return amp, X


def _interp_spectrum(freqs_src, spec, freqs_dst):
    """Interpolate a spectrum whose first axis is frequency onto ``freqs_dst``."""
    freqs_src = np.asarray(freqs_src, float)
    spec = np.asarray(spec)
    rest = spec.shape[1:]
    flat = spec.reshape(spec.shape[0], -1)
    real = np.empty((len(freqs_dst), flat.shape[1]), dtype=np.float64)
    for i in range(flat.shape[1]):
        real[:, i] = np.interp(freqs_dst, freqs_src, np.real(flat[:, i]))
    if np.iscomplexobj(spec):
        imag = np.empty_like(real)
        for i in range(flat.shape[1]):
            imag[:, i] = np.interp(freqs_dst, freqs_src, np.imag(flat[:, i]))
        out = real + 1j * imag
    else:
        out = real
    return out.reshape((len(freqs_dst),) + rest)


def _windowed_spectra(cap_seg, ppg_seg, fs):
    """Hann-windowed single-sided amplitude spectra of one contiguous run."""
    n = cap_seg.shape[0]
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    win = signal.windows.hann(n)
    cap_dt = signal.detrend(cap_seg, axis=0, type="linear")
    cap_amp, cap_X = single_sided_amplitude(cap_dt * win[:, None, None], win, axis=0)
    ppg_dt = signal.detrend(ppg_seg, type="linear")
    ppg_amp, _ = single_sided_amplitude(ppg_dt * win, win)
    return freqs, cap_amp, ppg_amp, cap_X, n


def compute_perfusion_maps(t_common, cap_u, ppg_u, fs, band_hz, motion_mask=None):
    """HR-band amplitude / SNR / phase / narrowband-lock maps + spectra.

    Signature and keys are frozen: ``oneplus_perfusion_monitor`` depends on them.
    """
    n = cap_u.shape[0]
    n_y, n_x = cap_u.shape[1], cap_u.shape[2]
    if motion_mask is None:
        motion_mask = np.zeros(n, dtype=bool)
    else:
        motion_mask = np.asarray(motion_mask, dtype=bool)
        if motion_mask.shape != (n,):
            raise ValueError(f"motion_mask length {motion_mask.size} != {n} samples")

    fft_slices = clean_slices(motion_mask, min_samples=FFT_MIN_SAMPLES)
    if not fft_slices:
        fft_slices = clean_slices(motion_mask, min_samples=max(CORR_MIN_SAMPLES, 16))
    if not fft_slices:
        raise ValueError("Too little clean data after motion exclusion")

    segs = []
    for lo, hi in fft_slices:
        freqs_i, cap_amp_i, ppg_amp_i, cap_X_i, n_i = _windowed_spectra(
            cap_u[lo:hi], ppg_u[lo:hi], fs
        )
        segs.append(
            dict(freqs=freqs_i, cap_amp=cap_amp_i, ppg_amp=ppg_amp_i, cap_X=cap_X_i, n=n_i)
        )

    longest = max(segs, key=lambda s: s["n"])
    freqs = longest["freqs"]
    df_bin = float(fs / longest["n"])

    def _weighted(key):
        acc = None
        wsum = 0.0
        for s in segs:
            spec = _interp_spectrum(s["freqs"], s[key], freqs)
            acc = spec * s["n"] if acc is None else acc + spec * s["n"]
            wsum += s["n"]
        return acc / wsum

    cap_amp = _weighted("cap_amp")
    ppg_amp = _weighted("ppg_amp")

    hr_search = (freqs >= HR_LO_HZ) & (freqs <= HR_HI_HZ)
    hr_idx_rel = np.argmax(ppg_amp[hr_search])
    f_hr = float(freqs[hr_search][hr_idx_rel])

    band = np.abs(freqs - f_hr) <= max(band_hz, df_bin)
    band_idx = np.where(band)[0]
    amp_map = cap_amp[band_idx].max(axis=0)

    guard = max(2.5 * band_hz, 3 * df_bin)
    bg = hr_search & (np.abs(freqs - f_hr) > guard)
    if bg.sum() < 3:
        bg = hr_search & ~band
    floor_map = np.median(cap_amp[bg], axis=0) + 1e-9
    snr_map = 20.0 * np.log10((amp_map + 1e-12) / floor_map)

    X_hr = None
    wsum = 0.0
    for s in segs:
        idx = int(np.argmin(np.abs(s["freqs"] - f_hr)))
        contrib = s["cap_X"][idx] * s["n"]
        X_hr = contrib if X_hr is None else X_hr + contrib
        wsum += s["n"]
    phase_map = np.angle(X_hr / wsum)

    cap_filt = _filter_clean_grid(cap_u, motion_mask, f_hr, band_hz, fs)
    ppg_filt = _filter_clean_1d(ppg_u, motion_mask, f_hr, band_hz, fs)
    lock_map = _pearson_valid(cap_filt, ppg_filt)
    corr_map = _pearson_valid(*_detrend_clean(cap_u, ppg_u, motion_mask))

    gate = np.clip((lock_map - LOCK_LO) / (LOCK_HI - LOCK_LO), 0.0, 1.0)
    gated_amp_map = amp_map * gate

    cap_clean = np.where(motion_mask[:, None, None], np.nan, cap_u)
    dc_map = np.nanmean(cap_clean, axis=0)

    return dict(
        freqs=freqs, df_bin=df_bin, f_hr=f_hr, hr_bpm=f_hr * 60.0,
        band_idx=band_idx, band_hz=band_hz, cap_amp=cap_amp, ppg_amp=ppg_amp,
        cap_filt=cap_filt, ppg_filt=ppg_filt, amp_map=amp_map,
        gated_amp_map=gated_amp_map, snr_map=snr_map, phase_map=phase_map,
        lock_map=lock_map, corr_map=corr_map, dc_map=dc_map,
        motion_mask=motion_mask, n_y=n_y, n_x=n_x,
    )


def _band_edges(f_hr, band_hz, fs):
    bw = max(band_hz, 0.08)
    lo = max(f_hr - bw, 0.3)
    hi = min(f_hr + bw, fs * 0.45)
    if hi <= lo:
        hi = lo + 0.1
    return lo, hi


def butter_band_grid(grid, f_hr, band_hz, fs, order=2):
    lo, hi = _band_edges(f_hr, band_hz, fs)
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, grid - grid.mean(axis=0, keepdims=True), axis=0)


def butter_band_1d(x, f_hr, band_hz, fs, order=2):
    lo, hi = _band_edges(f_hr, band_hz, fs)
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x - x.mean())


def _filter_clean_grid(cap_u, motion_mask, f_hr, band_hz, fs):
    out = np.full(cap_u.shape, np.nan, dtype=float)
    for lo, hi in clean_slices(motion_mask, min_samples=CORR_MIN_SAMPLES):
        out[lo:hi] = butter_band_grid(cap_u[lo:hi], f_hr, band_hz, fs)
    return out


def _filter_clean_1d(ppg_u, motion_mask, f_hr, band_hz, fs):
    out = np.full(ppg_u.shape, np.nan, dtype=float)
    for lo, hi in clean_slices(motion_mask, min_samples=CORR_MIN_SAMPLES):
        out[lo:hi] = butter_band_1d(ppg_u[lo:hi], f_hr, band_hz, fs)
    return out


def _detrend_clean(cap_u, ppg_u, motion_mask):
    cap_dt = np.full(cap_u.shape, np.nan, dtype=float)
    ppg_dt = np.full(ppg_u.shape, np.nan, dtype=float)
    for lo, hi in clean_slices(motion_mask, min_samples=CORR_MIN_SAMPLES):
        cap_dt[lo:hi] = signal.detrend(cap_u[lo:hi], axis=0, type="linear")
        ppg_dt[lo:hi] = signal.detrend(ppg_u[lo:hi], type="linear")
    valid = np.isfinite(ppg_dt)
    return cap_dt[valid], ppg_dt[valid]


def _pearson_map(cap_t, ppg_t):
    s1 = ppg_t - ppg_t.mean()
    s2 = cap_t - cap_t.mean(axis=0, keepdims=True)
    num = np.tensordot(s1, s2, axes=(0, 0))
    denom = np.sqrt((s1 ** 2).sum() * (s2 ** 2).sum(axis=0)) + 1e-12
    return num / denom


def _pearson_valid(cap_t, ppg_t):
    valid = np.isfinite(ppg_t)
    if int(valid.sum()) < CORR_MIN_SAMPLES:
        return np.full(cap_t.shape[1:], np.nan, dtype=float)
    return _pearson_map(cap_t[valid], ppg_t[valid])


# --------------------------------------------------------------------------- #
# Color scales
# --------------------------------------------------------------------------- #
def amp_color_limits(amp: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Color scale for amplitude: 0 .. robust percentile of positive pixels."""
    if mask is not None and mask.any():
        candidates = amp[mask]
    else:
        candidates = amp.ravel()
    candidates = candidates[np.isfinite(candidates)]
    pos = candidates[candidates > 0]
    if pos.size < 5:
        finite = amp[np.isfinite(amp)]
        pos = finite[finite > 0]
    if pos.size == 0:
        return AMP_VMIN, 1.0
    vmax = float(np.percentile(pos, AMP_VMAX_PERCENTILE))
    if vmax <= 0:
        vmax = float(pos.max())
    return AMP_VMIN, max(vmax, 1e-6)


def symmetric_color_limits(data: np.ndarray, percentile: float = 99.0) -> tuple[float, float]:
    """Diverging scale centred on 0 so + and - pulse read at the same weight.

    Zeros are excluded from the percentile: on a gated map they are the 90-95%
    of pixels the gate suppressed, and including them would collapse the scale.
    """
    finite = np.abs(np.asarray(data, float))
    finite = finite[np.isfinite(finite) & (finite > 0)]
    if finite.size == 0:
        return -1.0, 1.0
    v = float(np.percentile(finite, percentile))
    if v <= 0:
        v = float(finite.max())
    return -max(v, 1e-6), max(v, 1e-6)


def panel_color_limits(limits, data: np.ndarray, mask: np.ndarray | None):
    """Resolve ``"amp"`` / ``"cpg"`` / ``"sym"`` / ``None`` / ``(vmin, vmax)``."""
    if limits == "amp":
        return amp_color_limits(data, mask)
    if limits in ("cpg", "sym"):
        return symmetric_color_limits(data)
    if limits == "bg":
        # Scale to the NOISE FLOOR, not to the hand: 4x the map-wide median
        # |value|. Most of a 38x54 matrix is background, so the median is a
        # robust background level and the contact pixels simply clip. This is
        # the view that answers "is there structure in the background, or is it
        # white noise?" -- the full-scale panel cannot show it.
        finite = np.abs(np.asarray(data, float))
        finite = finite[np.isfinite(finite)]
        v = 4.0 * float(np.median(finite)) if finite.size else 1.0
        v = max(v, 1e-6)
        return -v, v
    if limits is None:
        return None, None
    return limits


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_cpg_report(score, spectral, mask=None, ppg_label="MAX30101",
                     ref_snr_db=float("nan"), dc_map=None):
    """Everything needed to decide whether to believe the map."""
    r, z, cpg = score["r_map"], score["z_map"], score["cpg_map"]
    sig = score["sig_map"]
    far = far_field_mask(mask, cpg.shape)

    print(f"\n  Reference: {ppg_label}  |  in-band SNR {ref_snr_db:.1f} dB  |  "
          f"HR {score['f_hr'] * 60:.1f} bpm ({score['f_hr']:.3f} Hz)")
    if ref_snr_db < REF_MIN_SNR_DB:
        print(f"  ** WARNING: reference below {REF_MIN_SNR_DB:.0f} dB. A dead reference makes "
              f"every pixel of this map meaningless, not obviously wrong. **")
    print(f"  Analysed: {score['analysed_s']:.0f} s in {score['n_runs']} motion-free run(s) "
          f"(>= {MIN_RUN_S:.0f} s each, {EDGE_TRIM_S:.0f} s filter edges trimmed)")
    print(f"  Global cap->PPG lag: {score['lag_s']:+.2f} s "
          f"({score['lag_s'] * score['f_hr'] * 360:+.0f} deg of a beat) -- applied to every pixel"
          f"  [resolution 1 sample = {1.0 / score['fs']:.2f} s; the rig constant is ~0.05-0.10 s,"
          f" i.e. under half a sample and well under a tenth of a beat]")
    print(f"  Cardiac band {CARDIAC_LO_HZ:.1f}-{CARDIAC_HI_HZ:.1f} Hz (broad: no tone is manufactured)")
    print(f"  Surrogate null: {N_SURROGATES} circular shifts, guard {SURROGATE_GUARD_BEATS:.1f} beats")
    print(f"    chance sd of r  = {np.median(score['null_sd']):.3f} (median over pixels)")
    print(f"    naive 1/sqrt(T) = {score['naive_sd']:.3f}  -> the honest threshold is "
          f"{np.median(score['null_sd']) / max(score['naive_sd'], 1e-9):.1f}x larger")
    coherence = ("isolated pixels dropped" if score.get("require_neighbour", True)
                 else "isolated pixels KEPT")
    print(f"  Significant (|z| >= {score['z_gate']:.1f}, broadband veto, {coherence}): "
          f"{int(sig.sum())}/{sig.size} pixels ({100 * sig.mean():.1f}%)")
    if score.get("gate") == "soft":
        nz = np.count_nonzero(cpg)
        print(f"  Gate: SOFT -- amplitude ramps in over |z| {SOFT_Z_LO:.1f}-{SOFT_Z_HI:.1f}, so "
              f"{nz} pixels ({100 * nz / cpg.size:.1f}%) carry a non-zero value, not {int(sig.sum())}. "
              f"The extra ones are faint by construction.")
    elif score.get("gate") == "none":
        print(f"  Gate: NONE -- raw projection, nothing suppressed. The {int(sig.sum())} "
              f"pixels that WOULD pass |z|>={score['z_gate']:.1f} are still reported below; they "
              f"just are not marked on the map.")
    else:
        print(f"  Gate: HARD -- {100 * np.mean(cpg == 0):.1f}% of the map is exactly 0 by "
              f"construction, and a pixel crossing |z|={score['z_gate']:.1f} jumps straight to its "
              f"full amplitude. Use --gate soft (ramp) or --gate none (raw) instead.")
    print(f"    for reference only: Benjamini-Hochberg q={FDR_Q:g} would keep "
          f"{int(score['bh_map'].sum())}, a family-wise |z| >= {score['z_familywise']:.2f} "
          f"({EXPECTED_FALSE_PIXELS:g} expected false pixel in {sig.size}) would keep "
          f"{int(((np.abs(z) >= score['z_familywise']) & ~score['moving_map']).sum())}")

    if far is not None:
        fp = float(sig[far].mean())
        print(f"  FAR-FIELD CONTROL ({int(far.sum())} px, >{FAR_FIELD_DILATIONS} px from contact): "
              f"{int(sig[far].sum())} significant = {100 * fp:.1f}% false-positive rate")
        loud = np.where(far, score["sd_band"], -np.inf)
        flat = np.argsort(loud, axis=None)[::-1][:5]
        print("    loudest far-field pixels (the motion / stylus trap): "
              "band rms | r | z | significant?")
        for idx in flat:
            rr, cc = np.unravel_index(idx, cpg.shape)
            print(f"      r{rr:>2}c{cc:<2}  {score['sd_band'][rr, cc]:7.2f} | "
                  f"{r[rr, cc]:+.2f} | {z[rr, cc]:+6.1f} | {'YES' if sig[rr, cc] else 'no'}")

    if mask is not None and np.asarray(mask).any():
        inside = np.asarray(mask, dtype=bool)
        print(f"  Inside contact mask ({int(inside.sum())} px): "
              f"{100 * sig[inside].mean():.0f}% significant, "
              f"median |CPG| {np.median(np.abs(cpg[inside])):.2f}, "
              f"p95 {np.percentile(np.abs(cpg[inside]), 95):.2f} controller units")
        pos = sig & inside & (cpg > 0)
        neg = sig & inside & (cpg < 0)
        print(f"    in-phase {int(pos.sum())} px  |  ANTI-phase {int(neg.sum())} px "
              f"({100 * neg.sum() / max(pos.sum() + neg.sum(), 1):.0f}% of significant contact)")


    flat = np.argsort(np.abs(cpg), axis=None)[::-1][:8]
    n_x = cpg.shape[1]
    print("  Top-|CPG| pixels (row,col): CPG | r | z | band rms | DC")
    for idx in flat:
        rr, cc = int(idx // n_x), int(idx % n_x)
        dc = dc_map[rr, cc] if dc_map is not None else float("nan")
        print(f"    r{rr:>2}c{cc:<2}: {cpg[rr, cc]:+7.2f} | {r[rr, cc]:+.2f} | "
              f"{z[rr, cc]:+6.1f} | {score['sd_band'][rr, cc]:6.2f} | {dc:+7.0f}")

    if spectral is not None:
        lock = spectral["lock_map"]
        if far is not None:
            print(f"  [old lock_map, for comparison] far-field |r| p95 = "
                  f"{np.percentile(np.abs(lock[far]), 95):.2f} on pixels touching nothing; "
                  f"CPG z there reaches {np.percentile(np.abs(z[far]), 95):.1f}")


def print_contact_blob_report(score, dc_map, dc_threshold=80.0, min_blob=8):
    """Per contact blob: how much pulse, and where the anti-phase pixels sit.

    The two real sources of negative CPG look different here and should not be
    quoted as one number. A finger inverts at its own saturated DC core, so
    nearly all of its anti-phase pixels land in its top-15% DC pixels. The palm
    (the large blob, when the whole hand is down) is broadly anti-phase with only
    a minority in its core -- a weaker, different effect.
    """
    if dc_map is None:
        return
    lab, n_blobs = ndimage.label(np.asarray(dc_map) > dc_threshold)
    if not n_blobs:
        return
    sizes = np.array([int((lab == i).sum()) for i in range(1, n_blobs + 1)])
    biggest = int(np.argmax(sizes)) + 1
    sig, cpg = score["sig_map"], score["cpg_map"]
    print(f"\n  Contact blobs (DC > {dc_threshold:g}), in-phase vs anti-phase:")
    print(f"    {'blob':<6}{'px':>5}{'DCmax':>7}{'kind':>8}{'sig':>6}{'anti':>7}"
          f"{'in core':>9}{'med |CPG|':>11}")
    for i in range(1, n_blobs + 1):
        blob = lab == i
        if blob.sum() < min_blob:
            continue
        s = sig & blob
        # The palm is the one large blob; individual fingers are ~10-30 px.
        kind = "palm" if (i == biggest and sizes.max() >= 4 * np.median(sizes)) else "finger"
        if not s.any():
            print(f"    {i:<6}{int(blob.sum()):>5}{dc_map[blob].max():>7.0f}{kind:>8}"
                  f"{0:>6}{'-':>7}{'-':>9}{'-':>11}")
            continue
        neg = s & (cpg < 0)
        core = blob & (dc_map >= np.percentile(dc_map[blob], 85))
        in_core = 100.0 * np.mean(core[neg]) if neg.any() else 0.0
        print(f"    {i:<6}{int(blob.sum()):>5}{dc_map[blob].max():>7.0f}{kind:>8}"
              f"{int(s.sum()):>6}{100 * neg.sum() / s.sum():>6.0f}%{in_core:>8.0f}%"
              f"{np.median(np.abs(cpg[s])):>11.2f}")
    print("    'in core' = share of that blob's ANTI-phase pixels inside its own top-15% DC "
          "pixels.\n    ~100% on a finger is the saturated-core inversion; a low value on the "
          "palm is the\n    separate, weaker, broadly-negative palm response.")


def print_report(maps, mask=None, ppg_label="MAX30101"):
    """Legacy spectral report, kept for callers of ``compute_perfusion_maps``."""
    f_hr, df_bin = maps["f_hr"], maps["df_bin"]
    amp = maps["amp_map"]
    snr, lock = maps["snr_map"], maps["lock_map"]
    vmin, vmax = amp_color_limits(amp, mask)
    print(f"  [spectral] HR {maps['hr_bpm']:.1f} bpm (from HR_LOW={HR_LO_HZ} Hz upward, so it can "
          f"disagree with the CPG heart rate), bin {df_bin:.4f} Hz, "
          f"band +/-{maps['band_hz']:.3f} Hz = {len(maps['band_idx'])} bins")
    print(f"  [spectral] amp median {np.median(amp):.2f}, p90 {np.percentile(amp, 90):.2f}, "
          f"max {amp.max():.2f}; color scale [{vmin:.2f}, {vmax:.2f}]")
    print(f"  [spectral] SNR>6 dB AND lock>0.3: {int(((snr > 6) & (lock > 0.3)).sum())}/{amp.size} "
          f"-- note this pair has no null and is NOT the CPG criterion")


# --------------------------------------------------------------------------- #
# Viewer
# --------------------------------------------------------------------------- #
class PerfusionViewer:
    """One CPG map, with the evidence for any pixel one click away.

    The bottom row is the audit trail for the clicked pixel: its beat-triggered
    average against the shuffled-trigger band, its surrogate-null histogram with
    the pixel's own r marked, and its spectrum. A pixel whose r sits inside its
    own null histogram is not a pulse, however tall its spectral peak.
    """

    def __init__(self, t_common, cap_u, ppg_u, score, spectral, mask, session_name,
                 ppg_label="MAX30101", diagnostics=False):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.t = t_common
        self.score = score
        self.spectral = spectral
        self.mask = mask
        self.session_name = session_name
        self.ppg_label = ppg_label
        self.diagnostics = diagnostics
        self.maps = dict(spectral)
        self.maps.update({
            k: score[k]
            for k in ("cpg_map", "r_map", "z_map", "purity_map", "bb_excess_map")
        })
        self.maps["cpg_abs_map"] = np.abs(np.asarray(score["cpg_map"], float))

        cpg = np.abs(np.asarray(score["cpg_map"], float))
        cpg = np.where(np.isfinite(cpg), cpg, -np.inf)
        self.sel = np.unravel_index(int(np.argmax(cpg)), cpg.shape)

        self.lag_s, self.bta, self.n_beats = beat_triggered_average(
            score["cap_segs"], score["ppg_segs"], score["fs"], score["f_hr"]
        )
        panels = [CPG_PANEL, ABS_CPG_PANEL]
        panels += (list(DIAGNOSTIC_PANELS) if diagnostics else
                   [("dc", "dc_map", "DC capacitance (contact)", "inferno", "amp")])
        self.panels = panels
        # Wrap the maps into a grid instead of one very wide row, and give the
        # three pixel-audit panels the full width underneath.
        n_cols = min(4, len(panels))
        n_rows = int(np.ceil(len(panels) / n_cols))
        cols = n_cols * 3  # 3 sub-columns per map cell, so the bottom row of
                           # three panels divides evenly whatever n_cols is.
        far = far_field_mask(mask, cpg.shape)
        fp = (f"  |  far-field false positives {100 * score['sig_map'][far].mean():.1f}%"
              if far is not None else "")
        self.fig = plt.figure(figsize=(4.2 * n_cols, 3.4 * n_rows + 3.6))
        self.fig.suptitle(
            f"CPG imaging  |  {session_name}  |  {ppg_label} HR {score['f_hr'] * 60:.1f} bpm  |  "
            f"lag {score['lag_s']:+.2f}s  |  {score['analysed_s']:.0f}s clean{fp}\n"
            f"(click any map to audit that pixel)",
            fontsize=11,
        )
        gs = self.fig.add_gridspec(
            n_rows + 1, cols,
            height_ratios=[1.25] * n_rows + [1.0], hspace=0.45, wspace=1.15,
        )
        self.map_axes = [
            self.fig.add_subplot(gs[i // n_cols, (i % n_cols) * 3:(i % n_cols) * 3 + 3])
            for i in range(len(panels))
        ]
        third = cols // 3
        self.ax_bta = self.fig.add_subplot(gs[n_rows, 0:third])
        self.ax_null = self.fig.add_subplot(gs[n_rows, third:2 * third])
        self.ax_spec = self.fig.add_subplot(gs[n_rows, 2 * third:cols])

        self._draw_maps()
        self._draw_pixel()
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _draw_maps(self):
        n_cols = min(4, len(self.panels))
        for i, (ax, (_, key, title, cmap, limits)) in enumerate(zip(self.map_axes, self.panels)):
            data = self.maps[key]
            vmin, vmax = panel_color_limits(limits, data, self.mask)
            # Only the leftmost column keeps a y label; otherwise it collides
            # with the previous panel's colorbar ticks.
            self._imshow(ax, data, title, cmap=cmap, vmin=vmin, vmax=vmax,
                         ylabel=(i % n_cols == 0))

    def _imshow(self, ax, data, title, cmap, vmin=None, vmax=None, ylabel=True):
        im = ax.imshow(data, cmap=cmap, aspect="equal", vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("col (x)")
        if ylabel:
            ax.set_ylabel("row (y)")
        self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if self.mask is not None:
            ax.contour(self.mask, levels=[0.5], colors="cyan", linewidths=0.6, alpha=0.7)

    def _draw_pixel(self):
        r, c = self.sel
        s = self.score
        for ax in self.map_axes:
            for art in list(ax.lines):
                art.remove()
            ax.plot(c, r, "o", mfc="none", mec="white", mew=1.8, ms=12)

        # --- beat-triggered average: the model-free check --------------------
        self.ax_bta.clear()
        if self.bta is not None:
            mu = self.bta[:, r, c]
            self.ax_bta.axhline(0, color="0.8", lw=0.8)
            self.ax_bta.plot(self.lag_s, mu, color="crimson", lw=1.6,
                             label=f"pixel r{r}c{c}  ({self.n_beats} beats)")
            self.ax_bta.axvline(0, color="0.5", ls="--", lw=0.8)
            self.ax_bta.axvline(s["lag_s"], color="green", ls=":", lw=1.0,
                                label=f"global lag {s['lag_s']:+.2f}s")
            self.ax_bta.set_xlabel("time from reference systole (s)")
            self.ax_bta.set_ylabel("cap delta (controller units)")
            self.ax_bta.legend(fontsize=7, loc="upper right")
        self.ax_bta.set_title("Beat-triggered average", fontsize=9)

        # --- the surrogate null: is r outside its own chance distribution? ----
        self.ax_null.clear()
        sd = s["null_sd"][r, c]
        rr = s["r_map"][r, c]
        xs = np.linspace(-4.5 * sd, 4.5 * sd, 200)
        self.ax_null.fill_between(xs, stats.norm.pdf(xs, 0.0, sd), color="0.75",
                                  alpha=0.6, label=f"null (sd {sd:.3f})")
        naive = s["naive_sd"]
        self.ax_null.plot(xs, stats.norm.pdf(xs, 0.0, naive), color="steelblue", ls="--",
                          lw=1.0, label=f"naive 1/sqrt(T) ({naive:.3f})")
        self.ax_null.axvline(rr, color="crimson", lw=1.8,
                             label=f"r = {rr:+.3f}  (z {s['z_map'][r, c]:+.1f})")
        self.ax_null.set_xlabel("correlation with reference")
        self.ax_null.set_yticks([])
        self.ax_null.legend(fontsize=7)
        verdict = "PULSE" if s["sig_map"][r, c] else "not significant"
        self.ax_null.set_title(f"Surrogate null -> {verdict}", fontsize=9)

        # --- spectrum ---------------------------------------------------------
        self.ax_spec.clear()
        m = self.spectral
        freqs, bpm = m["freqs"], m["freqs"] * 60.0
        keep = (freqs >= 0.3) & (freqs <= min(CARDIAC_HI_HZ + 0.5, freqs[-1]))
        self.ax_spec.plot(bpm[keep], m["cap_amp"][keep, r, c], color="crimson", lw=1.1,
                          label="pixel")
        ppg_a = m["ppg_amp"][keep]
        scale = m["cap_amp"][keep, r, c].max() / (ppg_a.max() + 1e-9)
        self.ax_spec.plot(bpm[keep], ppg_a * scale, color="0.5", lw=0.9, alpha=0.8,
                          label="reference (scaled)")
        self.ax_spec.axvline(s["f_hr"] * 60.0, color="green", ls="--", lw=0.8)
        self.ax_spec.set_title("Amplitude spectrum", fontsize=9)
        self.ax_spec.set_xlabel("heart rate (bpm)")
        self.ax_spec.set_ylabel("amplitude")
        self.ax_spec.legend(fontsize=7)
        self.ax_spec.margins(x=0)

        self.fig.suptitle(
            self.fig._suptitle.get_text().split("\n")[0]
            + f"\npixel r{r}c{c}: CPG {s['cpg_map'][r, c]:+.2f}  r {s['r_map'][r, c]:+.2f}  "
              f"z {s['z_map'][r, c]:+.1f}  ({'significant' if s['sig_map'][r, c] else 'no pulse'})",
            fontsize=11,
        )
        self.fig.canvas.draw_idle()

    def _on_click(self, event):
        if event.inaxes not in self.map_axes or event.xdata is None:
            return
        c = int(round(event.xdata))
        r = int(round(event.ydata))
        if 0 <= r < self.score["cpg_map"].shape[0] and 0 <= c < self.score["cpg_map"].shape[1]:
            self.sel = (r, c)
            self._draw_pixel()

    def show(self):
        self.plt.show()

    def save(self, path):
        self.fig.savefig(path, dpi=130, bbox_inches="tight")
        print(f"  Saved {path}")


def _write_abs_dc_pair(
    session_dir: Path,
    left: np.ndarray,
    right: np.ndarray,
    vmax_left: float,
    vmax_right: float,
    filename: str,
    interpolation: str,
    native_shape: tuple[int, int],
    dpi: int = 200,
) -> Path:
    """Shared two-panel layout. ``native_shape`` keeps col/row ticks on the 38×54 grid."""
    import matplotlib.pyplot as plt

    previous = plt.rcParams.copy()
    plt.rcParams.update({
        "font.size": 22,
        "axes.titlesize": 24,
        "axes.labelsize": 24,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "axes.linewidth": 1.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    n_y, n_x = native_shape
    panel_w = 6.8
    panel_h = panel_w * (n_y / max(n_x, 1)) + 1.7
    fig, axes = plt.subplots(1, 2, figsize=(panel_w * 2 + 2.8, panel_h))
    extent = (-0.5, n_x - 0.5, n_y - 0.5, -0.5)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#000000")

    panels = (
        (left, "Raw capacitance", vmax_left),
        (right, "|CPG| pulse strength", vmax_right),
    )
    for ax, (data, title, vmax) in zip(axes, panels):
        ax.set_facecolor("black")
        im = ax.imshow(
            np.ma.masked_invalid(data), cmap=cmap, aspect="equal",
            vmin=0.0, vmax=vmax, interpolation=interpolation, extent=extent,
        )
        ax.set_title(title, pad=12)
        ax.set_xlabel("col (x)")
        ax.set_ylabel("row (y)")
        ax.tick_params(width=1.4, length=6, pad=4)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=20, width=1.4, length=6)

    fig.tight_layout(w_pad=2.4)
    path = session_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    plt.rcParams.update(previous)
    print(f"  Saved {path}")
    return path


def save_abs_dc_figure(
    session_dir: Path,
    cpg_map: np.ndarray,
    dc_map: np.ndarray,
    mask: np.ndarray | None = None,
    dpi: int = 200,
) -> Path:
    """Two-panel DC + |CPG| on inferno. Does not touch ``perfusion_map.png``."""
    abs_map = np.abs(np.asarray(cpg_map, float))
    dc = np.asarray(dc_map, float)
    _, abs_vmax = amp_color_limits(abs_map, mask)
    _, dc_vmax = amp_color_limits(dc, mask)
    return _write_abs_dc_pair(
        session_dir, dc, abs_map, dc_vmax, abs_vmax,
        ABS_DC_FILENAME, "nearest", dc.shape, dpi=dpi,
    )


def save_heatmap_panels(session_dir: Path, maps: dict, mask: np.ndarray | None, dpi: int = 180):
    """Save each map as its own PNG for paper figures (no titles, equal aspect)."""
    import matplotlib.pyplot as plt

    n_y, n_x = maps["cpg_map"].shape
    session_name = session_dir.name
    img_w = 5.0
    img_h = img_w * (n_y / max(n_x, 1))
    fig_w, fig_h = img_w + 1.35, img_h + 0.7

    for stem, key, _title, cmap, limits in (CPG_PANEL, ABS_CPG_PANEL) + DIAGNOSTIC_PANELS:
        if key not in maps:
            continue
        vmin, vmax = panel_color_limits(limits, maps[key], mask)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        im = ax.imshow(maps[key], cmap=cmap, aspect="equal", vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        ax.set_xlabel("col (x)", fontsize=14)
        ax.set_ylabel("row (y)", fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        if mask is not None:
            ax.contour(mask, levels=[0.5], colors="cyan", linewidths=0.6, alpha=0.7)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=12)
        path = session_dir / f"perfusion_{stem}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {path}")


def save_cpg_npz(session_dir: Path, score: dict, dc_map: np.ndarray) -> Path:
    """Persist the score so figure and training code need not recompute it."""
    path = session_dir / "cpg_map.npz"
    np.savez_compressed(
        path,
        cpg_map=score["cpg_map"],
        cpg_amp_ungated=score["cpg_amp_ungated"],
        r_map=score["r_map"],
        z_map=score["z_map"],
        p_map=score["p_map"],
        sig_map=score["sig_map"],
        null_sd=score["null_sd"],
        sd_band=score["sd_band"],
        dc_map=dc_map,
        lag_s=score["lag_s"],
        f_hr=score["f_hr"],
        analysed_s=score["analysed_s"],
    )
    print(f"  Saved {path}")
    return path


def print_kamshilin_report(k: dict, score: dict, dc_map: np.ndarray,
                           contact_mask: np.ndarray | None = None):
    """How the AC/DC picture differs from controller-unit CPG, and whether
    the image-derived reference agrees with the external PPG."""
    ext, self = k["ext"], k["self"]
    valid = k["valid"]
    f_hr = k["f_hr"]
    inside = valid
    if contact_mask is not None and np.asarray(contact_mask).any():
        inside = valid & np.asarray(contact_mask, dtype=bool)
    print("\n  Kamshilin lock-in (complex; AC/DC as cosine amplitude / DC, %):")
    print(f"    quadrature of the external PPG recovers extra amplitude: "
          f"median |r_Q|/|r_I| on contact = "
          f"{_safe_median_ratio(ext['r_q'][inside], ext['r_i'][inside]):.2f}  "
          f"(0 = every pixel is exactly in/anti-phase with the PPG)")
    if inside.any():
        a = ext["ac_dc"][inside]
        print(f"    external |AC|/DC on contact: median {np.median(a):.3f}%, "
              f"p90 {np.percentile(a, 90):.3f}%, max {a.max():.3f}%")
        a_s = self["ac_dc"][inside]
        print(f"    self-ref  |AC|/DC on contact: median {np.median(a_s):.3f}%, "
              f"p90 {np.percentile(a_s, 90):.3f}%, max {a_s.max():.3f}%")
        flat = np.array(ext["ac_dc"])
        flat = np.where(inside, flat, -np.inf)
        rr, cc = np.unravel_index(int(np.argmax(flat)), flat.shape)
        print(f"    hottest external AC/DC: r{rr}c{cc} = {ext['ac_dc'][rr, cc]:.3f}%  "
              f"(phase {ext['phase'][rr, cc]:+.0f}°, DC {dc_map[rr, cc]:.0f})")
        flat_s = np.where(inside, self["ac_dc"], -np.inf)
        rs, cs = np.unravel_index(int(np.argmax(flat_s)), flat_s.shape)
        print(f"    hottest self-ref  AC/DC: r{rs}c{cs} = {self['ac_dc'][rs, cs]:.3f}%  "
              f"(phase {self['phase'][rs, cs]:+.0f}°, ref from {k['self_source']})")
        x = ext["ac_dc_signed"][inside]
        y = self["ac_dc_signed"][inside]
        if x.std() > 0 and y.std() > 0:
            r = float(np.corrcoef(x, y)[0, 1])
            sign_ag = 100.0 * np.mean(np.sign(x) == np.sign(y))
            print(f"    signed AC/DC, external vs self-ref: r = {r:+.2f}, "
                  f"sign agreement {sign_ag:.0f}%")
        cpg = np.abs(np.asarray(score["cpg_map"], float))[inside]
        acdc = ext["ac_dc"][inside]
        if cpg.std() > 0 and acdc.std() > 0:
            r2 = float(np.corrcoef(cpg, acdc)[0, 1])
            print(f"    |CPG| (controller units) vs |AC|/DC: r = {r2:+.2f}  "
                  f"(<1 means high-DC cores get down-weighted, which is the point)")
    if k["bta"] is None:
        print("    beat-folded movie: not enough clean beats")
    else:
        print(f"    beat-folded movie: {k['n_beats']} beats at {f_hr * 60:.1f} bpm, "
              f"{CYCLE_FRAMES} phase bins")


def _safe_median_ratio(num, den):
    den = np.abs(np.asarray(den, float))
    num = np.abs(np.asarray(num, float))
    ok = den > 1e-6
    if not ok.any():
        return float("nan")
    return float(np.median(num[ok] / den[ok]))


def _imshow_kam(ax, data, title, cmap, vmin, vmax, mask=None, ylabel=True):
    im = ax.imshow(data, cmap=cmap, aspect="equal", vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("col (x)")
    if ylabel:
        ax.set_ylabel("row (y)")
    if mask is not None:
        ax.contour(mask, levels=[0.5], colors="cyan", linewidths=0.6, alpha=0.7)
    return im


def save_kamshilin_acdc_figure(session_dir: Path, k: dict, score: dict,
                               dc_map: np.ndarray, mask: np.ndarray | None,
                               session_name: str, dpi: int = 140) -> Path:
    """2x3: |CPG| vs |AC|/DC vs phase, for the external PPG and the self-ref."""
    import matplotlib.pyplot as plt

    ext, self = k["ext"], k["self"]
    cpg_abs = np.abs(np.asarray(score["cpg_map"], float))
    _, cpg_vmax = amp_color_limits(cpg_abs, mask)
    _, ac_vmax = amp_color_limits(ext["ac_dc"], mask)
    signed_lo, signed_hi = symmetric_color_limits(ext["ac_dc_signed"])

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2))
    fig.suptitle(
        f"Kamshilin AC/DC  |  {session_name}  |  HR {k['f_hr'] * 60:.1f} bpm\n"
        f"AC = cosine amplitude of the lock-in, DC = mean capacitance; "
        f"self-ref from {k['self_source']}",
        fontsize=11,
    )
    panels = [
        (axes[0, 0], cpg_abs, "|CPG| (p-p units)", "inferno", 0.0, cpg_vmax),
        (axes[0, 1], ext["ac_dc"], "external |AC|/DC (%)", "inferno", 0.0, ac_vmax),
        (axes[0, 2], ext["ac_dc_signed"], "external signed AC/DC (%)", "RdBu_r",
         signed_lo, signed_hi),
        (axes[1, 0], ext["phase"], "external phase (deg)", "twilight", -180.0, 180.0),
        (axes[1, 1], self["ac_dc"], "self-ref |AC|/DC (%)", "inferno", 0.0, ac_vmax),
        (axes[1, 2], self["phase"], "self-ref phase (deg)", "twilight", -180.0, 180.0),
    ]
    for i, (ax, data, title, cmap, vmin, vmax) in enumerate(panels):
        im = _imshow_kam(ax, data, title, cmap, vmin, vmax, mask=mask,
                         ylabel=(i % 3 == 0))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = session_dir / KAMSHILIN_ACDC_FILENAME
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")
    return path


def save_kamshilin_phases(session_dir: Path, k: dict, mask: np.ndarray | None,
                          session_name: str, dpi: int = 140) -> Path:
    """Eight stills of one reconstructed beat -- the static version of the movie."""
    import matplotlib.pyplot as plt

    cycle = k["cycle_ext"]
    n = cycle.shape[0]
    take = np.linspace(0, n, 8, endpoint=False, dtype=int)
    peak = np.max(np.abs(cycle), axis=0)
    v = max(float(np.percentile(peak, AMP_VMAX_PERCENTILE)), 1e-6)
    beat_ms = 1000.0 / max(k["f_hr"], 0.5)
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 7.2))
    fig.suptitle(
        f"Reconstructed cardiac cycle (lock-in, external PPG)  |  {session_name}\n"
        f"HC = Re[S] cos φ + Im[S] sin φ   ·   red = in phase with PPG, blue = anti-phase",
        fontsize=11,
    )
    for ax, idx in zip(axes.ravel(), take):
        phi = 360.0 * idx / n
        t_ms = beat_ms * idx / n
        im = ax.imshow(cycle[idx], cmap="RdBu_r", aspect="equal",
                       vmin=-v, vmax=v, interpolation="nearest")
        ax.set_title(f"φ = {phi:.0f}°  ({t_ms:.0f} ms)", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if mask is not None:
            ax.contour(mask, levels=[0.5], colors="cyan", linewidths=0.5, alpha=0.7)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02,
                 label="cosine amplitude (controller units)")
    path = session_dir / KAMSHILIN_PHASES_FILENAME
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")
    return path


def _save_cycle_gif(path: Path, frames: np.ndarray, mask: np.ndarray | None,
                    title: str, f_hr: float, fps: int = 8,
                    extra_label: str | None = None,
                    pedestal: float = 0.0) -> Path | None:
    """Looping GIF of a (n_phase, n_y, n_x) cycle. Returns None if Pillow is missing.

    ``pedestal`` > 0 lifts the whole movie by that multiple of the display
    scale and switches to a sequential colormap, so the pulse reads as
    2A +/- A brightness instead of a red/blue sign flip through zero. See
    PEDESTAL_MULTIPLE for why the offset is global and is not the real DC.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    n = frames.shape[0]
    peak = np.max(np.abs(frames), axis=0)
    v = max(float(np.percentile(peak, AMP_VMAX_PERCENTILE)), 1e-6)
    base = float(pedestal) * v
    frames = np.asarray(frames, float) + base
    if pedestal > 0:
        cmap, vmin, vmax = "inferno", 0.0, base + v
    else:
        cmap, vmin, vmax = "RdBu_r", -v, v
    beat_ms = 1000.0 / max(f_hr, 0.5)
    fig, (ax, ax_tr) = plt.subplots(
        2, 1, figsize=(6.2, 7.4),
        gridspec_kw={"height_ratios": [4.0, 1.2]},
    )
    im = ax.imshow(frames[0], cmap=cmap, aspect="equal",
                   vmin=vmin, vmax=vmax, interpolation="nearest")
    if mask is not None:
        ax.contour(mask, levels=[0.5], colors="cyan", linewidths=0.6, alpha=0.7)
    ax.set_xlabel("col (x)")
    ax.set_ylabel("row (y)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    title_art = ax.set_title(title, fontsize=11)

    if mask is not None and np.asarray(mask).any():
        trace = frames[:, np.asarray(mask, dtype=bool)].mean(axis=1)
        trace_label = "mean over contact"
    else:
        energy = np.nanmean(np.abs(frames), axis=0)
        keep = energy >= np.percentile(energy, 80)
        trace = frames[:, keep].mean(axis=1)
        trace_label = "mean over strongest 20%"
    phi = np.linspace(0.0, 360.0, n, endpoint=False)
    ax_tr.plot(phi, trace, color="0.2", lw=1.4)
    ax_tr.axhline(base, color="0.8", lw=0.8)
    cursor = ax_tr.axvline(0.0, color="crimson", lw=1.4)
    ax_tr.set_xlim(0.0, 360.0)
    if pedestal > 0:
        ax_tr.set_ylim(0.0, max(base + v, float(trace.max()) * 1.05))
        ax_tr.set_ylabel("level (pedestal + pulse)")
        trace_label += f"  (pedestal {pedestal:g}x, no zero crossing)"
    else:
        ax_tr.set_ylabel("mean pulse")
    ax_tr.set_xlabel("phase in the beat (deg)")
    ax_tr.set_title(trace_label, fontsize=9)
    fig.tight_layout()

    def _update(i):
        im.set_data(frames[i])
        deg = 360.0 * i / n
        t_ms = beat_ms * i / n
        extra = f"  ·  {extra_label}" if extra_label else ""
        title_art.set_text(f"{title}\nφ = {deg:.0f}°  ({t_ms:.0f} ms of beat){extra}")
        cursor.set_xdata([deg, deg])
        return im, title_art, cursor

    anim = FuncAnimation(fig, _update, frames=n, interval=1000.0 / fps, blit=False)
    try:
        anim.save(path, writer=PillowWriter(fps=fps), dpi=110)
    except (ValueError, OSError) as exc:
        print(f"  ** GIF writer failed ({exc}); stills are in {KAMSHILIN_PHASES_FILENAME}")
        plt.close(fig)
        return None
    plt.close(fig)
    print(f"  Saved {path}  ({n} frames, looping one beat at {fps} fps)")
    return path


def select_multibeat_window(score: dict, seconds: float = MULTIBEAT_SECONDS,
                            smooth_px: float = MULTIBEAT_SMOOTH_PX) -> dict | None:
    """A contiguous stretch of the REAL band-passed recording, beat after beat.

    No folding, no lock-in, no averaging: these are the frames as recorded
    (0.7-3 Hz band, motion-free run), so single-beat noise is visible. That is
    the point -- it is the only movie here that shows what one beat actually
    looks like rather than what 228 of them average to.

    The longest motion-free run is used and the window taken from its middle,
    which also keeps the ``np.roll`` reference wrap at the run edges, far from
    what is shown.
    """
    fs = float(score["fs"])
    cap_segs = score["cap_segs"]
    if not cap_segs:
        return None
    lag = int(score["lag_samples"])
    i = int(np.argmax([len(seg) for seg in cap_segs]))
    cap = np.asarray(cap_segs[i], float)
    ppg = np.roll(np.asarray(score["ppg_segs"][i], float), lag)
    n_want = min(int(round(seconds * fs)), len(cap))
    if n_want < int(round(3.0 * fs)):
        return None
    a = (len(cap) - n_want) // 2
    cap = cap[a:a + n_want]
    ppg = ppg[a:a + n_want]
    cap = cap - cap.mean(axis=0, keepdims=True)
    if smooth_px > 0:
        cap = ndimage.gaussian_filter(cap, sigma=(0.0, smooth_px, smooth_px))
    return dict(
        frames=cap, ppg=ppg, fs=fs,
        t_s=np.arange(n_want) / fs,
        seconds=float(n_want / fs),
        run_index=i, n_runs=len(cap_segs),
        smooth_px=float(smooth_px),
    )


def build_beat_replay(bta: np.ndarray, mb: dict, f_hr: float) -> np.ndarray | None:
    """The folded beat played back at the REAL beat times of ``mb``'s window.

    Honest label matters here: the TIMING is measured (every peak-to-peak
    interval of the reference, so beat-to-beat variation is real), the SPATIAL
    PATTERN is the 228-beat average repeated. Nothing in a single frame is raw
    data. It exists because one un-averaged beat is mostly per-pixel noise --
    see ``kamshilin_multibeat.gif`` for what the sensor actually delivers.
    """
    fs = float(mb["fs"])
    z = np.asarray(mb["ppg"], float)
    z = (z - z.mean()) / (z.std() + 1e-12)
    dist = max(int(0.6 / max(f_hr, 0.5) * fs), 2)
    min_len = max(int(0.5 / max(f_hr, 0.5) * fs), 3)
    max_len = max(int(1.6 / max(f_hr, 0.5) * fs), min_len + 1)
    peaks, _ = signal.find_peaks(z, distance=dist, prominence=0.3)
    n = len(z)
    phase = np.full(n, np.nan)
    for a, b in zip(peaks[:-1], peaks[1:]):
        a, b = int(a), int(b)
        if not (min_len <= b - a <= max_len):
            continue
        phase[a:b] = np.arange(b - a) / (b - a)
    if np.isnan(phase).all():
        return None
    # Gaps (a dropped or rejected interval) free-run at the mean rate rather
    # than freezing the picture, so the movie never implies a missing beat.
    step = f_hr / fs
    first = int(np.argmax(~np.isnan(phase)))
    for i in range(first - 1, -1, -1):
        phase[i] = phase[i + 1] - step
    for i in range(first + 1, n):
        if np.isnan(phase[i]):
            phase[i] = phase[i - 1] + step
    n_phase = bta.shape[0]
    idx = np.round(np.mod(phase, 1.0) * n_phase).astype(int) % n_phase
    return np.asarray(bta, float)[idx]


def contact_blob_labels(dc_map, dc_threshold: float = 80.0, min_blob: int = 8):
    """Contact blobs, same rule as ``print_contact_blob_report``: fingers are
    ~10-30 px, the palm is the one large blob."""
    if dc_map is None:
        return None, [], {}
    lab, n = ndimage.label(np.asarray(dc_map) > dc_threshold)
    if not n:
        return None, [], {}
    sizes = np.array([int((lab == i).sum()) for i in range(1, n + 1)])
    biggest = int(np.argmax(sizes)) + 1
    ids = [i for i in range(1, n + 1) if sizes[i - 1] >= min_blob]
    kinds = {
        i: ("palm" if (i == biggest and sizes.max() >= 4 * np.median(sizes))
            else "finger")
        for i in ids
    }
    return lab, ids, kinds


def _region_frames(frames: np.ndarray, lab, ids) -> np.ndarray:
    """Every blob painted with its own per-frame spatial mean; NaN elsewhere."""
    out = np.full(frames.shape, np.nan)
    for i in ids:
        m = lab == i
        out[:, m] = frames[:, m].mean(axis=1)[:, None]
    return out


def _save_multibeat_gif(path: Path, mb: dict, mask: np.ndarray | None,
                        title: str, extra_label: str | None = None,
                        pedestal: float = PEDESTAL_MULTIPLE,
                        dc_map: np.ndarray | None = None,
                        region_panel: bool = True) -> Path | None:
    """Real-time replay of ``select_multibeat_window``, on a display pedestal.

    Two panels, because a per-pixel movie of un-averaged data shows nothing and
    that is a fact about the sensor, not about the plotting. Measured on
    siqi-wholehand-3: the band-passed AMPLITUDE of a contact pixel is only
    1.05x an empty-screen pixel, so brightness alone cannot draw the hand --
    what marks contact is phase agreement with the pulse, which needs either
    averaging (``kamshilin_bta.gif``) or spatial pooling. Pool over one finger
    (16-25 px) and the beat is plain in the raw data: r = +0.43..+0.70 against
    the reference, versus |r| median 0.07 / p90 0.21 for 20-px far-field
    patches. So: left = one pixel's reality, right = one finger's.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    raw = np.asarray(mb["frames"], float)
    t_s = np.asarray(mb["t_s"], float)
    n = raw.shape[0]
    lab, ids, kinds = (contact_blob_labels(dc_map) if region_panel
                       else (None, [], {}))
    two = bool(ids)
    reg = _region_frames(raw, lab, ids) if two else None

    def _scale(frames):
        # Robust: max|.| over an un-averaged movie is an outlier, not the pulse.
        # Region frames are NaN off-blob, so score only the pixels that exist.
        finite = np.isfinite(frames[0])
        peak = np.percentile(np.abs(frames[:, finite]), 98.0, axis=0)
        v = max(float(np.percentile(peak, AMP_VMAX_PERCENTILE)), 1e-6)
        return v, float(pedestal) * v

    v_raw, base_raw = _scale(raw)
    raw_disp = raw + base_raw
    if two:
        v_reg, base_reg = _scale(reg)
        reg_disp = reg + base_reg
    cmap = "inferno" if pedestal > 0 else "RdBu_r"

    if two:
        fig = plt.figure(figsize=(9.6, 6.6))
        gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.6], hspace=0.32)
        ax = fig.add_subplot(gs[0, 0])
        ax_r = fig.add_subplot(gs[0, 1])
        ax_tr = fig.add_subplot(gs[1, :])
    else:
        fig = plt.figure(figsize=(6.2, 7.6))
        gs = fig.add_gridspec(2, 1, height_ratios=[4.0, 1.5], hspace=0.3)
        ax = fig.add_subplot(gs[0, 0])
        ax_r = None
        ax_tr = fig.add_subplot(gs[1, 0])

    def _panel(axis, frame0, v, base, sub):
        vmin, vmax = (0.0, base + v) if pedestal > 0 else (-v, v)
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("0.88")
        image = axis.imshow(frame0, cmap=cm, aspect="equal",
                            vmin=vmin, vmax=vmax, interpolation="nearest")
        if mask is not None:
            axis.contour(mask, levels=[0.5], colors="cyan",
                         linewidths=0.6, alpha=0.7)
        axis.set_xlabel("col (x)")
        axis.set_ylabel("row (y)")
        axis.set_title(sub, fontsize=9)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        return image

    px_label = ("per pixel (raw)" if not mb.get("smooth_px")
                else f"per pixel ({mb['smooth_px']:g}px blur)")
    im = _panel(ax, raw_disp[0], v_raw, base_raw, px_label if two else "")
    im_r = (_panel(ax_r, reg_disp[0], v_reg, base_reg,
                   f"pooled over each contact blob ({len(ids)} regions)")
            if two else None)
    title_art = fig.suptitle(title, fontsize=11)

    # --- traces ---------------------------------------------------------- #
    ppg = np.asarray(mb["ppg"], float)
    ppg = (ppg - ppg.mean()) / (ppg.std() + 1e-12)
    handles = []
    if two:
        # Biggest / strongest blobs first, capped so the legend stays readable.
        order = sorted(ids, key=lambda i: -float(np.nanstd(reg[:, lab == i][:, 0])))
        colors = plt.get_cmap("tab10").colors
        span = 0.0
        for j, i in enumerate(order[:6]):
            tr = reg[:, lab == i][:, 0]
            r = float(np.corrcoef(tr, ppg)[0, 1])
            span = max(span, float(np.percentile(np.abs(tr), 98)))
            ax_tr.plot(t_s, tr + base_reg, lw=1.2, color=colors[j % len(colors)],
                       label=f"{kinds[i]} {i} ({int((lab == i).sum())}px)  r={r:+.2f}")
        ax_tr.axhline(base_reg, color="0.8", lw=0.8)
        ax_tr.plot(t_s, base_reg + ppg / (np.percentile(np.abs(ppg), 98) + 1e-12) * span,
                   color="0.35", lw=0.9, ls="--", alpha=0.8, label="reference PPG")
        base_tr = base_reg
    else:
        if mask is not None and np.asarray(mask).any():
            tr = raw[:, np.asarray(mask, dtype=bool)].mean(axis=1)
            lbl = "mean over contact"
        else:
            energy = np.nanmean(np.abs(raw), axis=0)
            keep = energy >= np.percentile(energy, 80)
            tr = raw[:, keep].mean(axis=1)
            lbl = "mean over strongest 20%"
        r = float(np.corrcoef(tr, ppg)[0, 1])
        span = float(np.percentile(np.abs(tr), 98))
        ax_tr.plot(t_s, tr + base_raw, color="0.2", lw=1.3,
                   label=f"{lbl}  r={r:+.2f}")
        ax_tr.axhline(base_raw, color="0.8", lw=0.8)
        ax_tr.plot(t_s, base_raw + ppg / (np.percentile(np.abs(ppg), 98) + 1e-12) * span,
                   color="tab:blue", lw=0.9, alpha=0.6, label="reference PPG")
        base_tr = base_raw
    cursor = ax_tr.axvline(t_s[0], color="crimson", lw=1.4)
    # The panel scrolls: 28 beats squeezed into one static 20 s axis is a
    # smear, and the point of this movie is to watch individual beats arrive.
    half = min(MULTIBEAT_VIEW_S / 2.0, (t_s[-1] - t_s[0]) / 2.0)
    t_lo, t_hi = float(t_s[0]), float(t_s[-1])
    ax_tr.set_xlim(t_lo, min(t_lo + 2 * half, t_hi))
    ax_tr.set_xlabel("time in the recording window (s)")
    ax_tr.set_ylabel("level (pedestal + pulse)" if pedestal > 0 else "pulse")
    # Headroom so the legend never lands on a trace.
    lo, hi = ax_tr.get_ylim()
    ax_tr.set_ylim(lo, lo + (hi - lo) * 1.55)
    ax_tr.legend(fontsize=6.5, loc="upper right", ncol=3 if two else 2,
                 framealpha=0.9)
    # tight_layout cannot handle these colorbar-bearing axes; place by hand.
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.09,
                        hspace=0.42, wspace=0.18)

    fps = float(mb["fs"])  # real time

    def _update(i):
        im.set_data(raw_disp[i])
        if im_r is not None:
            im_r.set_data(reg_disp[i])
        extra = f"  ·  {extra_label}" if extra_label else ""
        title_art.set_text(f"{title}\nt = {t_s[i]:.1f} s of {mb['seconds']:.0f} s{extra}")
        t = float(t_s[i])
        cursor.set_xdata([t, t])
        lo = min(max(t - half, t_lo), t_hi - 2 * half)
        ax_tr.set_xlim(lo, lo + 2 * half)
        return im, title_art, cursor

    anim = FuncAnimation(fig, _update, frames=n, interval=1000.0 / fps, blit=False)
    try:
        anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    except (ValueError, OSError) as exc:
        print(f"  ** multi-beat GIF writer failed ({exc})")
        plt.close(fig)
        return None
    plt.close(fig)
    print(f"  Saved {path}  ({n} frames, {mb['seconds']:.0f}s of real data at "
          f"{fps:.0f} fps = real time)")
    return path


def save_kamshilin_movies(session_dir: Path, k: dict, mask: np.ndarray | None,
                          session_name: str, score: dict | None = None,
                          dc_map: np.ndarray | None = None,
                          pedestal: float = PEDESTAL_MULTIPLE,
                          multibeat_s: float = MULTIBEAT_SECONDS,
                          multibeat_smooth_px: float = MULTIBEAT_SMOOTH_PX) -> None:
    extra = f"{session_name}, {k['f_hr'] * 60:.0f} bpm"
    _save_cycle_gif(
        session_dir / KAMSHILIN_CYCLE_FILENAME,
        k["cycle_ext"], mask,
        "Reconstructed beat (external PPG lock-in)",
        k["f_hr"], extra_label=extra,
    )
    if k["bta"] is not None:
        _save_cycle_gif(
            session_dir / KAMSHILIN_BTA_FILENAME,
            k["bta"], mask,
            "Phase-folded real beat (not a sinusoid)",
            k["f_hr"], extra_label=f"{k['n_beats']} beats, {extra}",
        )
    # Pedestal copies of both, under their own names.
    if pedestal > 0:
        _save_cycle_gif(
            session_dir / KAMSHILIN_CYCLE_PEDESTAL_FILENAME,
            k["cycle_ext"], mask,
            "Reconstructed beat on a pedestal (external PPG lock-in)",
            k["f_hr"], extra_label=extra, pedestal=pedestal,
        )
        if k["bta"] is not None:
            _save_cycle_gif(
                session_dir / KAMSHILIN_BTA_PEDESTAL_FILENAME,
                k["bta"], mask,
                "Phase-folded real beat on a pedestal",
                k["f_hr"], extra_label=f"{k['n_beats']} beats, {extra}",
                pedestal=pedestal,
            )
    if score is not None and multibeat_s > 0:
        mb = select_multibeat_window(
            score, seconds=multibeat_s, smooth_px=multibeat_smooth_px
        )
        if mb is None:
            print("  ** no motion-free run long enough for the multi-beat movie")
        else:
            smooth = (f", {mb['smooth_px']:g}px smoothing"
                      if mb["smooth_px"] > 0 else "")
            _save_multibeat_gif(
                session_dir / KAMSHILIN_MULTIBEAT_FILENAME, mb, mask,
                "Real recording, beat after beat (band-passed, not averaged)",
                extra_label=f"run {mb['run_index'] + 1}/{mb['n_runs']}{smooth}, {extra}",
                pedestal=pedestal, dc_map=dc_map,
            )
            if k["bta"] is not None:
                replay = build_beat_replay(k["bta"], mb, k["f_hr"])
                if replay is not None:
                    _save_multibeat_gif(
                        session_dir / KAMSHILIN_MULTIBEAT_BTA_FILENAME,
                        dict(mb, frames=replay), mask,
                        "Averaged beat replayed at the real beat times",
                        extra_label=f"{k['n_beats']}-beat average, real timing, {extra}",
                        pedestal=pedestal, region_panel=False,
                    )


def save_kamshilin_npz(session_dir: Path, k: dict, dc_map: np.ndarray) -> Path:
    path = session_dir / KAMSHILIN_NPZ_FILENAME
    np.savez_compressed(
        path,
        ac_dc=k["ext"]["ac_dc"],
        ac_dc_signed=k["ext"]["ac_dc_signed"],
        phase=k["ext"]["phase"],
        amp=k["ext"]["amp"],
        inphase=k["ext"]["inphase"],
        quad=k["ext"]["quad"],
        ac_dc_self=k["self"]["ac_dc"],
        ac_dc_signed_self=k["self"]["ac_dc_signed"],
        phase_self=k["self"]["phase"],
        cycle_ext=k["cycle_ext"],
        cycle_self=k["cycle_self"],
        bta=np.array(k["bta"]) if k["bta"] is not None else np.zeros(0),
        n_beats=k["n_beats"],
        valid=k["valid"],
        dc_map=dc_map,
        f_hr=k["f_hr"],
    )
    print(f"  Saved {path}")
    return path


def write_kamshilin_outputs(session_dir: Path, score: dict, dc_map: np.ndarray,
                            mask: np.ndarray | None, session_name: str,
                            pedestal: float = PEDESTAL_MULTIPLE,
                            multibeat_s: float = MULTIBEAT_SECONDS,
                            multibeat_smooth_px: float = MULTIBEAT_SMOOTH_PX) -> dict:
    """Compute and write every Kamshilin extra. Does not touch perfusion_*.png."""
    k = compute_kamshilin(score, dc_map, contact_mask=mask)
    print_kamshilin_report(k, score, dc_map, contact_mask=mask)
    save_kamshilin_acdc_figure(session_dir, k, score, dc_map, mask, session_name)
    save_kamshilin_phases(session_dir, k, mask, session_name)
    save_kamshilin_movies(
        session_dir, k, mask, session_name, score=score, dc_map=dc_map,
        pedestal=pedestal, multibeat_s=multibeat_s,
        multibeat_smooth_px=multibeat_smooth_px,
    )
    save_kamshilin_npz(session_dir, k, dc_map)
    return k


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", default=DEFAULT_SESSION,
                    help="session directory (default: %(default)s)")
    ap.add_argument("--ppg-source", choices=("max30101", "camera", "auto"), default="max30101",
                    help="reference pulse trace; 'auto' keeps whichever has the "
                         "better in-band SNR (default %(default)s)")
    ap.add_argument("--ppg-channel", default="green",
                    help="reference column to use (default green)")
    ap.add_argument("--fs", type=float, default=RESAMPLE_HZ,
                    help="uniform resample rate in Hz (default %(default)s)")
    ap.add_argument("--surrogates", type=int, default=N_SURROGATES,
                    help="circular-shift surrogates per pixel (default %(default)s)")
    ap.add_argument("--gate", choices=("hard", "soft", "none"), default="none",
                    help="'hard' zeroes every pixel below --z-gate (crisp claim, "
                         "visible cliff); 'soft' ramps amplitude in over |z| "
                         "%.1f-%.1f so confidence reads as brightness; 'none' is "
                         "the raw projection with nothing suppressed "
                         "(default %%(default)s)" % (SOFT_Z_LO, SOFT_Z_HI))
    ap.add_argument("--keep-isolated", action="store_true",
                    help="keep significant pixels that have no significant "
                         "neighbour (default: drop them; they are almost all "
                         "chance -- see _drop_isolated)")
    ap.add_argument("--z-gate", type=float, default=MIN_ABS_Z,
                    help="|z| a pixel must reach against its own surrogate null "
                         "to be kept (default %(default)s; the far-field control "
                         "printed on every run measures what it costs)")
    ap.add_argument("--broadband-veto", type=float, default=BROADBAND_VETO_X,
                    help="reject a pixel whose off-peak band power exceeds this "
                         "multiple of the quiet background (default %(default)s; "
                         "0 disables)")
    ap.add_argument("--lag-s", type=float, default=None,
                    help="force the cap->reference lag in seconds instead of estimating it")
    ap.add_argument("--band-hz", type=float, default=0.12,
                    help="HR half-width for the legacy spectral diagnostics only")
    ap.add_argument("--start", type=float, default=None,
                    help="optional further clip start (s) within the regions.npz period")
    ap.add_argument("--end", type=float, default=None,
                    help="optional further clip end (s) within the regions.npz period")
    ap.add_argument("--audit-clocks", action="store_true",
                    help="print the full stream-sync report and exit")
    ap.add_argument("--diagnostics", action="store_true",
                    help=f"show r / z / spectral panels beside the CPG map; writes "
                         f"{DIAGNOSTICS_FILENAME} instead of {OUTPUT_FILENAME}")
    ap.add_argument("--no-show", action="store_true",
                    help="save perfusion_map.png without opening a window")
    ap.add_argument("--all", action="store_true",
                    help="also save each map as a separate PNG")
    ap.add_argument("--no-npz", action="store_true",
                    help="skip writing cpg_map.npz")
    ap.add_argument("--no-kamshilin", action="store_true",
                    help="skip the extra AC/DC maps and cardiac-cycle movies "
                         "(they never overwrite perfusion_*.png / cpg_map.npz)")
    ap.add_argument("--pedestal", type=float, default=PEDESTAL_MULTIPLE,
                    help="display offset for the *_pedestal.gif / multibeat "
                         "movies, in units of the display scale: the pulse "
                         "rides at N*A +/- A instead of crossing zero "
                         "(default %(default)s; 0 disables the pedestal copies)")
    ap.add_argument("--multibeat-s", type=float, default=MULTIBEAT_SECONDS,
                    help="seconds of the real recording in "
                         f"{KAMSHILIN_MULTIBEAT_FILENAME} (default %(default)s; "
                         "0 skips it)")
    ap.add_argument("--multibeat-smooth-px", type=float, default=MULTIBEAT_SMOOTH_PX,
                    help="Gaussian blur (px) on the multi-beat movie only, where "
                         "single un-averaged beats are noisy (default "
                         "%(default)s; 0 = raw frames)")
    args = ap.parse_args(argv)

    session_dir = Path(args.session).resolve()
    if not session_dir.is_dir():
        ap.error(f"session dir not found: {session_dir}")

    print(f"Session: {session_dir}")
    audit = audit_session_clocks(session_dir)
    print_clock_audit(audit, verbose=args.audit_clocks)
    if args.audit_clocks:
        return 0

    elapsed, ts_ms, frame_ids, grid = load_full_frame(session_dir)
    print(f"  Loaded {grid.shape[0]} frames x {grid.shape[1]}x{grid.shape[2]} pixels")

    period_slices = load_regions_period_slices(session_dir, frame_ids)
    for i, (lo, hi) in enumerate(period_slices):
        print(f"  regions.npz period {i + 1}: frames {int(frame_ids[lo])}-"
              f"{int(frame_ids[hi - 1])}  ({hi - lo} frames, "
              f"{elapsed[lo]:.1f}-{elapsed[hi - 1]:.1f}s)")

    ppg_df, ppg_label = load_reference_ppg(
        session_dir, args.ppg_source, channel=args.ppg_channel
    )
    ref_snr, _ = _trace_pulse_snr(
        ppg_df["t_s"].to_numpy(float), ppg_df["value"].to_numpy(float)
    )

    t_common, cap_u, ppg_u, period_bounds = resample_uniform(
        elapsed, ts_ms, grid, ppg_df, args.fs, period_slices,
        start=args.start, end=args.end,
    )
    print(f"  Analysis window: {t_common[0]:.1f}-{t_common[-1]:.1f}s "
          f"({len(t_common)} samples @ {args.fs:.0f} Hz)")

    mask = load_contact_mask(session_dir, cap_u.shape[1:])
    motion_mask, motion_source, motion_intervals = session_motion_mask(
        session_dir, t_common, cap_u, ppg_u, args.fs, contact_mask=mask,
    )
    print(f"  Motion rejection ({motion_source}): {100.0 * np.mean(motion_mask):.1f}% "
          f"of samples excluded")

    runs = analysis_runs(motion_mask, period_bounds, args.fs)
    if not runs:
        print("  ** No motion-free run survives the edge trim. Curate this session. **")
        return 1

    # Heart rate from the reference itself, over the same clean runs. The band
    # starts at 0.7 Hz, not HR_LOW = 0.5 Hz, so contact-settling drift cannot be
    # elected as a heart rate.
    ppg_runs = bandpass_runs(ppg_u, runs, args.fs)
    ppg_cat = np.concatenate(ppg_runs)
    f_w, p_w = signal.welch(ppg_cat, fs=args.fs, nperseg=min(1024, len(ppg_cat) // 4))
    in_band = (f_w >= CARDIAC_LO_HZ) & (f_w <= min(CARDIAC_HI_HZ, 0.45 * args.fs))
    f_hr = float(f_w[in_band][np.argmax(p_w[in_band])])

    lag_samples = None if args.lag_s is None else int(round(args.lag_s * args.fs))
    score = compute_cpg_score(
        cap_u, ppg_u, args.fs, runs, f_hr,
        contact_mask=mask,
        n_surrogates=args.surrogates,
        z_gate=args.z_gate,
        gate=args.gate,
        require_neighbour=not args.keep_isolated,
        lag_samples=lag_samples,
        broadband_veto_x=(args.broadband_veto if args.broadband_veto > 0 else np.inf),
    )

    # Legacy spectral maps: diagnostics and the click-panel spectrum.
    spectral = compute_perfusion_maps(
        t_common, cap_u, ppg_u, args.fs, args.band_hz, motion_mask=motion_mask,
    )
    spectral["motion_source"] = motion_source
    spectral["motion_intervals"] = motion_intervals

    print_cpg_report(score, spectral, mask=mask, ppg_label=ppg_label,
                     ref_snr_db=ref_snr, dc_map=spectral["dc_map"])
    print_contact_blob_report(score, spectral["dc_map"])
    print_spectral_complement(score, mask)
    print_report(spectral, mask=mask, ppg_label=ppg_label)

    if not args.no_npz:
        save_cpg_npz(session_dir, score, spectral["dc_map"])

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    viewer = PerfusionViewer(
        t_common, cap_u, ppg_u, score, spectral, mask, session_dir.name,
        ppg_label=ppg_label, diagnostics=args.diagnostics,
    )
    viewer.save(session_dir / (DIAGNOSTICS_FILENAME if args.diagnostics else OUTPUT_FILENAME))
    if not args.diagnostics:
        save_abs_dc_figure(session_dir, score["cpg_map"], spectral["dc_map"], mask=mask)
    if args.all:
        save_heatmap_panels(session_dir, viewer.maps, mask)
    if not args.no_kamshilin:
        write_kamshilin_outputs(
            session_dir, score, spectral["dc_map"], mask, session_dir.name,
            pedestal=args.pedestal, multibeat_s=args.multibeat_s,
            multibeat_smooth_px=args.multibeat_smooth_px,
        )
    if not args.no_show:
        viewer.show()
    return 0


def print_spectral_complement(score, mask=None):
    """The PSD-shape view, reported beside the correlation so both are visible."""
    purity = score["purity_map"]
    bb = score["bb_excess_map"]
    peak_bpm = score["peak_bpm_map"]
    sig = score["sig_map"]
    moving = score["moving_map"]
    far = far_field_mask(mask, purity.shape)
    hr_bpm = score["f_hr"] * 60.0

    print(f"\n  Spectral complement (PSD shape, f_hr +/- {PEAK_HALF_HZ} Hz):")
    groups = [("significant", sig)]
    if mask is not None and np.asarray(mask).any():
        groups.append(("contact mask", np.asarray(mask, dtype=bool)))
    if far is not None:
        groups.append(("far field", far))
    for name, msk in groups:
        if not msk.any():
            continue
        agree = np.abs(peak_bpm[msk] - hr_bpm) <= 5.0
        print(f"    {name:<13} n={int(msk.sum()):5d}  purity med {np.median(purity[msk]):.3f}  "
              f"broadband excess med {np.median(bb[msk]):6.1f}x  "
              f"own peak within 5 bpm of HR: {100 * agree.mean():.0f}%")
    print(f"    broadband veto (>{score['broadband_veto_x']:g}x background off-peak power) "
          f"rejected {int(moving.sum())} pixel(s)"
          + (f", {int((moving & far).sum())} of them far-field movers" if far is not None else ""))
    print("    purity is reported, not gated: as a gate it is perfectly specific but "
          "admits only a small minority of real contact pixels (see compute_spectral_quality).")


if __name__ == "__main__":
    sys.exit(main())
