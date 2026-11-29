#!/usr/bin/env python3
"""Real-time pressure guidance for the camera-PPG / capacitance monitor.

The pulsatile PPG amplitude is not monotonic in finger pressure: as the user
presses harder the amplitude first grows (better optical/mechanical coupling)
and then collapses once the pressure occludes the capillary bed. There is a
sweet spot in the middle. This module turns that into a live coach.

Two live signals drive it:

* ``pressure`` — a proxy read straight from the capacitance Δ map: the summed
  ``|Δ|`` over the pixels the finger actually lights up. It reacts instantly and
  needs no per-finger lock-in.
* ``amplitude`` — the peak-to-peak of the band-passed camera PPG over a short
  trailing window. It lags pressure by a couple of heart beats, which the
  controller accounts for.

``PressureGuide`` is a small online extremum-seeker. Timeline:

* ``0 → settle_s`` (default 10 s) — place the hand; no learning, no coaching.
* ``settle_s → coach_s`` (default 10–20 s) — slowly ramp contact force while the
  guide *observes* (learns pressure span + best amplitude). Still no coaching.
* ``≥ coach_s`` — coach from the observed history, then a sliding trend window.

It watches how amplitude moves as the user changes pressure (a local gradient),
tracks a robust recent "best" amplitude from steady samples in a sliding window
(so a motion spike during the observe phase cannot freeze the % scale), and
emits a single instruction each update: press harder, ease off, or hold. It
carries no matplotlib / device dependencies so it stays trivially testable; the
viewer feeds it numbers and renders the result.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- #
# Tunables
# --------------------------------------------------------------------------- #
PRESSURE_ACTIVE_DELTA = 5.0     # |Δ| (controller units) a pixel must exceed to count as contact
CONTACT_MIN_PRESSURE = 150.0    # summed |Δ| below this ≈ no real finger contact

SMOOTH_TAU_PRESSURE_S = 0.6     # EMA time-constant for the pressure proxy
SMOOTH_TAU_AMPLITUDE_S = 1.2    # EMA time-constant for the PPG amplitude
SETTLE_S = 10.0                 # 0..settle: place hand; landing transient ages out
OBSERVE_S = 10.0                # settle..settle+observe: slow force ramp; learn only
START_S = SETTLE_S              # alias: observation / learning begins (call-site compat)
COACH_S = SETTLE_S + OBSERVE_S  # coaching begins (default 20 s)
TREND_WINDOW_S = 14.0           # sliding window used to read the local gradient
MIN_TREND_SPAN_S = 6.0          # need at least this much time in the window to trust a slope
BEST_WINDOW_S = 30.0            # "best" amplitude is taken from this trailing window
BEST_PERCENTILE = 85.0          # robust peak (resists brief motion spikes better than max)
BEST_STEADY_S = 2.0             # pressure must be steady over this lookback to enter best pool
BEST_STEADY_MOVE_FRAC = 0.10    # |ΔP| / range above this ⇒ motion; skip for best tracking

HOLD_QUALITY = 0.65             # amplitude ≥ this fraction of best ⇒ "optimal, hold"
LOW_QUALITY = 0.50              # below this we are clearly off the sweet spot
CORR_MIN = 0.50                 # min |corr(pressure, amplitude)| to trust the gradient sign
PRESSURE_MOVE_FRAC = 0.12       # |slope|·window vs range: above ⇒ user is actively adjusting
PRESSURE_TOL_FRAC = 0.18        # dead-band around the best pressure (fraction of observed range)
RANGE_DECAY_HALF_LIFE_S = 40.0  # slow relaxation of the observed pressure min/max span
MIN_DWELL_S = 4.0               # keep an instruction on screen at least this long (anti-flap)


# --------------------------------------------------------------------------- #
# Signal helpers
# --------------------------------------------------------------------------- #
def estimate_pressure(grid: np.ndarray, active_delta: float = PRESSURE_ACTIVE_DELTA) -> float:
    """Finger-pressure proxy from a capacitance Δ frame.

    Sums ``|Δ|`` over pixels that clear ``active_delta`` so ambient sensor noise
    across the idle panel does not accumulate. Polarity-agnostic, so it works
    whether or not the delta map was inverted upstream.
    """
    if grid is None:
        return 0.0
    mag = np.abs(np.asarray(grid, dtype=np.float64))
    active = mag[mag > active_delta]
    return float(active.sum()) if active.size else 0.0


def robust_amplitude(ac: np.ndarray) -> float:
    """Peak-to-peak of a band-passed segment, using 5–95th pct to shrug off spikes."""
    if ac is None:
        return float("nan")
    arr = np.asarray(ac, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 4:
        return float("nan")
    lo, hi = np.percentile(arr, [5.0, 95.0])
    return float(hi - lo)


HRBAND_FS = 10.0            # uniform resample rate for the per-region FFT (Hz)
HRBAND_WINDOW_S = 8.0       # trailing window used to measure HR-band amplitude
HRBAND_MIN_SPAN_S = 4.0     # need at least this much span in the window to trust it


def hr_band_amplitude(
    times,
    values,
    f_hr: float,
    band_hz: float,
    *,
    fs: float = HRBAND_FS,
    window_s: float = HRBAND_WINDOW_S,
    min_span_s: float = HRBAND_MIN_SPAN_S,
) -> float:
    """Capacitance amplitude in the HR band ``f_hr ± band_hz`` for one region.

    This mirrors the per-pixel perfusion extractor in ``oneplus_perfusion_map``
    (linear-detrend → Hann window → coherent-gain-corrected single-sided
    spectrum → peak amplitude within the HR band), but collapsed to the region's
    1-D mean-signal history so it can drive the pressure coach per finger/palm.

    The heart-rate ``f_hr`` comes from the reference camera PPG, so every region
    is measured against the *same* cardiac frequency — a region whose HR-band
    amplitude climbs is genuinely coupling the pulse better, not just picking up
    a different rhythm. Returns ``nan`` until a usable window exists.
    """
    if not (math.isfinite(f_hr) and f_hr > 0.0):
        return float("nan")
    t = np.asarray(times, dtype=np.float64)
    x = np.asarray(values, dtype=np.float64)
    if t.size < 16 or x.size != t.size:
        return float("nan")

    t_end = float(t[-1])
    sel = t >= t_end - window_s
    t, x = t[sel], x[sel]
    if t.size < 16 or (float(t[-1]) - float(t[0])) < min_span_s:
        return float("nan")

    tu = np.arange(float(t[0]), float(t[-1]), 1.0 / fs)
    if tu.size < 16:
        return float("nan")
    xu = np.interp(tu, t, x)

    from scipy import signal

    n = tu.size
    win = signal.windows.hann(n)
    xw = signal.detrend(xu, type="linear") * win
    amp = 2.0 * np.abs(np.fft.rfft(xw)) / win.sum()
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    df_bin = fs / n
    band = np.abs(freqs - f_hr) <= max(band_hz, df_bin)
    if not band.any():
        return float("nan")
    return float(amp[band].max())


# --------------------------------------------------------------------------- #
# Controller
# --------------------------------------------------------------------------- #
# action → (banner symbol, banner text, colour)
ACTION_STYLE: dict[str, tuple[str, str, str]] = {
    "place": ("●", "PLACE HAND ON SCREEN · PRESS GENTLY", "#c62828"),
    "settle": ("…", "KEEP HAND IN PLACE · GET SETTLED", "#607d8b"),
    "observe": ("↑", "SLOWLY INCREASE CONTACT FORCE · MAPPING RESPONSE", "#1565c0"),
    "waiting": ("…", "HOLD STILL · READING PULSE", "#1565c0"),
    "explore": ("↑", "SLOWLY INCREASE TO FIND THE SWEET SPOT", "#1565c0"),
    "increase": ("↑", "PRESS A LITTLE HARDER", "#ef6c00"),
    "keep_increasing": ("↑", "GOOD — KEEP INCREASING", "#ef6c00"),
    "decrease": ("↓", "EASE OFF SLIGHTLY", "#ef6c00"),
    "keep_decreasing": ("↓", "GOOD — KEEP EASING OFF", "#ef6c00"),
    "adjust": ("↕", "ADJUST PRESSURE SLIGHTLY", "#ef6c00"),
    "hold": ("✓", "HOLD — OPTIMAL PRESSURE", "#2e7d32"),
}


@dataclass
class GuidanceState:
    action: str
    message: str
    color: str
    symbol: str
    detail: str
    quality: float            # amplitude / best amplitude, 0..1 (nan if amplitude unknown)
    pressure_norm: float      # current smoothed pressure within observed range, 0..1
    target_norm: float        # remembered best-amplitude pressure within range, 0..1 (nan if none)
    contact: bool


def _ema_alpha(dt: float, tau: float) -> float:
    if dt <= 0.0 or tau <= 0.0:
        return 1.0
    return 1.0 - math.exp(-dt / tau)


def _decay(dt: float, half_life: float) -> float:
    if dt <= 0.0 or half_life <= 0.0:
        return 1.0
    return 0.5 ** (dt / half_life)


class PressureGuide:
    """Online extremum-seeker that coaches the user toward peak PPG amplitude."""

    def __init__(
        self,
        *,
        start_s: float = START_S,
        coach_s: float | None = None,
        contact_min_pressure: float = CONTACT_MIN_PRESSURE,
        hold_quality: float = HOLD_QUALITY,
    ) -> None:
        # start_s = end of hand-placement / start of observe+learn phase.
        # coach_s = when reactive coaching begins (default: start_s + OBSERVE_S).
        self.start_s = start_s
        self.coach_s = float(coach_s) if coach_s is not None else start_s + OBSERVE_S
        if self.coach_s < self.start_s:
            self.coach_s = self.start_s
        self.contact_min_pressure = contact_min_pressure
        self.hold_quality = hold_quality

        self._last_t: float | None = None
        self._ema_pressure: float = 0.0
        self._ema_amplitude: float = float("nan")
        self._best_amplitude: float = 0.0
        self._best_pressure: float = float("nan")
        self._p_lo: float = float("inf")
        self._p_hi: float = float("-inf")
        self._history: deque[tuple[float, float, float]] = deque()  # (t, pressure, amplitude)
        # Steady (pressure, amplitude) samples used for the sliding "best" scale.
        self._best_pool: deque[tuple[float, float, float]] = deque()

        self._action = "place"
        self._action_since = 0.0
        self._state = GuidanceState(
            action="place",
            message=ACTION_STYLE["place"][1],
            color=ACTION_STYLE["place"][2],
            symbol=ACTION_STYLE["place"][0],
            detail="",
            quality=float("nan"),
            pressure_norm=0.0,
            target_norm=float("nan"),
            contact=False,
        )

    # -- public ----------------------------------------------------------- #
    @property
    def state(self) -> GuidanceState:
        return self._state

    def update(self, t: float, pressure: float, amplitude: float) -> GuidanceState:
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t

        # Smooth the raw inputs.
        a_p = _ema_alpha(dt, SMOOTH_TAU_PRESSURE_S)
        self._ema_pressure += a_p * (pressure - self._ema_pressure)

        has_amp = amplitude is not None and math.isfinite(amplitude)
        if has_amp:
            if math.isnan(self._ema_amplitude):
                self._ema_amplitude = amplitude
            else:
                a_a = _ema_alpha(dt, SMOOTH_TAU_AMPLITUDE_S)
                self._ema_amplitude += a_a * (amplitude - self._ema_amplitude)

        contact = self._ema_pressure >= self.contact_min_pressure

        # Phases:
        #   settling  (t < start_s)  — place hand; no learn, no coach
        #   observing (start_s..coach_s) — slow force ramp; learn, no coach
        #   coaching  (t ≥ coach_s)  — reactive guidance on a sliding window
        settling = t < self.start_s
        observing = (not settling) and (t < self.coach_s)
        learning = contact and not settling

        # Track observed pressure span (with slow relaxation so a one-off hard
        # press does not permanently squash the live scale).
        if learning:
            decay = _decay(dt, RANGE_DECAY_HALF_LIFE_S)
            if math.isfinite(self._p_lo) and math.isfinite(self._p_hi):
                mid = 0.5 * (self._p_lo + self._p_hi)
                self._p_lo = mid + (self._p_lo - mid) * decay
                self._p_hi = mid + (self._p_hi - mid) * decay
            self._p_lo = min(self._p_lo, self._ema_pressure)
            self._p_hi = max(self._p_hi, self._ema_pressure)

        # Sliding trend window: fill during observe, then slide once coaching.
        if learning and has_amp:
            self._history.append((t, self._ema_pressure, self._ema_amplitude))
        cutoff = t - TREND_WINDOW_S
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

        # "Best" amplitude is a robust peak over a trailing window of *steady*
        # samples — not a lifetime max. Motion spikes during 10–20 s (or later)
        # age out of BEST_WINDOW_S and never freeze the % scale.
        if learning and has_amp and self._pressure_is_steady(loose=observing):
            self._best_pool.append((t, self._ema_amplitude, self._ema_pressure))
        best_cutoff = t - BEST_WINDOW_S
        while self._best_pool and self._best_pool[0][0] < best_cutoff:
            self._best_pool.popleft()
        self._refresh_best()

        action, detail = self._decide(t, contact, settling, observing, has_amp)
        self._commit_action(t, action)

        quality = (
            self._ema_amplitude / self._best_amplitude
            if has_amp and self._best_amplitude > 0
            else float("nan")
        )
        symbol, message, color = ACTION_STYLE[self._action]
        self._state = GuidanceState(
            action=self._action,
            message=message,
            color=color,
            symbol=symbol,
            detail=detail,
            quality=float(np.clip(quality, 0.0, 1.2)) if math.isfinite(quality) else float("nan"),
            pressure_norm=self._norm(self._ema_pressure),
            target_norm=self._norm(self._best_pressure),
            contact=contact,
        )
        return self._state

    # -- internals -------------------------------------------------------- #
    def _norm(self, value: float) -> float:
        if not math.isfinite(value):
            return float("nan")
        span = self._p_hi - self._p_lo
        if not math.isfinite(span) or span <= 1e-9:
            return 0.5
        return float(np.clip((value - self._p_lo) / span, 0.0, 1.0))

    def _pressure_is_steady(self, *, loose: bool = False) -> bool:
        """True when recent pressure change is small vs the observed pressure range.

        Used to keep motion / force-ramp transients out of the "best amplitude"
        pool so a brief spike cannot dominate the quality percentage. ``loose``
        relaxes the gate during the observe ramp (slow intentional increase).
        """
        if len(self._history) < 4:
            return False
        t_end = self._history[-1][0]
        lookback = [
            (t, p) for t, p, _amp in self._history if t >= t_end - BEST_STEADY_S
        ]
        if len(lookback) < 3:
            return False
        span_range = self._p_hi - self._p_lo
        if not math.isfinite(span_range) or span_range <= 1e-6:
            # No usable range yet (early observe) — treat as steady enough to seed.
            return True
        pressures = [p for _t, p in lookback]
        move = max(pressures) - min(pressures)
        frac = BEST_STEADY_MOVE_FRAC * (2.5 if loose else 1.0)
        return move <= frac * span_range

    def _refresh_best(self) -> None:
        """Set best amplitude/pressure from the sliding steady-sample pool.

        Falls back to the trend-history window when not enough steady samples
        exist yet, still using a high percentile (never a raw max).
        """
        samples = list(self._best_pool)
        if len(samples) < 8:
            # (t, pressure, amplitude) → (t, amplitude, pressure)
            samples = [(t, amp, p) for t, p, amp in self._history]
        if len(samples) < 5:
            return
        amps = np.asarray([amp for _t, amp, _p in samples], dtype=np.float64)
        finite = np.isfinite(amps)
        if not finite.any():
            return
        target = float(np.nanpercentile(amps[finite], BEST_PERCENTILE))
        if not math.isfinite(target) or target <= 0.0:
            return
        # Pressure associated with the sample closest to that robust peak.
        best_p = samples[0][2]
        best_dist = abs(samples[0][1] - target)
        for _t, amp, pressure in samples:
            if not math.isfinite(amp):
                continue
            dist = abs(amp - target)
            if dist < best_dist:
                best_dist = dist
                best_p = pressure
        self._best_amplitude = target
        self._best_pressure = best_p

    def _window_trends(self) -> tuple[float | None, float | None, float]:
        """Return (pressure slope, pressure↔amplitude corr, time span) over the window."""
        if len(self._history) < 6:
            return None, None, 0.0
        arr = np.asarray(self._history, dtype=np.float64)
        ts, ps, amps = arr[:, 0], arr[:, 1], arr[:, 2]
        span = float(ts[-1] - ts[0])
        if span < MIN_TREND_SPAN_S:
            return None, None, span
        t0 = ts - ts[0]
        slope_p = float(np.polyfit(t0, ps, 1)[0])
        corr = None
        if ps.std() > 1e-6 and amps.std() > 1e-6:
            corr = float(np.corrcoef(ps, amps)[0, 1])
        return slope_p, corr, span

    def _decide(
        self,
        t: float,
        contact: bool,
        settling: bool,
        observing: bool,
        has_amp: bool,
    ) -> tuple[str, str]:
        remaining = max(0.0, self.coach_s - t)

        # Phase 1 (0..settle): place / settle only — no coaching.
        if settling:
            if not contact:
                return "place", f"coach starts in {remaining:.0f}s"
            return "settle", f"coach starts in {remaining:.0f}s"

        # Lost contact at any later phase.
        if not contact:
            return "place", f"coach starts in {remaining:.0f}s" if observing else ""

        # Phase 2 (settle..coach): slow force ramp while we observe. Learn only.
        if observing:
            return "observe", f"coach starts in {remaining:.0f}s"

        # Phase 3 (≥ coach_s): reactive coaching on the sliding trend window.
        if not has_amp or not math.isfinite(self._ema_amplitude):
            return "waiting", ""
        # Need a few settled samples before the "best" means anything; otherwise
        # the very first reading trivially equals best and reads as a false hold.
        if len(self._history) < 6:
            return "waiting", ""

        best = self._best_amplitude
        quality = self._ema_amplitude / best if best > 0 else 0.0
        detail = f"amplitude {quality * 100:4.0f}% of best"

        slope_p, corr, span = self._window_trends()
        span_range = self._p_hi - self._p_lo
        moving = (
            slope_p is not None
            and span_range > 1e-6
            and abs(slope_p) * TREND_WINDOW_S > PRESSURE_MOVE_FRAC * span_range
        )

        # Read the local gradient FIRST. While the user is climbing, the running
        # best equals the current amplitude, so quality≈1 is meaningless — a
        # positive gradient means "still climbing, keep going", not "hold".
        # corr>0: amplitude rises with pressure ⇒ press harder.
        # corr<0: amplitude rises as pressure drops ⇒ ease off.
        if corr is not None and abs(corr) >= CORR_MIN:
            if corr > 0:
                return ("keep_increasing" if (moving and slope_p > 0) else "increase"), detail
            return ("keep_decreasing" if (moving and slope_p < 0) else "decrease"), detail

        # Gradient unreadable (steady hand / flat top). Now the quality vs the
        # remembered best is meaningful: a high, flat amplitude is the sweet spot.
        if quality >= self.hold_quality:
            return "hold", detail

        # Below the best, hand steady → steer back toward the pressure that
        # produced the best amplitude, if we have seen a peak.
        if math.isfinite(self._best_pressure) and span_range > 1e-6:
            tol = PRESSURE_TOL_FRAC * span_range
            delta = self._ema_pressure - self._best_pressure
            if delta < -tol:
                return "increase", detail
            if delta > tol:
                return "decrease", detail
            # Sitting at the best-known pressure but amplitude has sagged (drift).
            if quality < LOW_QUALITY:
                return "adjust", detail
            return "hold", detail

        # No usable history yet → ask for a gentle sweep to map the curve.
        return "explore", detail

    def _commit_action(self, t: float, action: str) -> None:
        if action == self._action:
            return
        # Anti-flap: don't abandon a fresh instruction too quickly, but always
        # allow phase banners and "hold" / lost-contact to switch immediately.
        if (
            action not in ("place", "settle", "observe", "hold")
            and (t - self._action_since) < MIN_DWELL_S
        ):
            return
        self._action = action
        self._action_since = t


# A single finger/palm patch lights up far fewer cells than the whole hand, so
# its summed |Δ| pressure proxy sits well below the whole-hand contact floor.
REGION_CONTACT_MIN_PRESSURE = 40.0


class RegionPressureGuides:
    """One :class:`PressureGuide` per finger/palm region, keyed by region name.

    The whole-hand coach optimises a single global PPG amplitude; this instead
    runs the same extremum-seeker independently for every region, each driven by
    that region's own pressure proxy and its own HR-band amplitude (see
    :func:`hr_band_amplitude`). The user then gets a *per-finger* instruction —
    press this finger harder, ease that one off — toward the pressure that
    maximises each region's pulsatile capacitive coupling.
    """

    def __init__(
        self,
        *,
        start_s: float = START_S,
        coach_s: float | None = None,
        contact_min_pressure: float = REGION_CONTACT_MIN_PRESSURE,
        hold_quality: float = HOLD_QUALITY,
    ) -> None:
        self._kwargs = dict(
            start_s=start_s,
            coach_s=coach_s,
            contact_min_pressure=contact_min_pressure,
            hold_quality=hold_quality,
        )
        self._guides: dict[str, PressureGuide] = {}

    def update(
        self, name: str, t: float, pressure: float, amplitude: float
    ) -> GuidanceState:
        guide = self._guides.get(name)
        if guide is None:
            guide = PressureGuide(**self._kwargs)
            self._guides[name] = guide
        return guide.update(t, pressure, amplitude)

    def state(self, name: str) -> GuidanceState | None:
        guide = self._guides.get(name)
        return guide.state if guide is not None else None

    def names(self) -> list[str]:
        return list(self._guides)
