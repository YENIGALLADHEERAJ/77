"""Track 2: precursor monitoring of slopes / ice masses that move before they fail.

Input is a displacement time series for one monitored target (from InSAR, e.g. LiCSBAS / MintPy,
or from optical offset tracking, see `offset_tracking`). The module answers, with uncertainty:
  1. Is the target moving?            (robust velocity vs measurement noise)
  2. Is it accelerating?              (velocity trend test)
  3. If so, when might it fail?       (Fukuzono inverse-velocity method, bootstrap window)
and 4. how far downstream could it reach (empirical runout, a lower bound).

Honest limits (Intrieri et al. 2019; Carla et al. 2017):
  * Many rainfall-triggered landslides show no detectable precursor at satellite revisit times.
  * Inverse-velocity forecasts are only meaningful once acceleration is clear. Early on, the window is
    wide or undefined. We return no failure time rather than a misleading one.
  * Sentinel-1 6-12 day revisit and phase ambiguity cap the measurable velocity (~ lambda/4 per revisit).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

SENTINEL1_LAMBDA_MM = 55.5
# Widening factor for the bootstrap failure window, fitted on calibration seeds by
# scripts/precursor_coverage.py (k = 2.0 -> held-out 80%-window coverage 65% / 89% / 86% at 50 / 70 / 90%
# of the accelerating phase). Early windows remain over-confident; re-fit on real failure catalogues.
WINDOW_INFLATION = 2.0


@dataclass
class PrecursorResult:
    status: str                      # stable | moving | accelerating | accelerating_failure_window
    velocity_mm_day: float
    velocity_se: float
    accel_p_value: float
    failure_time_median: pd.Timestamp | None = None
    failure_window: tuple | None = None   # (p10, p90)
    notes: list = field(default_factory=list)


def max_measurable_velocity(revisit_days: float, wavelength_mm: float = SENTINEL1_LAMBDA_MM) -> float:
    """InSAR phase-ambiguity limit on line-of-sight velocity (mm/day): lambda/4 per revisit."""
    return wavelength_mm / 4.0 / revisit_days


def _wls(x, y, w):
    """Weighted least-squares line: returns slope, intercept, weighted R^2."""
    w = w / w.sum()
    xm, ym = (w * x).sum(), (w * y).sum()
    sxx = (w * (x - xm) ** 2).sum()
    if sxx <= 0:
        return 0.0, ym, 0.0
    slope = (w * (x - xm) * (y - ym)).sum() / sxx
    intercept = ym - slope * xm
    ss_res = (w * (y - intercept - slope * x) ** 2).sum()
    ss_tot = (w * (y - ym) ** 2).sum()
    return float(slope), float(intercept), float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def _rolling_velocity(t_days: np.ndarray, d: np.ndarray, window: int):
    v, se, tc = [], [], []
    for i in range(window, len(t_days) + 1):
        tt, dd = t_days[i - window:i], d[i - window:i]
        r = stats.linregress(tt, dd)
        v.append(r.slope); se.append(r.stderr); tc.append(tt.mean())
    return np.array(tc), np.array(v), np.array(se)


def analyse(dates, displacement_mm, noise_mm: float = 3.0, window: int = 5,
            min_accel_points: int = 5, n_boot: int = 500, seed: int = 0,
            source: str = "insar", revisit_days: float | None = None) -> PrecursorResult:
    """source='insar' adds the phase-ambiguity check; 'offset' (pixel / optical offset tracking) does not."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    d = np.asarray(displacement_mm, float)
    t = (dates - dates.iloc[0]).dt.total_seconds().values / 86400.0
    whole = stats.linregress(t, d)
    notes = []
    if source == "insar" and len(t) > 1:
        rv = revisit_days or float(np.median(np.diff(t)))
        vmax = max_measurable_velocity(rv)
        step_v = np.abs(np.diff(d)) / np.diff(t)
        if np.any(step_v > vmax):
            notes.append(f"velocity exceeds InSAR phase-ambiguity limit ({vmax:.1f} mm/day at {rv:.0f}-day revisit): "
                         "unwrapping is unreliable, switch to offset tracking")
    # 1. moving? - total displacement must exceed 3x noise and the trend must be significant
    moving = abs(d[-1] - d[0]) > 3 * noise_mm and whole.pvalue < 0.01
    if len(t) < window + 3:
        return PrecursorResult("insufficient_data", whole.slope, whole.stderr, np.nan, notes=["too few acquisitions"])
    tc, v, se = _rolling_velocity(t, d, window)
    # 2. accelerating? - is the velocity series trending upward (Kendall tau, one-sided)
    tau, p_two = stats.kendalltau(tc, v)
    p_acc = p_two / 2 if tau > 0 else 1 - p_two / 2
    recent_v = v[-1]
    if not moving:
        return PrecursorResult("stable", whole.slope, whole.stderr, p_acc, notes=notes)
    if p_acc > 0.01 or recent_v <= 0:
        return PrecursorResult("moving", whole.slope, whole.stderr, p_acc, notes=notes)
    # 3. inverse velocity on the accelerating tail: after the last time velocity was indistinguishable
    #    from zero (v <= 2 standard errors), so 1/v is well defined and the phase is clearly tertiary
    calm = np.nonzero(v <= 2 * np.maximum(se, 1e-9))[0]
    start = int(calm[-1]) + 1 if len(calm) else 0
    tail_t, tail_v = tc[start:], v[start:]
    if len(tail_t) < min_accel_points:
        notes.append("acceleration detected but tail too short for inverse-velocity fit")
        return PrecursorResult("accelerating", recent_v, se[-1], p_acc, notes=notes)
    inv = 1.0 / tail_v
    # var(1/v) ~ se^2 / v^4, so weight each point by v^4 / se^2 (weighted least squares)
    wts = tail_v ** 4 / np.maximum(se[start:], 1e-6) ** 2
    slope, intercept, r2 = _wls(tail_t, inv, wts)
    if slope >= 0 or r2 < 0.6:
        notes.append(f"inverse-velocity trend not convergent (weighted R2={r2:.2f}); no failure time issued")
        return PrecursorResult("accelerating", recent_v, se[-1], p_acc, notes=notes)
    # moving-block bootstrap of the weighted 1/v line: rolling velocities overlap by `window`
    # acquisitions, so neighbouring points are correlated and must be resampled together
    rng = np.random.default_rng(seed)
    n_tail, blk = len(tail_t), min(window, len(tail_t))
    starts = np.arange(n_tail - blk + 1)
    tf = []
    for _ in range(n_boot):
        k = np.concatenate([np.arange(s, s + blk) for s in rng.choice(starts, int(np.ceil(n_tail / blk)))])[:n_tail]
        if len(np.unique(k)) < 3:
            continue
        sb, ib, _ = _wls(tail_t[k], inv[k], wts[k])
        if sb < 0:
            tf.append(-ib / sb)
    tf = np.array(tf)
    tf = tf[tf > t[-1] - 1]  # a failure time already in the past is not a forecast
    if len(tf) < n_boot * 0.5:
        notes.append("failure-time bootstrap unstable; no window issued")
        return PrecursorResult("accelerating", recent_v, se[-1], p_acc, notes=notes)
    base = dates.iloc[0]
    q10, q50, q90 = np.percentile(tf, [10, 50, 90])
    # widen the raw bootstrap window by a factor calibrated on held-out synthetic slopes
    # (scripts/precursor_coverage.py); the raw bootstrap alone under-covers, especially early on
    q10, q90 = q50 - WINDOW_INFLATION * (q50 - q10), q50 + WINDOW_INFLATION * (q90 - q50)
    to_ts = lambda x: base + pd.Timedelta(days=float(x))
    notes.append(f"inverse-velocity weighted R2={r2:.2f} on {len(tail_t)} points")
    return PrecursorResult("accelerating_failure_window", recent_v, se[-1], p_acc,
                           failure_time_median=to_ts(q50), failure_window=(to_ts(q10), to_ts(q90)), notes=notes)


# ------------------------------------------------------------------------- runout reach
def scheidegger_runout_m(volume_m3: float, drop_m: float) -> float:
    """Horizontal runout from the Scheidegger (1973) volume - mobility relation.

    log10(H/L) = -0.15666 log10(V) + 0.62419. This is a *lower bound* for ice-rich avalanches that
    transform into debris flows or floods (the 2026 Langtang flow ran far beyond any such estimate).
    Use a hydrodynamic model (e.g. r.avaflow) for planning.
    """
    hl = 10 ** (-0.15666 * np.log10(volume_m3) + 0.62419)
    return drop_m / hl


def exposed_settlements(settlements: pd.DataFrame, runout_m: float, safety_factor: float = 3.0) -> pd.DataFrame:
    """settlements: name, flow_distance_m (distance along the drainage path from the source)."""
    s = settlements.copy()
    s["within_runout"] = s["flow_distance_m"] <= runout_m
    s["within_precaution_zone"] = s["flow_distance_m"] <= runout_m * safety_factor
    return s.sort_values("flow_distance_m")


# ------------------------------------------------------------------------- optical offset tracking
def offset_tracking(a: np.ndarray, b: np.ndarray, win: int = 32, step: int = 16):
    """Sub-pixel displacement field between two co-registered images (normalised phase correlation).

    Returns (rows, cols, dy, dx, snr). Precision is roughly 1/10 - 1/20 pixel in good conditions
    (1 m for Sentinel-2 10 m bands), so only motions of metres are measurable between two dates.
    """
    from numpy.fft import fft2, ifft2
    rows, cols, dys, dxs, snrs = [], [], [], [], []
    H, W = a.shape
    han = np.outer(np.hanning(win), np.hanning(win))
    for r in range(0, H - win + 1, step):
        for c in range(0, W - win + 1, step):
            pa = (a[r:r + win, c:c + win] - a[r:r + win, c:c + win].mean()) * han
            pb = (b[r:r + win, c:c + win] - b[r:r + win, c:c + win].mean()) * han
            R = fft2(pb) * np.conj(fft2(pa))
            R /= np.abs(R) + 1e-12
            cc = np.abs(ifft2(R))
            pk = np.unravel_index(np.argmax(cc), cc.shape)
            snr = cc[pk] / (cc.mean() + 1e-12)
            # parabolic sub-pixel refinement on each axis
            def sub(arr, i):
                m1, z, p1 = arr[(i - 1) % len(arr)], arr[i], arr[(i + 1) % len(arr)]
                den = m1 - 2 * z + p1
                return 0.0 if den == 0 else 0.5 * (m1 - p1) / den
            dy = pk[0] + sub(cc[:, pk[1]], pk[0])
            dx = pk[1] + sub(cc[pk[0], :], pk[1])
            dy = dy - win if dy > win / 2 else dy
            dx = dx - win if dx > win / 2 else dx
            rows.append(r + win // 2); cols.append(c + win // 2)
            dys.append(dy); dxs.append(dx); snrs.append(snr)
    return tuple(map(np.array, (rows, cols, dys, dxs, snrs)))
