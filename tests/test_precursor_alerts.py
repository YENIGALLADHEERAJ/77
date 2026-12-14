import numpy as np
import pandas as pd

from sevenhills.alerts import Thresholds, apply_hysteresis, choose_thresholds
from sevenhills.metrics import contingency
from sevenhills.precursor import analyse, max_measurable_velocity, offset_tracking, scheidegger_runout_m


def _hyperbolic(tf_day=200.0, n=30, revisit=6, noise=1.0, seed=1):
    """Saito / Fukuzono-type acceleration: v = A / (tf - t)  ->  d = -A ln(tf - t)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * revisit
    d = -500 * np.log((tf_day - t) / tf_day) + rng.normal(0, noise, n)
    return pd.date_range("2026-01-01", periods=n, freq=f"{revisit}D"), d


def test_stable_target_gives_no_alarm():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-01-01", periods=30, freq="6D")
    r = analyse(dates, rng.normal(0, 2, 30), noise_mm=3)
    assert r.status == "stable"


def test_steady_creep_is_moving_not_accelerating():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-01-01", periods=30, freq="6D")
    d = 0.5 * np.arange(30) * 6 + rng.normal(0, 1.5, 30)
    r = analyse(dates, d, noise_mm=3)
    assert r.status == "moving"


def test_accelerating_slope_failure_window_brackets_truth():
    dates, d = _hyperbolic(tf_day=200.0)
    r = analyse(dates, d, noise_mm=1)
    assert r.status == "accelerating_failure_window", r.notes
    truth = dates[0] + pd.Timedelta(days=200)
    lo, hi = r.failure_window
    assert lo - pd.Timedelta(days=25) <= truth <= hi + pd.Timedelta(days=25)


def test_phase_ambiguity_limit():
    assert abs(max_measurable_velocity(6) - 55.5 / 4 / 6) < 1e-9


def test_runout_increases_with_volume():
    assert scheidegger_runout_m(1e7, 1000) > scheidegger_runout_m(1e5, 1000)


def test_offset_tracking_recovers_known_shift():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(140, 140))
    from scipy.ndimage import gaussian_filter, shift
    a = gaussian_filter(base, 1.5)
    b = shift(a, (1.4, -2.3), order=3, mode="wrap")
    _, _, dy, dx, snr = offset_tracking(a, b, win=32, step=32)
    assert abs(np.median(dy) - 1.4) < 0.25 and abs(np.median(dx) + 2.3) < 0.25


def test_thresholds_are_ordered_and_hysteresis_holds():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 20, 5000)
    y = rng.random(5000) < p
    th = choose_thresholds(y, p)
    assert th.watch <= th.warning < th.emergency, "Emergency must be a distinct level above Warning"
    # a very skilful hold-out (precision >= 0.5 already at Warning) must not collapse the levels either
    y2 = rng.random(5000) < np.where(p > 0.1, 0.9, 0.01)
    th2 = choose_thresholds(y2, p)
    assert th2.warning < th2.emergency
    lv = apply_hysteresis(pd.Series([0, 2, 0, 0, 0, 1, 3, 1, 1]))
    assert list(lv) == [0, 2, 2, 0, 0, 1, 3, 3, 1]


def test_contingency():
    c = contingency([1, 1, 0, 0], [1, 0, 1, 0])
    assert c["POD"] == 0.5 and c["FAR"] == 0.5 and abs(c["CSI"] - 1 / 3) < 1e-9
