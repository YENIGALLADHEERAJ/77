"""The frozen (saved-as-text) ensemble used by the daily job must reproduce the in-memory model exactly."""
import json

import numpy as np
import pandas as pd

from sevenhills.alerts import Thresholds, fail_safe
from sevenhills.config import ModelConfig
from sevenhills.models import SevenHillsEnsemble
from sevenhills.operational import FrozenEnsemble, freeze


def _toy(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"power_r3": rng.gamma(1.0, 20, n), "power_sm_root": rng.uniform(0.3, 0.9, n),
                       "sus_mean": rng.uniform(0.3, 0.9, n)})
    logit = -5 + 0.04 * df["power_r3"] + 3 * df["power_sm_root"] + 2 * df["sus_mean"]
    df["y_3"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    df["year"] = np.repeat(np.arange(2016, 2022), n // 6)
    df["district"] = "Toy"
    df["date"] = pd.to_datetime(df["year"].astype(str) + "-07-01")
    return df


def test_frozen_matches_in_memory():
    df = _toy()
    cols = ["power_r3", "power_sm_root", "sus_mean"]
    m = SevenHillsEnsemble(cols, ModelConfig(n_bags=3, n_estimators=50)).fit(df, "y_3")
    spec = json.loads(json.dumps(freeze(m, Thresholds(0.1, 0.2, 0.5))))
    f = FrozenEnsemble(spec)
    p1, lo1, hi1 = m.predict_interval(df)
    p2, lo2, hi2 = f.predict_interval(df)
    assert np.allclose(p1, p2, atol=1e-9) and np.allclose(lo1, lo2, atol=1e-9) and np.allclose(hi1, hi2, atol=1e-9)
    assert np.allclose(m.contributions(df).values, f.contributions(df).values, atol=1e-9)


def test_monotone_in_rain():
    df = _toy(seed=1)
    cols = ["power_r3", "power_sm_root", "sus_mean"]
    m = SevenHillsEnsemble(cols, ModelConfig(n_bags=2, n_estimators=80)).fit(df, "y_3")
    grid = pd.DataFrame({"power_r3": np.linspace(0, 200, 50), "power_sm_root": 0.6, "sus_mean": 0.6})
    p = m.predict(grid)
    assert np.all(np.diff(p) >= -1e-12), "probability must not fall as antecedent rain rises"


def test_fail_safe_never_reports_low_risk_without_inputs():
    p, msg = fail_safe(0.01, inputs_ok=False)
    assert p is None and "NO DATA" in msg
