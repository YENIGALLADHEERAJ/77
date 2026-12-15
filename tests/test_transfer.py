"""Leakage invariants for the leave-country-out transfer test (sevenhills/world/transfer_test.py)."""
import numpy as np
import pandas as pd

from sevenhills.world import features as wf
from sevenhills.world import transfer_test as tt


def _frame(seed=0):
    """Two countries, 6 cells, daily rows 2009-2018, with a few positives."""
    rng = np.random.default_rng(seed)
    parts = []
    for iso, cells in (("AAA", [1, 2, 3]), ("BBB", [4, 5, 6])):
        for c in cells:
            d = pd.date_range("2009-01-01", "2018-12-31", freq="D")
            parts.append(pd.DataFrame({"cell": c, "date": d, "iso3": iso, "continent": "X",
                                       tt.Y: (rng.random(len(d)) < 0.02).astype(np.float32)}))
    df = pd.concat(parts, ignore_index=True)
    df["year"] = df["date"].dt.year
    return df


def test_pooled_frame_excludes_target_and_late_years():
    df = _frame()
    tr = tt.pooled_frame(df, "AAA", np.random.default_rng(1))
    assert set(tr["iso3"]) == {"BBB"}
    assert tr["date"].max() < tt.CUT
    assert tr["year"].max() <= tt.ADAPT_YEARS[1]


def test_adaptation_frame_only_selected_cells_and_before_cut():
    df = _frame()
    tr = tt.adaptation_frame(df, "AAA", [1, 3], np.random.default_rng(2))
    assert set(tr["cell"]) <= {1, 3}
    assert set(tr["iso3"]) == {"AAA"}
    assert tr["date"].max() < tt.CUT


def test_test_frame_is_target_and_test_years_only():
    df = _frame()
    te = tt.test_frame(df, "AAA")
    assert set(te["iso3"]) == {"AAA"}
    assert set(te["year"]) == set(tt.TEST_YEARS)


def test_training_and_test_rows_are_disjoint_in_time():
    df = _frame()
    tr = tt.pooled_frame(df, "AAA", np.random.default_rng(3))
    ad = tt.adaptation_frame(df, "AAA", [1, 2], np.random.default_rng(4))
    te = tt.test_frame(df, "AAA")
    assert max(tr["date"].max(), ad["date"].max()) + pd.Timedelta(days=tt.PURGE_DAYS) <= te["date"].min() + pd.Timedelta(days=1)


def test_draw_cells_holds_at_least_n_events_and_skips_when_zero():
    ev = pd.DataFrame({"cell": [1] * 5 + [2] * 5 + [3] * 5, "date": pd.date_range("2010-01-01", periods=15)})
    cells, held = tt.draw_cells(ev, 7, np.random.default_rng(5))
    assert held >= 7 and len(cells) == 2
    assert tt.draw_cells(ev, 0, np.random.default_rng(5)) == ([], 0)


def test_rain_climatology_ignores_rain_after_2012(monkeypatch):
    """Clarification 1: with CLIM_YEARS = (2006, 2012), later rain cannot change the climatology."""
    monkeypatch.setattr(wf, "CLIM_YEARS", tt.CLIM_YEARS_2012)
    D = pd.date_range("2006-01-01", "2018-12-31", freq="D")
    R = np.random.default_rng(6).random((len(D), 4)) * 10
    a = wf._climatology(R, D)
    R2 = R.copy()
    R2[D.year >= 2013] += 1000.0
    assert np.allclose(a, wf._climatology(R2, D))


def test_isotonic_recalibration_keeps_ranking_information():
    class P:
        def predict(self, d):
            return d["p"].values
    tr = pd.DataFrame({"p": np.linspace(0.01, 0.9, 400), tt.Y: (np.linspace(0, 1, 400) > 0.8).astype(float), "w": 1.0})
    f = tt.recalibrate(P(), tr)
    out = f(np.linspace(0.01, 0.9, 50))
    assert (np.diff(out) >= 0).all() and len(np.unique(out)) == len(out)
