"""Leakage tests: the information set at issue day t must never include data from day t or later
(except the explicitly-labelled forecast-window rainfall `fut_*`)."""
import numpy as np
import pandas as pd
import pytest

from sevenhills.features import future_rain, gfs_future_rain, obs_features


def _weather(n=200, spike_day=150):
    dates = pd.date_range("2018-01-01", periods=n, freq="D")
    rain = np.zeros(n)
    rain[spike_day] = 1000.0  # a single unmistakable spike
    return pd.DataFrame({"district": "X", "date": dates, "rain": rain,
                         "sm_root": np.linspace(0.2, 0.4, n)}), dates[spike_day]


def test_observed_features_never_see_issue_day_or_future():
    w, spike = _weather()
    f = obs_features(w, "power").set_index("date")
    obs_cols = [c for c in f.columns if c.startswith("power_") and not c.endswith("_anom")]
    # on the spike day itself and before, no observed feature may contain the spike
    before = f.loc[:spike, obs_cols]
    assert (before.fillna(0).abs() < 1000).all().all(), "observed feature leaked same-day / future rain"
    # the day after, the 1-day feature must see it
    assert f.loc[spike + pd.Timedelta(days=1), "power_r1"] == 1000.0


def test_future_window_is_exactly_t_to_t_plus_h_minus_1():
    w, spike = _weather()
    f = future_rain(w, horizons=(3,)).set_index("date")
    assert f.loc[spike, "fut_rain_3"] == 1000.0
    assert f.loc[spike - pd.Timedelta(days=2), "fut_rain_3"] == 1000.0
    assert f.loc[spike - pd.Timedelta(days=3), "fut_rain_3"] == 0.0
    assert f.loc[spike + pd.Timedelta(days=1), "fut_rain_3"] == 0.0


def test_gfs_uses_lead_j_plus_1_for_window_day_j():
    dates = pd.date_range("2024-07-01", periods=20, freq="D")
    g = pd.DataFrame({"district": "X", "date": dates})
    for k in range(1, 8):
        g[f"fc_lead{k}"] = float(k)  # value encodes the lead used
    f = gfs_future_rain(g, horizons=(3,)).set_index("date")
    # window of 3 days must sum lead1 (day t) + lead2 (t+1) + lead3 (t+2) = 6
    assert f["fut_rain_3"].dropna().eq(6.0).all()


def test_purge_gap_in_split():
    from sevenhills import config
    from sevenhills.validation import split
    dates = pd.date_range("2017-01-01", "2019-12-31", freq="D")
    p = pd.DataFrame({"date": dates, "year": dates.year, "y_3": 0.0})
    tr, te = split(p, 2019, 3)
    assert tr["date"].max() < pd.Timestamp("2019-01-01") - pd.Timedelta(days=config.PURGE_DAYS - 1)
    assert te["date"].min() >= pd.Timestamp("2019-01-01")
    assert set(te["year"]) == {2019}
