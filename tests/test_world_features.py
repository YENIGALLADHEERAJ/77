"""Leakage tests for the global features: observed rain is final only through t-2."""
import numpy as np
import pandas as pd

from sevenhills.world.features import build_rows
from sevenhills.world.grid import cell_center, cell_id


def _setup(spike_idx=200, n=400):
    D = pd.date_range("2010-01-01", periods=n, freq="D")
    R = np.zeros((n, 2), dtype=np.float32)
    R[spike_idx, 0] = 500.0
    cells = np.array([1000, 1001])
    lat, lon = cell_center(cells)
    st = pd.DataFrame({"cell": cells, "lat": lat, "lon": lon, "sus_mean": 3.0, "sus_frac_prone": 0.5,
                       "sus_frac_high": 0.2, "sus_frac5": 0.1, "land_frac": 1.0, "continent": "Asia"})
    return D, R, cells, st, D[spike_idx]


def test_observed_rain_not_visible_before_t_plus_2():
    D, R, cells, st, spike = _setup()
    rows = pd.DataFrame({"cell": 1000, "date": D[100:300]})
    f = build_rows(R, D, cells, st, rows, horizons=(3,)).set_index("date")
    obs = [c for c in f.columns if c.startswith("r") and c[1:].isdigit()] + ["rmax3", "api"]
    assert (f.loc[:spike + pd.Timedelta(days=1), obs].abs() < 1).all().all(), "observed feature saw day t-1 or later"
    assert f.loc[spike + pd.Timedelta(days=2), "r1"] == 500.0


def test_forecast_window_is_t_minus_1_to_t_plus_h_minus_1():
    D, R, cells, st, spike = _setup()
    rows = pd.DataFrame({"cell": 1000, "date": D[100:300]})
    f = build_rows(R, D, cells, st, rows, horizons=(3,)).set_index("date")
    day = pd.Timedelta(days=1)
    assert f.loc[spike + day, "fut_rain_3"] == 500.0          # spike is day t-1 (nowcast)
    assert f.loc[spike - 2 * day, "fut_rain_3"] == 500.0      # spike is day t+2 = t+h-1
    assert f.loc[spike - 3 * day, "fut_rain_3"] == 0.0
    assert f.loc[spike + 2 * day, "fut_rain_3"] == 0.0


def test_cell_id_round_trip():
    lat, lon = np.array([27.7, -33.9, 64.1]), np.array([85.3, 151.2, -21.9])
    c = cell_id(lat, lon)
    clat, clon = cell_center(c)
    assert np.all(np.abs(clat - lat) <= 0.25) and np.all(np.abs(clon - lon) <= 0.25)
