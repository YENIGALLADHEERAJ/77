import numpy as np
import pandas as pd
import pytest

from sevenhills.world import gefs
from sevenhills.world.grid import cell_center, cell_id

REFORECAST_IDX = """1:0:d=2016010100:APCP:surface:0-3 hour acc fcst:ENS=low-res ctl
2:231808:d=2016010100:APCP:surface:0-6 hour acc fcst:ENS=low-res ctl
3:545762:d=2016010100:APCP:surface:6-9 hour acc fcst:ENS=low-res ctl
4:957318:d=2016010100:APCP:surface:6-12 hour acc fcst:ENS=low-res ctl
5:1219555:d=2016010100:APCP:surface:90-96 hour acc fcst:ENS=low-res ctl
6:1643461:d=2016010100:APCP:surface:96-102 hour acc fcst:ENS=low-res ctl
"""

OPERATIONAL_IDX = """14:6286899:d=2021061500:TMP:2 m above ground:24 hour fcst:ENS=low-res ctl
15:6586899:d=2021061500:APCP:surface:18-24 hour acc fcst:ENS=low-res ctl
16:6900000:d=2021061500:CSNOW:surface:18-24 hour ave fcst:ENS=low-res ctl
"""


def test_buckets_reforecast_keeps_6h_buckets_to_day_4():
    b = gefs.buckets(REFORECAST_IDX)
    assert [x[0] for x in b] == [6, 12, 96]                         # 3-hour and >96 h messages skipped
    assert b[0] == (6, 231808, 545761)                              # byte range ends before the next message


def test_buckets_operational_one_per_file():
    assert gefs.buckets(OPERATIONAL_IDX, lead=24) == [(24, 6586899, 6899999)]
    assert gefs.buckets(OPERATIONAL_IDX, lead=18) == []


def test_bucket_last_message_open_range():
    b = gefs.buckets("1:0:d=x:APCP:surface:0-6 hour acc fcst:\n")
    assert b == [(6, 0, None)]


def _field(fn):
    lat = 90 - 0.25 * np.arange(gefs.NJ)
    lon = 0.25 * np.arange(gefs.NI)
    return fn(lat[:, None], lon[None, :]).astype(np.float32) * np.ones((gefs.NJ, gefs.NI), np.float32)


@pytest.mark.parametrize("lat,lon", [(27.7, 85.3), (-33.1, -70.6), (0.1, -0.2), (60.2, 179.9), (-10.0, -179.9)])
def test_stencil_is_area_mean_of_the_cell(lat, lon):
    cid = np.array([cell_id(lat, lon)])
    clat, clon = cell_center(cid)
    st = gefs.Stencil(cid)
    # a field linear in latitude averages to the cell-centre latitude
    assert st(_field(lambda la, lo: la))[0] == pytest.approx(clat[0], abs=1e-4)
    # a constant field is preserved (weights sum to one), including across the dateline / Greenwich
    assert st(_field(lambda la, lo: la * 0 + 7.0))[0] == pytest.approx(7.0)
    # longitude: the centre column holds the cell-centre longitude
    lon_field = _field(lambda la, lo: ((lo + 180) % 360) - 180)
    assert lon_field[st.rows[0, 1, 0], st.cols[0, 0, 1]] == pytest.approx(clon[0])


def test_stencil_wraps_columns():
    st = gefs.Stencil(np.array([cell_id(0.1, -0.2)]))               # centre 359.75E: neighbours 359.5, 359.75, 0.0
    assert list(st.cols[0, 0]) == [1438, 1439, 0]


def test_attach_uses_the_run_of_the_previous_day_and_never_fills_gaps():
    ids = np.array([10, 20])
    inits = pd.date_range("2016-07-01", periods=3, freq="D")
    tot = np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, np.nan]], np.float32)     # 07-03 run missing
    mx = tot / 2
    rows = pd.DataFrame({"cell": [10, 20, 10, 10], "date": pd.to_datetime(["2016-07-02", "2016-07-03", "2016-07-04", "2016-07-01"])})
    out = gefs.attach(rows, 3, (tot, mx, inits, ids))
    v = out["fut_rain_3"].values
    assert v[0] == 1.0 and v[1] == 4.0                               # issue t <- init t-1
    assert np.isnan(v[2]) and np.isnan(v[3])                         # missing run, and no run before the archive
    assert out["fut_rmax_3"].values[1] == 2.0


def test_attach_refuses_other_horizons():
    with pytest.raises(ValueError):
        gefs.attach(pd.DataFrame({"cell": [1], "date": [pd.Timestamp("2016-01-01")]}), 7, None)


def test_sources_cover_reforecast_and_operational_only():
    assert len(gefs.sources(pd.Timestamp("2016-07-01"))) == 1
    assert len(gefs.sources(pd.Timestamp("2021-07-01"))) == 16
    assert gefs.sources(pd.Timestamp("2020-05-01")) == []           # gap between the two archives
