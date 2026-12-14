import numpy as np
import pandas as pd

from sevenhills.bipad_api import date_audit, incidents
from sevenhills.operational import apply_season


def _rec(i, title, on, district="Dhading", deaths=0):
    return {"id": i, "title": title, "incidentOn": on, "reportedOn": "2024-09-29T10:00:00+05:45",
            "wards": [{"title": "1", "municipality": {"title": "Netrawati Dabjong", "district": {"title": district}}}],
            "verified": True, "approved": True, "loss": {"peopleDeathCount": deaths, "peopleMissingCount": 0,
                                                         "peopleInjuredCount": 0},
            "point": {"type": "Point", "coordinates": [84.9, 27.8]}}


def test_api_dates_are_nepal_local_dates():
    # 00:00 at +05:45 is 18:15 UTC the previous day; the label must keep the local calendar date
    df = incidents([_rec(1, "Landslide at Jhyaplekhola", "2024-09-28T00:00:00+05:45", deaths=35)])
    assert df.loc[0, "date"] == pd.Timestamp("2024-09-28")
    assert df.loc[0, "deaths"] == 35 and df.loc[0, "district"] == "Dhading"


def test_district_names_are_canonical():
    df = incidents([_rec(1, "x", "2024-07-01T00:00:00+05:45", district="Kabhrepalanchok")])
    assert df.loc[0, "district"] == "Kavrepalanchok"


def test_date_audit_detects_a_one_day_shift():
    api = incidents([_rec(1, "A", "2024-09-28T00:00:00+05:45"), _rec(2, "B", "2024-07-02T00:00:00+05:45")])
    csv = pd.DataFrame({"Title": ["A", "B"], "district": ["Dhading", "Dhading"],
                        "date": pd.to_datetime(["2024-09-27", "2024-07-01"])})
    assert date_audit(api, csv)["offset"].tolist() == [-1, -1]


def test_season_layer_identity_and_shape():
    dates = pd.date_range("2024-01-01", periods=365, freq="D").values
    p = np.linspace(0.001, 0.5, 365)
    assert np.allclose(apply_season([0.0, 1.0, 0.0, 0.0], p, dates), p, atol=1e-9)
    two = apply_season([0.1, 0.9, 0.2, -0.1], np.column_stack([p, p]), dates)
    assert two.shape == (365, 2) and np.allclose(two[:, 0], two[:, 1])


def test_season_layer_only_moves_the_season_it_is_told_to():
    dates = pd.to_datetime(["2024-02-01", "2024-07-01"]).values
    q = apply_season([0.0, 1.0, np.log(2.0), 0.0], np.array([0.1, 0.1]), dates)
    assert np.isclose(q[0], 0.1)                     # dry season unchanged
    assert q[1] > 0.1                                # monsoon odds doubled
