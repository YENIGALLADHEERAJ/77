"""Regression test: the operational feature row for the issue day must exist and use only days before it."""
import numpy as np
import pandas as pd

from sevenhills.features import obs_features


def test_issue_day_row_exists_and_uses_previous_day():
    dates = pd.date_range("2026-11-01", "2026-12-13", freq="D")  # observations end the day before issue
    w = pd.DataFrame({"district": "X", "date": dates, "rain": np.arange(len(dates), dtype=float),
                      "sm_root": 0.5})
    issue = pd.Timestamp("2026-12-14")
    stub = pd.DataFrame({"district": ["X"], "date": [issue]})
    f = obs_features(pd.concat([w, stub], ignore_index=True), "power").set_index("date")
    assert issue in f.index
    assert f.loc[issue, "power_r1"] == w["rain"].iloc[-1]  # yesterday's rain
