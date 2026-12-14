"""Global landslide labels from the Unified Global Landslide Catalogue (UGLC, ESSD 2026; CC-BY-NC-4.0).

Kept: records with an exact date (start == end), 2006-2023, trigger rainfall or not recorded, location
accuracy within 25 km. Dropped: seismic, volcanic, anthropic, post-fire and deforestation triggers (a
rainfall model must not learn to "forecast" earthquakes), coarse locations and undated records.
Records are collapsed to cell-days, which also removes duplicates between merged source catalogues.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .grid import GLOBAL_RAW, WORLD, cell_id

UGLC = GLOBAL_RAW / "uglc" / "UGLC_point.csv"
EVENTS = WORLD / "events.parquet"
KEEP_TRIGGERS = {"rainfall (T)", "ND"}
MAX_ACCURACY_M = 25_000
YEARS = (2006, 2023)


def load_events(force: bool = False) -> pd.DataFrame:
    if EVENTS.exists() and not force:
        return pd.read_parquet(EVENTS)
    cols = ["WKT_GEOM", "OLD DATASET", "COUNTRY", "ACCURACY", "START DATE", "END DATE", "PHYSICAL FACTORS",
            "FATALITIES", "RECORD TYPE"]
    df = pd.read_csv(UGLC, sep="|", usecols=cols, low_memory=False, on_bad_lines="skip", encoding_errors="replace")
    s = pd.to_datetime(df["START DATE"], format="%Y/%m/%d", errors="coerce")
    e = pd.to_datetime(df["END DATE"], format="%Y/%m/%d", errors="coerce")
    acc = pd.to_numeric(df["ACCURACY"], errors="coerce")
    keep = ((s == e) & s.notna() & s.dt.year.between(*YEARS) & df["PHYSICAL FACTORS"].isin(KEEP_TRIGGERS)
            & ~(acc > MAX_ACCURACY_M))
    d = df[keep].copy()
    d["date"] = s[keep].values
    xy = d["WKT_GEOM"].str.extract(r"POINT\s*\(\s*([-\d.eE]+)\s+([-\d.eE]+)\s*\)").astype(float)
    d["lon"], d["lat"] = xy[0].values, xy[1].values
    d = d.dropna(subset=["lon", "lat"])
    d["cell"] = cell_id(d["lat"].values, d["lon"].values)
    fat = pd.to_numeric(d["FATALITIES"], errors="coerce")
    d["fatalities"] = fat.where(fat >= 0, 0).fillna(0)
    d = d.rename(columns={"OLD DATASET": "source", "COUNTRY": "country_reported", "PHYSICAL FACTORS": "trigger"})
    out = (d.groupby(["cell", "date"]).agg(n=("source", "size"), fatalities=("fatalities", "sum"),
                                           sources=("source", lambda x: "; ".join(sorted(set(x)))))
           .reset_index())
    out["fatal"] = out["fatalities"] > 0
    out.to_parquet(EVENTS)
    return out


def eligible_cell_years(events: pd.DataFrame, years, lookback: int = 3) -> pd.DataFrame:
    """A cell-year is 'monitored' if the cell had >= 1 report in the previous `lookback` years.

    Uses past labels only, so it can be applied to a test year without leakage. Negatives (no report)
    are only trusted inside monitored cell-years, which limits the damage of unreported landslides.
    """
    ev_years = events.assign(year=events["date"].dt.year)[["cell", "year"]].drop_duplicates()
    rows = []
    for Y in years:
        prev = ev_years[(ev_years["year"] >= Y - lookback) & (ev_years["year"] < Y)]["cell"].unique()
        rows.append(pd.DataFrame({"cell": prev, "year": Y}))
    return pd.concat(rows, ignore_index=True)


def label_rows(rows: pd.DataFrame, events: pd.DataFrame, horizons=(1, 3, 7)) -> pd.DataFrame:
    """y_h = 1 if any event in the cell during days t ... t+h-1; yfatal_h likewise for fatal events."""
    ev = events[["cell", "date", "fatal"]]
    out = rows.copy()
    key = pd.MultiIndex.from_frame(ev[["cell", "date"]])
    fatal_key = pd.MultiIndex.from_frame(ev.loc[ev["fatal"], ["cell", "date"]])
    for h in horizons:
        y = np.zeros(len(out), dtype=bool)
        yf = np.zeros(len(out), dtype=bool)
        for k in range(h):
            idx = pd.MultiIndex.from_arrays([out["cell"].values, (out["date"] + pd.Timedelta(days=k)).values])
            y |= idx.isin(key)
            yf |= idx.isin(fatal_key)
        out[f"y_{h}"] = y.astype(np.float32)
        out[f"yfatal_{h}"] = yf.astype(np.float32)
    return out
