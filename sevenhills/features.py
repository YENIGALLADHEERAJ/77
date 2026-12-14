"""Leakage-safe district x issue-day panel.

Row (district d, issue day t) may only use:
  * observed weather for days <= t-1                (all `obs_*` features are shifted by one day)
  * static layers (susceptibility, terrain)
  * rainfall *forecast* for days t ... t+H-1        (`fut_*`), which is either
        - "perfect": observed future rainfall (training input and upper-bound evaluation only), or
        - "gfs":     the GFS forecast as issued (honest evaluation and operations).
Labels: y_H = 1 if BIPAD records >= 1 landslide incident in d during days t ... t+H-1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import config
from .districts import static_features
from .labels import daily_district_events, load_incidents

STATIC_COLS = ["area_km2", "sus_mean", "sus_p90", "sus_frac_high", "sus_frac_vhigh",
               "elev_mean", "elev_p10", "relief", "slope_mean", "slope_frac_30"]
CLIM_END_YEAR = min(config.TEST_YEARS) - 1  # climatology uses only years before the first test year


def _antecedent_index(rain: np.ndarray, k: float = 0.9) -> np.ndarray:
    """API_t = k * API_{t-1} + P_t  (computed on the already-shifted series)."""
    x = np.nan_to_num(rain, nan=0.0)
    return lfilter([1.0], [1.0, -k], x)


def obs_features(w: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Observed-weather features for one product. `w`: district, date, rain, sm_* columns."""
    out = []
    w = w.sort_values(["district", "date"])
    # climatology (pre-test years only) of 7-day rainfall per district and calendar month
    clim_src = w[w["date"].dt.year <= CLIM_END_YEAR].copy()
    clim_src["r7"] = clim_src.groupby("district")["rain"].transform(lambda s: s.rolling(7, min_periods=7).sum())
    clim = clim_src.groupby(["district", clim_src["date"].dt.month])["r7"].mean().rename("clim_r7")
    for name, g in w.groupby("district", sort=False):
        g = g.set_index("date").asfreq("D")
        r = g["rain"]
        f = pd.DataFrame(index=g.index)
        f[f"{prefix}_r1"] = r.shift(1)
        for k in (3, 7, 14, 30, 60, 90):
            f[f"{prefix}_r{k}"] = r.rolling(k, min_periods=k).sum().shift(1)
        f[f"{prefix}_rmax3"] = r.rolling(3, min_periods=3).max().shift(1)
        f[f"{prefix}_api"] = pd.Series(_antecedent_index(r.values), index=r.index).shift(1)
        # cumulative rain since the most recent 1 May (season accumulation), through t-1
        season_id = np.where(g.index.month >= 5, g.index.year, g.index.year - 1)
        f[f"{prefix}_season_cum"] = r.groupby(season_id).cumsum().shift(1)
        cl = clim.xs(name, level=0) if name in clim.index.get_level_values(0) else None
        if cl is not None:
            m = pd.Series(g.index.month, index=g.index).map(cl)
            f[f"{prefix}_r7_anom"] = f[f"{prefix}_r7"] / (m + 1.0)
        for sm in [c for c in g.columns if c.startswith("sm_")]:
            f[f"{prefix}_{sm}"] = g[sm].shift(1)
            f[f"{prefix}_{sm}_d7"] = g[sm].shift(1) - g[sm].shift(8)
        f["district"] = name
        out.append(f.rename_axis("date").reset_index())
    return pd.concat(out, ignore_index=True)


def future_rain(w: pd.DataFrame, horizons=config.HORIZONS, prefix: str = "perfect") -> pd.DataFrame:
    """Observed rainfall over the forecast window t ... t+H-1 ("perfect forecast")."""
    out = []
    for name, g in w.sort_values("date").groupby("district", sort=False):
        r = g.set_index("date")["rain"].asfreq("D")
        f = pd.DataFrame(index=r.index)
        for h in horizons:
            # window starting today: reverse rolling
            f[f"fut_rain_{h}"] = r[::-1].rolling(h, min_periods=h).sum()[::-1]
            f[f"fut_rmax_{h}"] = r[::-1].rolling(h, min_periods=h).max()[::-1]
        f["district"] = name
        out.append(f.rename_axis("date").reset_index())
    df = pd.concat(out, ignore_index=True)
    df["fut_source"] = prefix
    return df


def gfs_future_rain(gfs: pd.DataFrame, horizons=config.HORIZONS) -> pd.DataFrame:
    """As-issued GFS: for issue day t and window day t+j use lead (j+1)."""
    out = []
    for name, g in gfs.sort_values("date").groupby("district", sort=False):
        g = g.set_index("date").asfreq("D")
        f = pd.DataFrame(index=g.index)
        for h in horizons:
            parts = [g[f"fc_lead{j + 1}"].shift(-j) for j in range(h)]  # value valid on t+j, issued >= j+1 days before
            stacked = pd.concat(parts, axis=1)
            f[f"fut_rain_{h}"] = stacked.sum(axis=1, min_count=h)
            f[f"fut_rmax_{h}"] = stacked.max(axis=1)
        f["district"] = name
        out.append(f.rename_axis("date").reset_index())
    df = pd.concat(out, ignore_index=True)
    df["fut_source"] = "gfs"
    return df


def labels_panel(dates: pd.DatetimeIndex, districts: list[str], horizons=config.HORIZONS,
                 label_end=config.PANEL_END) -> pd.DataFrame:
    """District-day labels. Windows ending after `label_end` are NaN; the panel stops at PANEL_END so that
    2025-2026 stay sealed for the hold-out test (holdout.py passes a later end explicitly)."""
    ev = daily_district_events(load_incidents())
    idx = pd.MultiIndex.from_product([districts, dates], names=["district", "date"])
    base = ev.set_index(["district", "date"]).reindex(idx)
    base["event"] = base["n_incidents"].fillna(0).gt(0).astype(float)
    base["fatal_day"] = base["fatal"].fillna(False).astype(float)
    base["deaths"] = base["deaths"].fillna(0)
    out = base[["event", "fatal_day", "deaths"]].reset_index()
    label_end = pd.Timestamp(label_end)
    res = []
    for name, g in out.groupby("district", sort=False):
        g = g.set_index("date").sort_index()
        for h in horizons:
            fwd = lambda s: s[::-1].rolling(h, min_periods=h).max()[::-1]
            g[f"y_{h}"] = fwd(g["event"])
            g[f"yfatal_{h}"] = fwd(g["fatal_day"])
            # windows that run past the end of the label record are unknown, not negative
            g.loc[g.index > label_end - pd.Timedelta(days=h - 1), [f"y_{h}", f"yfatal_{h}"]] = np.nan
        res.append(g.reset_index())
    return pd.concat(res, ignore_index=True)


def build_panel(weather: dict[str, pd.DataFrame], start=config.PANEL_START, end="2026-11-30") -> pd.DataFrame:
    """Join observed features (all products), perfect-future rain (primary product), statics and labels."""
    primary = next(iter(weather))
    obs = None
    for prefix, w in weather.items():
        f = obs_features(w, prefix)
        obs = f if obs is None else obs.merge(f, on=["district", "date"], how="outer")
    fut = future_rain(weather[primary])
    from .districts import load_districts
    st = static_features()[["district"] + STATIC_COLS].merge(
        load_districts()[["district", "province"]], on="district", how="left")
    panel = obs.merge(fut, on=["district", "date"], how="left").merge(st, on="district", how="left")
    doy = panel["date"].dt.dayofyear
    panel["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    panel["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    panel = panel[(panel["date"] >= start) & (panel["date"] <= end)]
    lab_dates = pd.date_range(config.PANEL_START, config.PANEL_END, freq="D")
    labels = labels_panel(lab_dates, sorted(panel["district"].unique()))
    panel = panel.merge(labels, on=["district", "date"], how="left")
    panel["year"] = panel["date"].dt.year
    return panel.sort_values(["date", "district"]).reset_index(drop=True)


def feature_columns(panel: pd.DataFrame, horizon: int, with_forecast: bool = True,
                    products: tuple[str, ...] | None = None) -> list[str]:
    obs = [c for c in panel.columns
           if c.split("_")[0] in (products or config.PRODUCTS) and not c.startswith("fut_")]
    cols = obs + STATIC_COLS + ["doy_sin", "doy_cos"]
    if with_forecast:
        cols += [f"fut_rain_{horizon}", f"fut_rmax_{horizon}"]
    return [c for c in cols if c in panel.columns]


MONOTONE_PREFIXES = ("_r1", "_r3", "_r7", "_r14", "_r30", "_rmax3", "_api", "_r7_anom", "fut_rain", "fut_rmax")


def monotone_constraints(cols: list[str]) -> list[int]:
    """+1 for short/medium antecedent rain, root-zone wetness and forecast rain; 0 otherwise.

    Long windows (60/90-day) and seasonal accumulation are left unconstrained because their effect is
    confounded with season; surface wetness changes are unconstrained too.
    """
    out = []
    for c in cols:
        inc = c.startswith("fut_rain") or c.startswith("fut_rmax") or any(c.endswith(s) for s in MONOTONE_PREFIXES)
        inc = inc or c.endswith("sm_root") or c.endswith("sm_prof")
        out.append(1 if inc else 0)
    return out
