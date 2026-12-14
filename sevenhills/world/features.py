"""Leakage-safe features for the global grid, vectorised over cells x days.

For an issue on day t (index into the daily rain matrix):
  * observed antecedent rain uses days <= t-2 only (CPC's country-dependent day can end on the
    morning of the next calendar day, so day t-1 is not final at issue time);
  * the forecast window covers days t-1 ... t+H-1 (day t-1 is "nowcast"; in operations it comes
    from the GFS analysis, in training from observed rain = perfect prog);
  * climatology uses CLIM_YEARS only, which precede every test year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

CLIM_YEARS = (2006, 2015)
WINDOWS = (1, 3, 7, 14, 30, 60, 90)
STATIC = ["sus_mean", "sus_frac_prone", "sus_frac_high", "sus_frac5", "land_frac", "abs_lat"]


def _climatology(R: np.ndarray, D: pd.DatetimeIndex) -> np.ndarray:
    """Smoothed daily climatological rain per cell and day-of-year (366 x cells), CLIM_YEARS only."""
    m = (D.year >= CLIM_YEARS[0]) & (D.year <= CLIM_YEARS[1])
    doy = D[m].dayofyear.values - 1
    X = np.nan_to_num(R[m], nan=0.0)
    cnt = np.bincount(doy, minlength=366).astype(float)
    s = np.zeros((366, R.shape[1]))
    np.add.at(s, doy, X)
    daily = s / np.maximum(cnt, 1)[:, None]
    k = 31
    pad = np.concatenate([daily[-k:], daily, daily[:k]])
    cs = np.cumsum(np.vstack([np.zeros((1, pad.shape[1])), pad]), axis=0)
    smooth = (cs[k + 15 + 1: k + 15 + 1 + 366] - cs[k - 15: k - 15 + 366]) / 31.0
    return smooth


def build_rows(R: np.ndarray, D: pd.DatetimeIndex, cell_ids: np.ndarray, statics: pd.DataFrame,
               rows: pd.DataFrame, horizons=(1, 3, 7), chunk: int = 1500, clim_all: np.ndarray | None = None) -> pd.DataFrame:
    """Features for the requested (cell, date) rows. `R` columns follow `cell_ids`.

    `clim_all` (366 x cells, same order) may be passed precomputed, e.g. by the operational job, which
    only holds the most recent months of rain and cannot recompute the 2006-2015 climatology."""
    col_of = pd.Series(np.arange(len(cell_ids)), index=cell_ids)
    t_of = pd.Series(np.arange(len(D)), index=D)
    rows = rows[rows["cell"].isin(col_of.index) & rows["date"].isin(t_of.index)].copy()
    rows["_c"] = col_of.reindex(rows["cell"].values).values
    rows["_t"] = t_of.reindex(rows["date"].values).values
    need = max(WINDOWS) + 3
    rows = rows[rows["_t"] >= need]
    out = []
    st = statics.assign(abs_lat=statics["lat"].abs()).set_index("cell")
    for start in range(0, len(cell_ids), chunk):
        sel = rows[(rows["_c"] >= start) & (rows["_c"] < start + chunk)]
        if sel.empty:
            continue
        cols = np.arange(start, min(start + chunk, len(cell_ids)))
        Rc = np.asarray(R[:, cols], dtype=np.float64)
        miss = np.isnan(Rc)
        X = np.where(miss, 0.0, Rc)
        S = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0)])
        M = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(miss, axis=0)])
        api = lfilter([1.0], [1.0, -0.9], X, axis=0)
        clim = clim_all[:, cols] if clim_all is not None else _climatology(Rc, D)
        t = sel["_t"].values
        c = sel["_c"].values - start
        f = {}
        for k in WINDOWS:                       # days t-1-k ... t-2
            f[f"r{k}"] = S[t - 1, c] - S[t - 1 - k, c]
        f["rmax3"] = np.maximum.reduce([X[t - 2, c], X[t - 3, c], X[t - 4, c]])
        f["api"] = api[t - 2, c]
        f["missing30"] = (M[t - 1, c] - M[t - 31, c]) / 30.0
        doy = D[t].dayofyear.values - 1
        f["clim_day"] = clim[doy, c]
        f["clim_30"] = sum(clim[(doy + j) % 366, c] for j in range(-15, 15))
        f["clim_annual"] = clim[:, c].sum(axis=0)
        f["r7_anom"] = f["r7"] / (7 * f["clim_day"] + 1.0)
        f["r30_anom"] = f["r30"] / (f["clim_30"] + 1.0)
        for h in horizons:                      # forecast window days t-1 ... t+h-1
            ok = t + h <= X.shape[0]          # last window day t+h-1 must exist
            tt = np.where(ok, t, 0)
            f[f"fut_rain_{h}"] = np.where(ok, S[tt + h, c] - S[tt - 1, c], np.nan)
            win = np.stack([X[np.clip(tt - 1 + j, 0, X.shape[0] - 1), c] for j in range(h + 1)])
            f[f"fut_rmax_{h}"] = np.where(ok, win.max(axis=0), np.nan)
        part = sel.drop(columns=["_c", "_t"]).reset_index(drop=True)
        part = pd.concat([part, pd.DataFrame(f)], axis=1)
        out.append(part)
    df = pd.concat(out, ignore_index=True) if out else rows.drop(columns=["_c", "_t"])
    df = df.merge(st[[c for c in STATIC if c in st.columns] + ["continent", "lat"]].reset_index(), on="cell", how="left")
    # hemisphere-adjusted season: day-of-year shifted by half a year south of the equator
    doy = df["date"].dt.dayofyear.values
    adj = np.where(df["lat"].values < 0, (doy + 182) % 365, doy)
    df["season_sin"], df["season_cos"] = np.sin(2 * np.pi * adj / 365.25), np.cos(2 * np.pi * adj / 365.25)
    return df


MONOTONE_UP = {"r1", "r3", "r7", "r14", "r30", "rmax3", "api", "r7_anom", "r30_anom"}


def monotone(cols: list[str]) -> list[int]:
    """+1 for short/medium antecedent rain, anomalies and forecast rain; long windows and climatology free."""
    return [1 if (c in MONOTONE_UP or c.startswith("fut_rain") or c.startswith("fut_rmax")) else 0 for c in cols]


def feature_list(h: int, with_forecast: bool) -> list[str]:
    cols = [f"r{k}" for k in WINDOWS] + ["rmax3", "api", "missing30", "clim_day", "clim_30", "clim_annual",
                                         "r7_anom", "r30_anom", "season_sin", "season_cos"] + STATIC
    if with_forecast:
        cols += [f"fut_rain_{h}", f"fut_rmax_{h}"]
    return cols
