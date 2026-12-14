"""Does ERA5 add skill to the Nepal model beyond NASA POWER? A pre-specified comparison.

Design, fixed and committed to git before any result was computed (14 Dec 2026):

  Variants  P     NASA POWER observed features only: the published and operational model.
            PE    + ERA5 rain and soil-moisture features through t-1. Not available in operations (ERA5
                  appears with about 5 days' delay), so this is a research upper bound.
            PE5   + the same ERA5 features through t-6, which a daily job can actually have.
  Folds     forward-chaining 2019-2024 with the 30-day purge, horizon 3 days, the published ModelConfig.
  Forecast  none (antecedent information only, which is what ERA5 could add): PRIMARY.
            perfect (observed future rain, the training mode of the operational GFS model): secondary.
  Metric    PR-AUC on identical rows; paired block bootstrap over district x month for PE - P and PE5 - P.
  Decision  documentation only in this round. The daily job keeps POWER; a PE5 interval above zero would
            make ERA5 a candidate input (Open-Meteo quota and latency handling would be needed first).

    python -m sevenhills.era5_study
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config
from .features import feature_columns, obs_features
from .metrics import block_bootstrap, pr_auc
from .models import SevenHillsEnsemble
from .validation import split

OUT = config.OUTPUTS / "validation"
H = 3
LAG = 5                                   # extra days of ERA5 latency in operations (t-1 -> t-6)
VARIANTS = {"P": ("power",), "PE": ("power", "era5"), "PE5": ("power", "era5lag")}


def panel_with_era5() -> pd.DataFrame:
    """The published panel plus ERA5 features through t-1 (era5_*) and through t-6 (era5lag_*)."""
    from .weather import fetch_era5
    panel = pd.read_parquet(config.PROCESSED / "panel.parquet")
    if any(c.startswith("era5_") for c in panel.columns):
        panel = panel.drop(columns=[c for c in panel.columns if c.startswith("era5")])
    e5 = fetch_era5()
    if e5 is None:
        raise RuntimeError("ERA5 is not cached for all 77 districts; run `python -m sevenhills.weather era5`")
    f = obs_features(e5, "era5")
    cols = [c for c in f.columns if c.startswith("era5_")]
    f = f.sort_values(["district", "date"])
    full = pd.MultiIndex.from_product([sorted(f["district"].unique()),
                                       pd.date_range(f["date"].min(), f["date"].max(), freq="D")], names=["district", "date"])
    f = f.set_index(["district", "date"]).reindex(full)       # continuous days, so a row shift is a day shift
    lag = f.groupby(level="district")[cols].shift(LAG)
    lag.columns = [c.replace("era5_", "era5lag_") for c in cols]
    f = pd.concat([f[cols], lag], axis=1).reset_index()
    return panel.merge(f, on=["district", "date"], how="left")


def run() -> pd.DataFrame:
    panel = panel_with_era5()
    y = f"y_{H}"
    preds = []
    for Y in config.TEST_YEARS:
        t0 = time.time()
        tr, te = split(panel, Y, H)
        base = te[["district", "province", "date", "year", y]].rename(columns={y: "y"})
        for fut in ("none", "perfect"):
            for name, products in VARIANTS.items():
                cols = feature_columns(panel, H, fut == "perfect", products)
                m = SevenHillsEnsemble(cols).fit(tr, y)
                preds.append(base.assign(variant=name, fut=fut, p=m.predict(te), n_features=len(cols)))
        print(f"  era5 study Y={Y} train={len(tr):,} test={len(te):,} ({time.time() - t0:.0f}s)", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(OUT / "era5_study_predictions.parquet")
    res = summarise(P)
    res.to_csv(OUT / "era5_study.csv", index=False)
    print(res.round(4).to_string(index=False), flush=True)
    return res


def summarise(P: pd.DataFrame, n: int = 300) -> pd.DataFrame:
    rows = []
    for fut, g in P.groupby("fut"):
        W = g[g["variant"] == "P"][["district", "date", "year", "y"]].copy()
        for v in VARIANTS:
            W[v] = g[g["variant"] == v]["p"].values
        W["month"] = W["date"].dt.to_period("M").astype(str)
        for subset, S in (("all", W), ("monsoon", W[W["date"].dt.month.isin(config.MONSOON_MONTHS)])):
            for v in ("PE", "PE5"):
                est, lo, hi = block_bootstrap(
                    S, lambda d: pr_auc(d["y"].values, d[v].values) - pr_auc(d["y"].values, d["P"].values),
                    ("district", "month"), n=n)
                rows.append({"fut": fut, "subset": subset, "comparison": f"{v} - P", "events": int(S["y"].sum()),
                             "PR_AUC_P": pr_auc(S["y"].values, S["P"].values), f"PR_AUC_variant": pr_auc(S["y"].values, S[v].values),
                             "diff": est, "diff_lo": lo, "diff_hi": hi,
                             "years_better": int(sum(pr_auc(d["y"].values, d[v].values) > pr_auc(d["y"].values, d["P"].values)
                                                     for _, d in S.groupby("year"))),
                             "years": int(S["year"].nunique())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run()
