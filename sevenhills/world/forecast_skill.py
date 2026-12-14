"""Does a real rain forecast add skill to the world layer? A pre-specified test with GEFSv12.

Design, fixed and committed to git before any result was computed (14 Dec 2026):

  Forecast   GEFSv12 control run of 00 UTC on day t-1 for an issue on day t (see gefs.py): UTC days
             t-1 ... t+2, reduced to the two forecast-window features of the existing "perfect" variant,
             fut_rain_3 (window total) and fut_rmax_3 (wettest day). Both monotone increasing. Nothing
             else changes: same rows, labels, other features, model class and hyper-parameters (CFG).
  Variants   none     no rain forecast (the published world model)
             perfect  observed future rain in training and test (upper bound, not achievable)
             gefs     trained and tested on GEFS values (model output statistics, MOS): PRIMARY
             gefs_pp  the perfect model fed GEFS values at test time (perfect prog, as in the Nepal layer)
             climatology per cell and month, the baseline of the published results
  Test A     forward-chaining 2014-2019 (the test years the GEFSv12 reforecast covers): training frames
             built exactly as in pipeline.validate (same seed, same order, 30-day purge), identical test
             rows for every variant. Rows whose GEFS run is not archived are dropped for every variant.
  Test B     as issued: models trained on 2009-2018 (the operational training window) and applied to
             24 Sep 2020 - 31 Dec 2023 with the operational GEFS control run as NOAA issued it. Labels are
             sparse after 2018, so absolute scores are not comparable with test A; the paired difference is.
  Metric     PR-AUC, all continents pooled; paired block bootstrap over cell x month blocks for gefs - none.
  Decision   the daily job switches to the GEFS model only if (1) the 95% interval of the test-A
             difference gefs - none lies above zero and (2) test B's interval does not lie below zero.
             Otherwise it stays antecedent-only and the result is reported as negative.

    python -m sevenhills.world.forecast_skill        # runs A and B, writes outputs/world/gefs_*.csv
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from ..metrics import block_bootstrap, pr_auc
from ..models import Climatology, SevenHillsEnsemble
from . import gefs
from .features import feature_list, monotone
from .pipeline import CFG, H, OPERATIONAL_TRAIN_END, OUT, TEST_YEARS, _train_frame, build_dataset, scores

TEST_A_YEARS = tuple(y for y in TEST_YEARS if y <= gefs.REFORECAST_END.year)
TEST_B = (pd.Timestamp("2020-09-24"), pd.Timestamp("2023-12-31"))   # first issue day whose t-1 run is operational
VARIANTS = ("none", "perfect", "gefs", "gefs_pp")


def has_forecast(rows: pd.DataFrame, fc) -> np.ndarray:
    return gefs.attach(rows[["cell", "date"]], H, fc)[f"fut_rain_{H}"].notna().values


def fit_variant(tr: pd.DataFrame, variant: str, fc) -> SevenHillsEnsemble:
    """`tr` carries observed future rain; the gefs variant is trained on GEFS values instead."""
    cols = feature_list(H, variant != "none")
    frame = gefs.attach(tr, H, fc) if variant == "gefs" else tr
    return SevenHillsEnsemble(cols, CFG, monotone=monotone(cols)).fit(frame, f"y_{H}", weight="w")


def _predict_all(tr: pd.DataFrame, te: pd.DataFrame, fc) -> pd.DataFrame:
    y = f"y_{H}"
    teg = gefs.attach(te, H, fc)
    base = te[["cell", "date", "year", "continent", y, f"yfatal_{H}"]].rename(columns={y: "y", f"yfatal_{H}": "yfatal"})
    out = [base.assign(model="climatology", fut="none",
                       p=Climatology(unit="cell", group="continent").fit(tr, y, weight="w").predict(te))]
    for v in ("none", "perfect", "gefs"):
        m = fit_variant(tr, v, fc)
        p, lo, hi = m.predict_interval(teg if v == "gefs" else te)
        out.append(base.assign(model="sevenhills", fut=v, p=p, lo=lo, hi=hi))
        if v == "perfect":
            p, lo, hi = m.predict_interval(teg)
            out.append(base.assign(model="sevenhills", fut="gefs_pp", p=p, lo=lo, hi=hi))
    return pd.concat(out, ignore_index=True)


def test_a(df: pd.DataFrame, fc) -> pd.DataFrame:
    rng = np.random.default_rng(0)           # the seed and year order of pipeline.validate
    y = f"y_{H}"
    preds, dropped = [], {}
    for Y in TEST_YEARS:
        tr = _train_frame(df, Y, y, rng)     # drawn for every year so later frames match pipeline.validate
        if Y not in TEST_A_YEARS:
            continue
        t0 = time.time()
        te = df[(df["year"] == Y) & df[y].notna()]
        ktr, kte = has_forecast(tr, fc), has_forecast(te, fc)
        dropped[Y] = (int((~ktr).sum()), int((~kte).sum()))
        P = _predict_all(tr[ktr], te[kte], fc)
        preds.append(P)
        print(f"  gefs test A Y={Y} train={ktr.sum():,} test={kte.sum():,} dropped (no run) {dropped[Y]} "
              f"({time.time() - t0:.0f}s)", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(OUT / "gefs_predictions_a.parquet")
    (OUT / "gefs_dropped.json").write_text(json.dumps({str(k): v for k, v in dropped.items()}))
    return P


def operational_frame(df: pd.DataFrame, fc) -> pd.DataFrame:
    """Training frame of the frozen operational models (2009-2018), rows with a GEFS run only."""
    tr = _train_frame(df, OPERATIONAL_TRAIN_END + 1, f"y_{H}", np.random.default_rng(2))
    return tr[has_forecast(tr, fc)]


def test_b(df: pd.DataFrame, fc) -> pd.DataFrame:
    y = f"y_{H}"
    t0 = time.time()
    tr = operational_frame(df, fc)
    te = df[(df["date"] >= TEST_B[0]) & (df["date"] <= TEST_B[1]) & df[y].notna()]
    k = has_forecast(te, fc)
    P = _predict_all(tr, te[k], fc)
    P.to_parquet(OUT / "gefs_predictions_b.parquet")
    print(f"  gefs test B train={len(tr):,} test={k.sum():,} (no run: {(~k).sum():,}) ({time.time() - t0:.0f}s)", flush=True)
    return P


def paired(P: pd.DataFrame, a: str = "gefs", b: str = "none", n_all: int = 200, n_region: int = 60) -> pd.DataFrame:
    """PR-AUC difference a - b on identical rows, with a cell x month block bootstrap."""
    S = P[P["model"] == "sevenhills"]
    W = S[S["fut"] == b][["cell", "date", "year", "continent", "y"]].copy()
    for v in (a, b):
        W[v] = S[S["fut"] == v]["p"].values
    W["month"] = W["date"].dt.to_period("M").astype(str)
    rows = []
    for region, g in [("All", W)] + list(W.groupby("continent")):
        if g["y"].sum() < 10:
            continue
        est, lo, hi = block_bootstrap(g, lambda d: pr_auc(d["y"].values, d[a].values) - pr_auc(d["y"].values, d[b].values),
                                      ("cell", "month"), n=n_all if region == "All" else n_region)
        rows.append({"region": region, "comparison": f"{a} - {b}", "events": int(g["y"].sum()),
                     "PR_AUC_" + a: pr_auc(g["y"].values, g[a].values), "PR_AUC_" + b: pr_auc(g["y"].values, g[b].values),
                     "diff": est, "diff_lo": lo, "diff_hi": hi})
    return pd.DataFrame(rows)


def by_year(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (Y, model, fut), g in P.groupby(["year", "model", "fut"]):
        rows.append({"year": Y, "model": model, "fut": fut, "events": int(g["y"].sum()), "PR_AUC": pr_auc(g["y"], g["p"])})
    return pd.DataFrame(rows)


def forecast_quality(P: pd.DataFrame, df: pd.DataFrame, fc) -> pd.DataFrame:
    """How close GEFS window rain is to observed (CPC) window rain on the test rows, per continent."""
    rows = P[(P["model"] == "climatology")][["cell", "date", "continent"]]
    obs = rows.merge(df[["cell", "date", f"fut_rain_{H}"]], on=["cell", "date"], how="left")[f"fut_rain_{H}"].values
    fcv = gefs.attach(rows, H, fc)[f"fut_rain_{H}"].values
    t = pd.DataFrame({"continent": rows["continent"].values, "obs": obs, "fc": fcv}).dropna()
    out = []
    for region, g in [("All", t)] + list(t.groupby("continent")):
        heavy = g["obs"] >= g["obs"].quantile(0.95)
        out.append({"region": region, "corr": g["obs"].corr(g["fc"]), "corr_log": np.log1p(g["obs"]).corr(np.log1p(g["fc"])),
                    "mean_obs": g["obs"].mean(), "mean_fc": g["fc"].mean(),
                    "hit_rate_top5pct": float((g.loc[heavy, "fc"] >= g["fc"].quantile(0.95)).mean())})
    return pd.DataFrame(out)


def run() -> None:
    df = build_dataset()
    fc = gefs.load_forecasts()
    PA = test_a(df, fc)
    PB = test_b(df, fc)
    scores(PA).to_csv(OUT / "gefs_scores_a.csv", index=False)
    scores(PB).to_csv(OUT / "gefs_scores_b.csv", index=False)
    pa = pd.concat([paired(PA, "gefs", "none"), paired(PA, "gefs_pp", "none"), paired(PA, "gefs", "gefs_pp")])
    pb = pd.concat([paired(PB, "gefs", "none"), paired(PB, "gefs_pp", "none")])
    pa.assign(test="A").pipe(lambda a: pd.concat([a, pb.assign(test="B")])).to_csv(OUT / "gefs_paired.csv", index=False)
    by_year(PA).to_csv(OUT / "gefs_by_year.csv", index=False)
    pd.concat([forecast_quality(PA, df, fc).assign(test="A"), forecast_quality(PB, df, fc).assign(test="B")]) \
        .to_csv(OUT / "gefs_forecast_quality.csv", index=False)
    a = pa[(pa["region"] == "All") & (pa["comparison"] == "gefs - none")].iloc[0]
    b = pb[(pb["region"] == "All") & (pb["comparison"] == "gefs - none")].iloc[0]
    decision = {"test_a": {"diff": a["diff"], "lo": a["diff_lo"], "hi": a["diff_hi"]},
                "test_b": {"diff": b["diff"], "lo": b["diff_lo"], "hi": b["diff_hi"]},
                "use_gefs": bool(a["diff_lo"] > 0 and b["diff_hi"] > 0)}
    (OUT / "gefs_decision.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    run() if len(sys.argv) < 2 else {"run": run}[sys.argv[1]]()
