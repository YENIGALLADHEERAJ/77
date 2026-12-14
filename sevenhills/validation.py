"""Time-forward validation of Seven Hills against baselines.

Protocol
  * Forward-chaining: for each test year Y, train on years < Y only. Training rows dated within
    PURGE_DAYS of 1 January Y are dropped, so no multi-day label window straddles the fold.
  * The forecast-rain model is trained with observed future rainfall ("perfect prog") and tested
    three ways: with no forecast (separate antecedent-only model), with the GFS forecast *as issued*
    (honest), and with observed future rain (upper bound, never reported as skill).
  * Alert thresholds come from the calibration hold-out (last training year).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config
from .alerts import Thresholds, choose_thresholds
from .features import feature_columns
from .metrics import block_bootstrap, contingency, ece, pr_auc, roc_auc, summary
from .models import Climatology, Logistic, RainThreshold, SevenHillsEnsemble

VAL = config.OUTPUTS / "validation"
VAL.mkdir(parents=True, exist_ok=True)


def split(panel, test_year, h):
    y = f"y_{h}"
    start = pd.Timestamp(f"{test_year}-01-01")
    tr = panel[(panel["date"] < start - pd.Timedelta(days=config.PURGE_DAYS)) & panel[y].notna()]
    te = panel[(panel["year"] == test_year) & panel[y].notna()]
    return tr, te


def with_gfs(te: pd.DataFrame, gfs_fut: pd.DataFrame, tr: pd.DataFrame, h: int, primary: str) -> pd.DataFrame:
    """Replace perfect future rain by as-issued GFS (mean-bias scaled using *training* years only)."""
    g = gfs_fut[["district", "date", f"fut_rain_{h}", f"fut_rmax_{h}"]].dropna()
    out = te.drop(columns=[f"fut_rain_{h}", f"fut_rmax_{h}"]).merge(g, on=["district", "date"], how="inner")
    prior = tr[["district", "date", f"fut_rain_{h}"]].merge(g, on=["district", "date"], suffixes=("_obs", "_fc"))
    if len(prior) > 200:
        s = prior.groupby("district").apply(
            lambda d: d[f"fut_rain_{h}_obs"].mean() / max(d[f"fut_rain_{h}_fc"].mean(), 1e-3), include_groups=False)
        s = s.clip(0.3, 3.0)
        f = out["district"].map(s).fillna(1.0)
        out[f"fut_rain_{h}"] *= f
        out[f"fut_rmax_{h}"] *= f
    return out


def run(panel: pd.DataFrame, gfs_fut: pd.DataFrame | None, primary: str = "power",
        products=("power",), horizons=config.HORIZONS, years=config.TEST_YEARS):
    preds, thresholds, importances = [], [], []
    for h in horizons:
        y = f"y_{h}"
        cols_fc = feature_columns(panel, h, True, products)
        cols_nf = feature_columns(panel, h, False, products)
        for Y in years:
            t0 = time.time()
            tr, te = split(panel, Y, h)
            keep = ["district", "province", "date", "year", y, f"yfatal_{h}"]
            base = te[keep].rename(columns={y: "y", f"yfatal_{h}": "yfatal"}).assign(h=h)

            def add(name, fut, p, lo=None, hi=None, frame=None):
                b = (frame[keep].rename(columns={y: "y", f"yfatal_{h}": "yfatal"}).assign(h=h)
                     if frame is not None else base.copy())
                b["model"], b["fut"], b["p"] = name, fut, p
                b["lo"] = lo if lo is not None else np.nan
                b["hi"] = hi if hi is not None else np.nan
                preds.append(b)

            clim = Climatology().fit(tr, y)
            add("climatology", "none", clim.predict(te))
            thr_n = RainThreshold(primary, h, False).fit(tr, y)
            add("rain_threshold", "none", thr_n.predict(te))
            thr_f = RainThreshold(primary, h, True).fit(tr, y)
            add("rain_threshold", "perfect", thr_f.predict(te))
            lg = Logistic(cols_fc).fit(tr, y)
            add("logistic", "perfect", lg.predict(te))

            sh_n = SevenHillsEnsemble(cols_nf).fit(tr, y)
            p, lo, hi = sh_n.predict_interval(te)
            add("sevenhills", "none", p, lo, hi)
            _, yy, pp = sh_n.calib_holdout_
            th_n = choose_thresholds(yy, pp)

            sh_f = SevenHillsEnsemble(cols_fc).fit(tr, y)
            p, lo, hi = sh_f.predict_interval(te)
            add("sevenhills", "perfect", p, lo, hi)
            _, yy, pp = sh_f.calib_holdout_
            th_f = choose_thresholds(yy, pp)

            if gfs_fut is not None:
                tg = with_gfs(te, gfs_fut, tr, h, primary)
                if len(tg):
                    p, lo, hi = sh_f.predict_interval(tg)
                    add("sevenhills", "gfs", p, lo, hi, frame=tg)
                    add("rain_threshold", "gfs", thr_f.predict(tg), frame=tg)
                    add("logistic", "gfs", lg.predict(tg), frame=tg)
            for fut, th in (("none", th_n), ("perfect", th_f), ("gfs", th_f)):
                thresholds.append({"h": h, "year": Y, "fut": fut, **th.__dict__})
            imp = sh_f.importance().rename("gain").reset_index().rename(columns={"index": "feature"})
            importances.append(imp.assign(h=h, year=Y))
            print(f"  h={h} Y={Y} train={len(tr):,} test={len(te):,} ({time.time() - t0:.0f}s)", flush=True)
    P = pd.concat(preds, ignore_index=True)
    T = pd.DataFrame(thresholds)
    I = pd.concat(importances, ignore_index=True)
    P.to_parquet(VAL / "predictions.parquet")
    T.to_csv(VAL / "thresholds.csv", index=False)
    I.to_csv(VAL / "importance.csv", index=False)
    return P, T, I


# ------------------------------------------------------------------------------------- scoring
def _attach_clim(P):
    c = P[(P["model"] == "climatology")][["district", "date", "h", "p"]].rename(columns={"p": "p_clim"})
    return P.merge(c, on=["district", "date", "h"], how="left")


def score(P: pd.DataFrame, T: pd.DataFrame, subset: str = "all", n_boot: int = 200) -> pd.DataFrame:
    P = _attach_clim(P)
    if subset == "monsoon":
        P = P[P["date"].dt.month.isin(config.MONSOON_MONTHS)]
    rows = []
    for (h, model, fut), g in P.groupby(["h", "model", "fut"]):
        g = g.assign(month=g["date"].dt.to_period("M").astype(str))
        s = summary(g["y"].values, g["p"].values, g["p_clim"].values)
        est, lo, hi = block_bootstrap(g, lambda d: pr_auc(d["y"].values, d["p"].values), n=n_boot)
        s.update(PR_AUC_lo=lo, PR_AUC_hi=hi)
        est, lo, hi = block_bootstrap(
            g, lambda d: 1 - ((d["p"] - d["y"]) ** 2).mean() / max(((d["p_clim"] - d["y"]) ** 2).mean(), 1e-12), n=n_boot)
        s.update(BSS_lo=lo, BSS_hi=hi)
        if model == "sevenhills":
            lv = []
            for Y, gy in g.groupby("year"):
                tt = T[(T["h"] == h) & (T["year"] == Y) & (T["fut"] == fut)].iloc[0]
                th = Thresholds(tt.watch, tt.warning, tt.emergency)
                lv.append(pd.Series(th.level(gy["p"].values), index=gy.index))
            lv = pd.concat(lv).reindex(g.index)
            for k, name in ((1, "watch"), (2, "warning")):
                c = contingency(g["y"].values, lv.values >= k)
                s.update({f"{name}_{m}": c[m] for m in ("POD", "FAR", "CSI", "alert_rate")})
            fat = g["yfatal"] == 1
            s["fatal_windows"] = int(fat.sum())
            s["fatal_POD_warning"] = float((lv[fat] >= 2).mean()) if fat.any() else np.nan
            s["fatal_POD_watch"] = float((lv[fat] >= 1).mean()) if fat.any() else np.nan
            if g["lo"].notna().any():
                s["interval_width"] = float((g["hi"] - g["lo"]).mean())
        rows.append({"h": h, "model": model, "fut": fut, "subset": subset, **s})
    return pd.DataFrame(rows)


def per_year(P: pd.DataFrame) -> pd.DataFrame:
    P = _attach_clim(P)
    rows = []
    for (h, model, fut, Y), g in P.groupby(["h", "model", "fut", "year"]):
        rows.append({"h": h, "model": model, "fut": fut, "year": Y, "PR_AUC": pr_auc(g["y"], g["p"]),
                     "ROC_AUC": roc_auc(g["y"], g["p"]), "base_rate": g["y"].mean(),
                     "BSS_vs_clim": 1 - ((g["p"] - g["y"]) ** 2).mean() / ((g["p_clim"] - g["y"]) ** 2).mean(),
                     "ECE": ece(g["y"], g["p"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- leakage & spatial tests
def random_split_demo(panel, h=3, products=("power",), seed=0, test_year=2024) -> dict:
    """What a careless random row split would claim, scored on the SAME rows as the honest model.

    Leaky model: trained on a random 80% of all rows 2016-2024, so it sees neighbouring days of the
    test year, with overlapping rain and label windows. Honest model: trained only on years before
    `test_year` (purged). Both are scored on the same held-out 20% of `test_year` rows, so any
    difference is leakage, not a different base rate.
    """
    y = f"y_{h}"
    cols = feature_columns(panel, h, True, products)
    d = panel[panel[y].notna() & (panel["year"] <= test_year)]
    rng = np.random.default_rng(seed)
    m = rng.random(len(d)) < 0.8
    tr_leak, held = d[m], d[~m]
    te = held[held["year"] == test_year]

    def fit_one(train):
        sh = SevenHillsEnsemble(cols, calibrate=False)
        sh.cfg = sh.cfg.__class__(n_bags=1)
        return sh.fit(train, y)

    p_leak = fit_one(tr_leak).predict(te)
    tr_fwd, _ = split(panel, test_year, h)
    p_fwd = fit_one(tr_fwd).predict(te)
    return {"h": h, "test_rows": int(len(te)), "test_base_rate": float(te[y].mean()),
            "random_split_PR_AUC": pr_auc(te[y], p_leak), "random_split_ROC_AUC": roc_auc(te[y], p_leak),
            "forward_PR_AUC": pr_auc(te[y], p_fwd), "forward_ROC_AUC": roc_auc(te[y], p_fwd)}


def leave_province_out(panel, h=3, products=("power",), train_end=2022, test_years=(2023, 2024)) -> pd.DataFrame:
    """Spatial + temporal generalisation: unseen province AND unseen years."""
    y = f"y_{h}"
    cols = feature_columns(panel, h, True, products)
    rows = []
    for prov in sorted(panel["province"].dropna().unique()):
        tr = panel[(panel["province"] != prov) & (panel["year"] <= train_end) & panel[y].notna()]
        te = panel[(panel["province"] == prov) & panel["year"].isin(test_years) & panel[y].notna()]
        if te[y].sum() < 5:
            continue
        sh = SevenHillsEnsemble(cols)
        sh.cfg = sh.cfg.__class__(n_bags=3)
        sh.fit(tr, y)
        p = sh.predict(te)
        # unseen districts have no history, so the fair baseline is SEASONAL climatology learned from the
        # other provinces: P(y | calendar month)
        month_rate = tr.groupby(tr["date"].dt.month)[y].mean()
        clim = te["date"].dt.month.map(month_rate).fillna(tr[y].mean()).values
        rows.append({"province": prov, "n_events": int(te[y].sum()), "PR_AUC": pr_auc(te[y], p),
                     "ROC_AUC": roc_auc(te[y], p), "base_rate": float(te[y].mean()),
                     "PR_AUC_clim": pr_auc(te[y], clim), "ROC_AUC_clim": roc_auc(te[y], clim)})
    return pd.DataFrame(rows)


def save_json(obj, name):
    (VAL / name).write_text(json.dumps(obj, indent=2, default=float))
