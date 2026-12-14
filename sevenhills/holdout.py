"""Sealed hold-out test: Nepal 2025-2026, years no Seven Hills model or developer has seen.

Design, fixed and committed to git before any 2025-2026 prediction was scored (14 Dec 2026):

  Why       Every year from 2016 to 2024 was used for development and forward-chaining tests, and the model
            configuration was frozen after a disclosed look at two test folds. 2025 and 2026 were never
            used for anything, so they are the cleanest test there is.
  Labels    BIPAD API incidents with Nepal local dates (snapshot of 14 Dec 2026), district-day windows
            1 Jan 2025 - 30 Nov 2026 (the last day of observed NASA POWER rain in the panel; windows that
            run past it are dropped). BIPAD entries can arrive weeks late, so the final weeks may be
            under-reported; that biases scores down, not up.
  Models    The frozen operational models exactly as the daily job loads them
            (outputs/models/sevenhills_h{1,3,7}_{none,gfs}.json), trained on 2016-2024 with corrected dates.
  Inputs    NASA POWER through t-1 (as in the panel). GFS model: as-issued GFS from Open-Meteo's previous-
            runs archive in the 2025 and 2026 monsoon windows (15 May - 15 Oct), raw, as in the daily job.
  Baselines Climatology (district x month rate, 2016-2024); the antecedent-only model; the GFS model fed
            observed future rain (upper bound).
  Primary   h = 3. PR-AUC of the GFS model on the GFS windows vs climatology and vs the antecedent-only
            model, paired block bootstrap over district x month. PR-AUC of the antecedent-only model on
            all days vs climatology.
  Alerts    At the frozen thresholds: share of event windows at Warning or above (hit rate) and share of
            Warning-or-above district-days without a reported landslide (false-alarm ratio), per year.
  Calibration  The known dry-season over-prediction has one pre-specified fix: a season-aware Platt layer
            (logit p, monsoon flag Jun-Sep, their product) fitted on each frozen model's 2024 calibration
            hold-out (operational.season_calibration). Compared with the current global scaling by Brier
            score (paired bootstrap) and expected calibration error per season. The daily job adopts it
            only if the h = 3 antecedent-only model's Brier score improves with a 95% interval below zero.

    python -m sevenhills.holdout          # scores, writes outputs/validation/holdout_*.{csv,json}
    python -m sevenhills.holdout adopt    # switch the season layer on in the frozen specs, if the rule passed
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import config
from .features import gfs_future_rain, labels_panel
from .metrics import block_bootstrap, ece, pr_auc, roc_auc
from .models import Climatology
from .operational import MODELS, FrozenEnsemble

OUT = config.OUTPUTS / "validation"
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30")
H = 3


def frame() -> pd.DataFrame:
    """Panel features for 2025-01-01 .. END with hold-out labels (never written back to the panel)."""
    panel = pd.read_parquet(config.PROCESSED / "panel.parquet")
    lab_cols = [c for c in panel.columns if c.startswith(("y_", "yfatal_"))] + ["event", "fatal_day", "deaths"]
    te = panel[(panel["date"] >= START) & (panel["date"] <= END)].drop(columns=lab_cols, errors="ignore")
    lab = labels_panel(pd.date_range(START, END, freq="D"), sorted(te["district"].unique()), label_end=END)
    te = te.merge(lab, on=["district", "date"], how="left")
    if te["power_r1"].isna().mean() > 0.01:
        raise ValueError("observed POWER rain is missing for more than 1% of hold-out rows")
    return te


def climatologies() -> dict[int, Climatology]:
    panel = pd.read_parquet(config.PROCESSED / "panel.parquet")
    out = {}
    for h in config.HORIZONS:
        tr = panel[(panel["date"] <= config.PANEL_END) & panel[f"y_{h}"].notna()]
        out[h] = Climatology().fit(tr, f"y_{h}")
    return out


def _frozen(h: int, fut: str) -> FrozenEnsemble:
    """The frozen model with its global calibration, whatever `adopt` switched on since: the test compares
    against the calibration in use when it was designed, so re-runs stay reproducible."""
    spec = json.loads((MODELS / f"sevenhills_h{h}_{fut}.json").read_text())
    return FrozenEnsemble({**spec, "use_season_cal": False})


def predictions(te: pd.DataFrame, gfs: pd.DataFrame) -> pd.DataFrame:
    out = []
    clim = climatologies()
    for h in config.HORIZONS:
        y = f"y_{h}"
        t = te[te[y].notna()].sort_values(["date", "district"]).reset_index(drop=True)
        base = t[["district", "province", "date", "year", y, f"yfatal_{h}"]].rename(columns={y: "y", f"yfatal_{h}": "yfatal"})
        base = base.assign(h=h)
        out.append(base.assign(model="climatology", fut="none", subset="all", p=clim[h].predict(t)))
        m = _frozen(h, "none")
        for season in (False, True):
            p, lo, hi = m.predict_interval(t, season=season)
            out.append(base.assign(model="sevenhills", fut="none", subset="all", season_cal=season, p=p, lo=lo, hi=hi,
                                   level=m.th.level(p) if not season else _season_level(h, "none", p)))
        # GFS windows: as-issued GFS, the same rows with observed future rain, and the paired baselines
        g = gfs[["district", "date", f"fut_rain_{h}", f"fut_rmax_{h}"]].dropna()
        key = ["date", "district"]
        tg = t.drop(columns=[f"fut_rain_{h}", f"fut_rmax_{h}"]).merge(g, on=key, how="inner").sort_values(key).reset_index(drop=True)
        tp = t.merge(g[key], on=key, how="inner").sort_values(key).reset_index(drop=True)
        assert (tg[key].values == tp[key].values).all()
        if tg.empty:
            continue
        bg = tg[["district", "province", "date", "year", y, f"yfatal_{h}"]].rename(columns={y: "y", f"yfatal_{h}": "yfatal"}).assign(h=h)
        mg = _frozen(h, "gfs")
        for fut, frame_ in (("gfs", tg), ("perfect", tp)):
            p, lo, hi = mg.predict_interval(frame_)
            out.append(bg.assign(model="sevenhills", fut=fut, subset="gfs_window", season_cal=False, p=p, lo=lo, hi=hi,
                                 level=mg.th.level(p)))
        p, lo, hi = m.predict_interval(tp)
        out.append(bg.assign(model="sevenhills", fut="none", subset="gfs_window", season_cal=False, p=p, lo=lo, hi=hi,
                             level=m.th.level(p)))
        out.append(bg.assign(model="climatology", fut="none", subset="gfs_window", p=clim[h].predict(tp)))
    P = pd.concat(out, ignore_index=True)
    P["season_cal"] = P["season_cal"].fillna(False).astype(bool)
    return P


def _season_level(h, fut, p):
    from .alerts import Thresholds
    spec = json.loads((MODELS / f"sevenhills_h{h}_{fut}.json").read_text())
    return Thresholds(**spec["thresholds_season"]).level(p)


def _scores(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (h, subset, model, fut, sc), g in P.groupby(["h", "subset", "model", "fut", "season_cal"]):
        if g["y"].sum() < 5:
            continue
        g = g.assign(month=g["date"].dt.to_period("M").astype(str))
        est, lo, hi = block_bootstrap(g, lambda d: pr_auc(d["y"].values, d["p"].values), ("district", "month"), n=300)
        c = P[(P["h"] == h) & (P["subset"] == subset) & (P["model"] == "climatology")][["district", "date", "p"]]
        gc = g.merge(c.rename(columns={"p": "pc"}), on=["district", "date"], how="left")
        bss = 1 - ((gc["p"] - gc["y"]) ** 2).mean() / ((gc["pc"] - gc["y"]) ** 2).mean()
        rows.append({"h": h, "subset": subset, "model": model, "fut": fut, "season_cal": sc, "rows": len(g),
                     "event_windows": int(g["y"].sum()), "base_rate": float(g["y"].mean()), "PR_AUC": est,
                     "PR_AUC_lo": lo, "PR_AUC_hi": hi, "ROC_AUC": roc_auc(g["y"], g["p"]), "BSS_vs_clim": float(bss),
                     "Brier": float(((g["p"] - g["y"]) ** 2).mean()), "ECE": ece(g["y"], g["p"]), "mean_p": float(g["p"].mean())})
    return pd.DataFrame(rows)


def _wide(P, h, subset, a, b):
    """Rows of variants a and b side by side; a, b = (model, fut, season_cal)."""
    def pick(v):
        m, f, s = v
        return P[(P["h"] == h) & (P["subset"] == subset) & (P["model"] == m) & (P["fut"] == f) & (P["season_cal"] == s)]
    A, B = pick(a), pick(b)
    W = A[["district", "date", "year", "y", "p"]].merge(B[["district", "date", "p"]], on=["district", "date"], suffixes=("_a", "_b"))
    return W.assign(month=W["date"].dt.to_period("M").astype(str))


def paired(P: pd.DataFrame) -> pd.DataFrame:
    comps = [("gfs_window", ("sevenhills", "gfs", False), ("climatology", "none", False), "PR_AUC"),
             ("gfs_window", ("sevenhills", "gfs", False), ("sevenhills", "none", False), "PR_AUC"),
             ("gfs_window", ("sevenhills", "perfect", False), ("sevenhills", "gfs", False), "PR_AUC"),
             ("all", ("sevenhills", "none", False), ("climatology", "none", False), "PR_AUC"),
             ("all", ("sevenhills", "none", True), ("sevenhills", "none", False), "Brier")]
    rows = []
    for h in config.HORIZONS:
        for subset, a, b, metric in comps:
            W = _wide(P, h, subset, a, b)
            if W.empty or W["y"].sum() < 5:
                continue
            if metric == "PR_AUC":
                fn = lambda d: pr_auc(d["y"].values, d["p_a"].values) - pr_auc(d["y"].values, d["p_b"].values)
            else:
                fn = lambda d: ((d["p_a"] - d["y"]) ** 2).mean() - ((d["p_b"] - d["y"]) ** 2).mean()
            est, lo, hi = block_bootstrap(W, fn, ("district", "month"), n=300)
            rows.append({"h": h, "subset": subset, "metric": metric, "comparison": f"{_name(a)} - {_name(b)}",
                         "event_windows": int(W["y"].sum()), "diff": est, "diff_lo": lo, "diff_hi": hi})
    return pd.DataFrame(rows)


def _name(v):
    m, f, s = v
    return "climatology" if m == "climatology" else f"{f}{' + season cal' if s else ''}"


def alerts(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    S = P[(P["model"] == "sevenhills") & P["level"].notna()]
    for (h, subset, fut, sc, Y), g in S.groupby(["h", "subset", "fut", "season_cal", "year"]):
        warn = g["level"] >= 2
        rows.append({"h": h, "subset": subset, "fut": fut, "season_cal": sc, "year": Y, "event_windows": int(g["y"].sum()),
                     "hit_rate_warning": float(warn[g["y"] == 1].mean()) if g["y"].sum() else np.nan,
                     "false_alarm_ratio": float((g.loc[warn, "y"] == 0).mean()) if warn.any() else np.nan,
                     "warning_district_days": int(warn.sum()),
                     "fatal_windows": int(g["yfatal"].sum()),
                     "fatal_hit_rate_warning": float(warn[g["yfatal"] == 1].mean()) if g["yfatal"].sum() else np.nan})
    return pd.DataFrame(rows)


def calibration(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    S = P[(P["model"] == "sevenhills") & (P["subset"] == "all")]
    for (h, sc), g in S.groupby(["h", "season_cal"]):
        mo = g["date"].dt.month.isin(config.MONSOON_MONTHS)
        for season, gg in (("monsoon", g[mo]), ("dry", g[~mo])):
            rows.append({"h": h, "season_cal": sc, "season": season, "rows": len(gg), "observed_rate": float(gg["y"].mean()),
                         "mean_p": float(gg["p"].mean()), "ratio_p_to_observed": float(gg["p"].mean() / max(gg["y"].mean(), 1e-9)),
                         "ECE": ece(gg["y"], gg["p"]), "Brier": float(((gg["p"] - gg["y"]) ** 2).mean())})
    return pd.DataFrame(rows)


def run() -> dict:
    te = frame()
    from .weather import fetch_gfs
    raw = fetch_gfs()
    if raw is None:
        raise RuntimeError("GFS previous-runs archive not complete; run `python -m sevenhills.weather gfs`")
    gfs = gfs_future_rain(raw)
    gfs = gfs[(gfs["date"] >= START) & (gfs["date"] <= END)]
    P = predictions(te, gfs)
    P.to_parquet(OUT / "holdout_predictions.parquet")
    sc, pr, al, ca = _scores(P), paired(P), alerts(P), calibration(P)
    sc.to_csv(OUT / "holdout_scores.csv", index=False)
    pr.to_csv(OUT / "holdout_paired.csv", index=False)
    al.to_csv(OUT / "holdout_alerts.csv", index=False)
    ca.to_csv(OUT / "holdout_calibration.csv", index=False)
    b = pr[(pr["h"] == H) & (pr["metric"] == "Brier")].iloc[0]
    decision = {"season_calibration": {"brier_diff": b["diff"], "lo": b["diff_lo"], "hi": b["diff_hi"],
                                       "adopt": bool(b["diff_hi"] < 0)},
                "labels": {"source": "BIPAD API", "start": str(START.date()), "end": str(END.date()),
                           "event_windows_h3": int(P[(P["h"] == H) & (P["model"] == "climatology") & (P["subset"] == "all")]["y"].sum())}}
    (OUT / "holdout_decision.json").write_text(json.dumps(decision, indent=2))
    print(sc[sc["h"] == H].round(4).to_string(index=False))
    print(pr.round(4).to_string(index=False))
    print(json.dumps(decision, indent=2), flush=True)
    return decision


def adopt() -> None:
    """Switch the season-aware layer on in every frozen spec, only if the pre-registered rule passed."""
    dec = json.loads((OUT / "holdout_decision.json").read_text())
    use = dec["season_calibration"]["adopt"]
    for f in sorted(MODELS.glob("sevenhills_h*_*.json")):
        spec = json.loads(f.read_text())
        spec["use_season_cal"] = use
        f.write_text(json.dumps(spec))
    print("season-aware calibration", "ON" if use else "OFF (rule not met)", flush=True)


if __name__ == "__main__":
    {"run": run, "adopt": adopt}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
