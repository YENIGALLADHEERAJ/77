"""Seven Hills World: dataset, forward-chaining validation, continent hold-out and today's global map.

    python -m sevenhills.world.pipeline dataset    # features + labels for all monitored cell-days
    python -m sevenhills.world.pipeline validate   # forward-chaining 2014-2021 + leave-one-continent-out
    python -m sevenhills.world.pipeline today      # antecedent-only global forecast for the latest issue day
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from .. import config
from ..alerts import choose_thresholds
from ..config import ModelConfig
from ..metrics import block_bootstrap, ece, pr_auc, roc_auc
from ..models import Climatology, SevenHillsEnsemble
from .features import build_rows, feature_list, monotone
from .grid import WORLD, build_cells
from .labels import eligible_cell_years, label_rows, load_events
from .rain import load_rain

DATASET = WORLD / "dataset.parquet"
OUT = config.OUTPUTS / "world"
OUT.mkdir(parents=True, exist_ok=True)
H = 3
FIRST_YEAR, LAST_YEAR = 2009, 2023
TEST_YEARS = tuple(range(2014, 2022))
NEG_RATE = 0.03
OPERATIONAL_TRAIN_END = 2018
PURGE_DAYS = 30
CFG = ModelConfig(n_bags=4)


def build_dataset(force: bool = False) -> pd.DataFrame:
    if DATASET.exists() and not force:
        return pd.read_parquet(DATASET)
    t0 = time.time()
    events = load_events()
    cells = build_cells()
    R, D, cids = load_rain()
    elig = eligible_cell_years(events, range(FIRST_YEAR, LAST_YEAR + 1))
    parts = []
    for Y, g in elig.groupby("year"):
        days = pd.date_range(f"{Y}-01-01", f"{Y}-12-31", freq="D")
        parts.append(pd.DataFrame({"cell": np.repeat(g["cell"].values, len(days)),
                                   "date": np.tile(days.values, len(g))}))
    rows = pd.concat(parts, ignore_index=True)
    rows = label_rows(rows, events, horizons=(1, 3, 7))
    df = build_rows(R, D, cids, cells, rows, horizons=(1, 3, 7))
    df["year"] = df["date"].dt.year
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    df.to_parquet(DATASET)
    print(f"dataset {df.shape} in {time.time() - t0:.0f}s; positives y_3={int(df['y_3'].sum())}", flush=True)
    return df


def _train_frame(df: pd.DataFrame, test_year: int, y: str, rng) -> pd.DataFrame:
    """Years < test_year (purged). Negatives subsampled at NEG_RATE (weight 1/NEG_RATE), except the last
    training year, which is kept whole so that calibration and alert thresholds see true base rates."""
    cut = pd.Timestamp(f"{test_year}-01-01") - pd.Timedelta(days=PURGE_DAYS)
    tr = df[(df["date"] < cut) & df[y].notna()]
    last = tr["year"].max()
    keep = (tr[y] == 1) | (tr["year"] == last) | (rng.random(len(tr)) < NEG_RATE)
    tr = tr[keep].copy()
    tr["w"] = np.where((tr[y] == 1) | (tr["year"] == last), 1.0, 1.0 / NEG_RATE).astype(np.float32)
    return tr


def validate(df: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    y = f"y_{H}"
    preds, imps = [], []
    for Y in TEST_YEARS:
        t0 = time.time()
        tr = _train_frame(df, Y, y, rng)
        te = df[(df["year"] == Y) & df[y].notna()]
        base = te[["cell", "date", "year", "continent", y, f"yfatal_{H}"]].rename(columns={y: "y", f"yfatal_{H}": "yfatal"})
        clim = Climatology(unit="cell", group="continent").fit(tr, y, weight="w")
        preds.append(base.assign(model="climatology", fut="none", p=clim.predict(te)))
        for fut in ("none", "perfect"):
            cols = feature_list(H, fut == "perfect")
            m = SevenHillsEnsemble(cols, CFG, monotone=monotone(cols)).fit(tr, y, weight="w")
            p, lo, hi = m.predict_interval(te)
            preds.append(base.assign(model="sevenhills", fut=fut, p=p, lo=lo, hi=hi))
            if fut == "none":
                imps.append(m.importance().rename("gain").reset_index().rename(columns={"index": "feature"}).assign(year=Y))
        print(f"  world Y={Y} train={len(tr):,} test={len(te):,} pos={int(te[y].sum())} ({time.time() - t0:.0f}s)", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(OUT / "predictions.parquet")
    pd.concat(imps).to_csv(OUT / "importance.csv", index=False)
    score_all(df)


def score_all(df: pd.DataFrame | None = None) -> None:
    P = pd.read_parquet(OUT / "predictions.parquet")
    scores(P).to_csv(OUT / "scores.csv", index=False)
    print("scores written", flush=True)
    run_loco(df)


def run_loco(df: pd.DataFrame | None = None) -> None:
    leave_continent_out(df if df is not None else build_dataset()).to_csv(OUT / "leave_continent_out.csv", index=False)


def scores(P: pd.DataFrame, n_boot: int = 60) -> pd.DataFrame:
    c = P[P["model"] == "climatology"][["cell", "date", "p"]].rename(columns={"p": "p_clim"})
    P = P.merge(c, on=["cell", "date"], how="left")
    rows = []
    groups = [("All", P)] + [(k, g) for k, g in P.groupby("continent")]
    for region, G in groups:
        for (model, fut), g in G.groupby(["model", "fut"]):
            if g["y"].sum() < 10:
                continue
            g = g.assign(month=g["date"].dt.to_period("M").astype(str))
            nb = n_boot if region == "All" else 30
            est, lo, hi = block_bootstrap(g, lambda d: pr_auc(d["y"].values, d["p"].values), ("cell", "month"), n=nb)
            bss = 1 - ((g["p"] - g["y"]) ** 2).mean() / ((g["p_clim"] - g["y"]) ** 2).mean()
            rows.append({"region": region, "model": model, "fut": fut, "n": len(g), "events": int(g["y"].sum()),
                         "base_rate": float(g["y"].mean()), "PR_AUC": est, "PR_AUC_lo": lo, "PR_AUC_hi": hi,
                         "ROC_AUC": roc_auc(g["y"], g["p"]), "BSS_vs_clim": float(bss), "ECE": ece(g["y"], g["p"]),
                         "mean_p": float(g["p"].mean())})
    return pd.DataFrame(rows)


TRANSFER_DROP = {"season_sin", "season_cos", "abs_lat"}


def leave_continent_out(df: pd.DataFrame, train_end: int = 2015, test_years=(2016, 2017, 2018)) -> pd.DataFrame:
    """Train on the other continents up to `train_end`; test the held-out continent in later years.

    Test years are 2016-2018, the last period with complete global catalogues (an earlier run on
    2019-2021 was dominated by catalogue drop-off; see docs/WORLD.md). Two pre-specified variants:
      full     - all features, including the hemisphere-adjusted calendar;
      transfer - no calendar or latitude features, only rain, rain-climatology and terrain, which are
                 physically transferable (calendar timing of the wet season differs between regions).
    Baseline: hemisphere-adjusted seasonal rate learned from the other continents.
    """
    rng = np.random.default_rng(1)
    y = f"y_{H}"
    rows = []
    for cont in ["North America", "Asia", "Europe", "South America", "Africa", "Oceania"]:
        tr = _train_frame(df[df["continent"] != cont], train_end + 1, y, rng)
        te = df[(df["continent"] == cont) & df["year"].isin(test_years) & df[y].notna()]
        if te[y].sum() < 10:
            rows.append({"continent": cont, "events": int(te[y].sum()), "note": "too few labelled events to test"})
            continue
        res = {"continent": cont, "events": int(te[y].sum()), "base_rate": float(te[y].mean())}
        for name in ("full", "transfer"):
            cols = [c for c in feature_list(H, False) if name == "full" or c not in TRANSFER_DROP]
            m = SevenHillsEnsemble(cols, ModelConfig(n_bags=2), monotone=monotone(cols)).fit(tr, y, weight="w")
            p = m.predict(te)
            res[f"PR_AUC_{name}"], res[f"ROC_AUC_{name}"] = pr_auc(te[y], p), roc_auc(te[y], p)
        key = lambda d: (np.round(np.arctan2(d["season_sin"], d["season_cos"]) / (2 * np.pi) * 12) % 12).astype(int)
        rate = tr.assign(k=key(tr), wy=tr["w"] * tr[y]).groupby("k")[["wy", "w"]].sum()
        seas = key(te).map(rate["wy"] / rate["w"]).fillna(tr[y].mean()).values
        res["PR_AUC_seasonal"], res["ROC_AUC_seasonal"] = pr_auc(te[y], seas), roc_auc(te[y], seas)
        rows.append(res)
        print(f"  LOCO {cont}: PR full {res['PR_AUC_full']:.4f} transfer {res['PR_AUC_transfer']:.4f} "
              f"seasonal {res['PR_AUC_seasonal']:.4f} | ROC full {res['ROC_AUC_full']:.3f} transfer "
              f"{res['ROC_AUC_transfer']:.3f} seasonal {res['ROC_AUC_seasonal']:.3f}", flush=True)
    return pd.DataFrame(rows)


def today(issue: str | None = None) -> pd.DataFrame:
    """Antecedent-only global forecast (no rain forecast) for every domain cell on the issue day.

    Trained on all labelled years. Observed CPC rain runs to issue-2, so the issue day is the last CPC
    day + 2. Skill varies by region; cells in regions without labels have untested skill.
    """
    df = build_dataset()
    y = f"y_{H}"
    rng = np.random.default_rng(2)
    # global catalogues are incomplete after 2018 (NASA GLC / COOLR discontinued); calibrating on a sparse
    # year would shrink every probability, so the operational model is trained and calibrated through 2018
    tr = _train_frame(df, OPERATIONAL_TRAIN_END + 1, y, rng)
    cols = feature_list(H, False)
    m = SevenHillsEnsemble(cols, CFG, monotone=monotone(cols)).fit(tr, y, weight="w")
    R, D, cids = load_rain()
    cells = build_cells()
    issue_day = pd.Timestamp(issue) if issue else D[-1] + pd.Timedelta(days=2)
    # rows need t-2 <= last observed day; extend the date index virtually by padding two NaN days
    pad = np.full((2, R.shape[1]), np.nan, dtype=np.float32)
    R2 = np.concatenate([np.asarray(R), pad])
    D2 = D.append(pd.DatetimeIndex([D[-1] + pd.Timedelta(days=1), D[-1] + pd.Timedelta(days=2)]))
    rows = pd.DataFrame({"cell": cids, "date": issue_day})
    f = build_rows(R2, D2, cids, cells, rows, horizons=(H,))
    p, lo, hi = m.predict_interval(f)
    _, yy, pp = m.calib_holdout_          # last training year, kept whole (true base rate)
    th = choose_thresholds(yy, pp)
    out = f[["cell", "date", "continent", "lat"]].assign(lon=cells.set_index("cell").loc[f["cell"], "lon"].values,
                                                       p=p, lo=lo, hi=hi, r7=f["r7"].values, r7_anom=f["r7_anom"].values)
    out["level"] = th.level(p)
    monitored = set(eligible_cell_years(load_events(), [LAST_YEAR + 1], lookback=10)["cell"])
    out["has_labels"] = out["cell"].isin(monitored)
    out.to_parquet(OUT / "today.parquet")
    meta = {"issue_day": str(issue_day.date()), "cpc_last_day": str(D[-1].date()), "cells": int(len(out)),
            "trained_through": str(tr["date"].max().date()), "horizon_days": H, "thresholds": th.__dict__,
            "cells_at_warning": int((out["level"] >= 2).sum())}
    (OUT / "today_meta.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    return out


if __name__ == "__main__":
    for stage in sys.argv[1:] or ["dataset", "validate", "today"]:
        print("==", stage, flush=True)
        if stage == "dataset":
            build_dataset(force=True)
        elif stage == "validate":
            validate(build_dataset())
        elif stage == "score":
            score_all()
        elif stage == "loco":
            run_loco()
        elif stage == "today":
            today()
