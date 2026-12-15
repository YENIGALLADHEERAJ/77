"""Does pooling help a country with few labels? A pre-specified leave-country-out transfer test.

Design, fixed and committed to git before any model was fitted (15 Dec 2026). Approved proposal:
docs/STAGE_B.md. Where this docstring is more specific than the proposal, or differs from it, the
difference is listed under "Clarifications" and was decided before any result existed.

  Question   For a country excluded from training, how do skill and calibration change as the number of
             its own labelled events grows (N = 0, 10, 30, 100, 300), for a model pooled from other countries?
  Unit       0.5 degree cell x issue day, horizon H = 3, label = a catalogued rainfall-triggered landslide in
             the cell during days t ... t+2, negatives only in monitored cell-years, NOAA CPC rain observed to
             t-2. No rain forecast. Exactly the world layer (world/pipeline.py), including CFG.
  Features   The full world set feature_list(3, False), for every method.
  Targets    Every country with at least 300 catalogued label cell-days in 2006-2023 (TARGET_MIN_EVENTS),
             fixed by `targets()` and written to outputs/world/transfer_targets.csv. India is the headline.
  Time       Pooled training: other countries, years 2009-2012, 30-day purge (as _train_frame).
             Local adaptation data: target country, same years and purge.
             Test: target country, 2013-2018 (the catalogue is nearly empty afterwards). Identical rows for every
             method. Nothing dated after 2012 reaches any model: see Clarifications 1.
  Methods    climatology   cell x month rate from the adaptation set (N = 0: from the pooled set)
             rain_rule     logistic regression on log1p(r3) and log1p(r30), fitted on the adaptation set
             local         SevenHillsEnsemble (published CFG) on the adaptation set only
             local_tuned   as local but min_child_samples = 20, so that small samples can be fitted
             pooled0       the pooled model, no local data (N = 0 only)
             pooled_recal  pooled model, then isotonic recalibration fitted on the adaptation set
             pooled_tune   pooled model, each bag continued for 50 trees at learning rate 0.01 and
                           min_child_samples 20 on the adaptation set; pooled Platt scaling kept
  Sweep      N in {0, 10, 30, 100, 300} events; REPEATS = 10 random draws per N > 0; an N above the events the
             target has in 2009-2012 is skipped, not padded.
  Metrics    PR-AUC (primary), ROC-AUC, Brier score, Brier skill vs the climatology method, expected calibration
             error (equal-count bins, metrics.ece). Paired block bootstrap over cell x month blocks, B = 100,
             differences on identical test rows, averaged over the repeats within each resample.

  H1 skill       In India at N = 30 and at N = 100: let LB be whichever of local / local_tuned has the higher
                 mean PR-AUC over the repeats, and let A be pooled_recal and pooled_tune in turn. H1 is
                 supported if for at least one A the 97.5% bootstrap interval of PR-AUC(A) - PR-AUC(LB) lies
                 above zero at BOTH N values (two contrasts, Bonferroni).
  H2 calibration In India at N = 100: ECE(pooled_recal) - ECE(pooled0) has a 95% interval below zero.
  H3 breadth     H1's rule, applied to each other target that has at least 100 adaptation events, holds in at
                 least half of them. If India passes and fewer do, the result is reported as India-specific.
  Null outcome   If H1 fails it is reported as a negative result with the full sweep. Nothing is re-tuned.

Clarifications (decided before any result, after reading the data and the code):
  1. The world dataset's rain climatology (clim_day, clim_30, clim_annual, r7_anom, r30_anom) used the years
     2006-2015, so rows dated 2009-2012 and test rows 2013-2015 saw rain from after the 2012 cut-off. This test
     rebuilds the features with the climatology fixed to 2006-2012 (dataset_clim2012.parquet, `dataset`
     command), keeping the proposal's rule that nothing after 2012 reaches a model. Rain only, no labels.
  2. "N events drawn at random" would delete or relabel the neighbouring rows of every unselected event and bias
     the local base rate low, corrupting the calibration test. A small record is emulated instead by giving the
     adaptation set a random subset of the target's cells, all their rows, added in random order until they
     hold at least N events (cell-days in 2009-2012). The reported N is the events actually held.
  3. Dropped for cost, and not used by any hypothesis: method 7 (local-weight mixing). REPEATS is 10, not 20.
  4. Added, making H1 harder: local_tuned, so that the baseline is not a strawman of an untuned model.
  5. The pooled set uses the target's neighbours across borders (cells are 0.5 degrees); leave-country-out is not
     leave-region-out, and transfer to a neighbouring country is optimistic. Stated, not corrected.
  6. Monitored cell-years use the event record up to the year before, as in the published pipeline; for test
     years 2014-2018 that record includes earlier test-period events. It defines which rows exist, identically
     for every method, and no model is trained on it.
  7. A fitted model with fewer than 5 positive training rows predicts the adaptation base rate (no fit).
     Platt scaling inside SevenHillsEnsemble is skipped if the last adaptation year has fewer than 3 positives.

    python -m sevenhills.world.transfer_test dataset   # build dataset_clim2012.parquet (rain climatology 2006-2012)
    python -m sevenhills.world.transfer_test targets    # availability table and target list
    python -m sevenhills.world.transfer_test run        # the sweep; writes outputs/world/transfer_*.{csv,json}
"""
from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import replace

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ..metrics import brier, ece, pr_auc, roc_auc
from ..models import Climatology, SevenHillsEnsemble
from . import features as wfeatures
from .features import build_rows, feature_list, monotone
from .grid import WORLD, build_cells
from .labels import eligible_cell_years, label_rows, load_events
from .pipeline import CFG, FIRST_YEAR, LAST_YEAR, H, NEG_RATE, OUT, PURGE_DAYS, _train_frame
from .rain import load_rain

DATASET2 = WORLD / "dataset_clim2012.parquet"
CLIM_YEARS_2012 = (2006, 2012)
ADAPT_YEARS = (2009, 2012)
TEST_YEARS = tuple(range(2013, 2019))
NS = (0, 10, 30, 100, 300)
REPEATS = 10
TARGET_MIN_EVENTS = 300
MIN_ADAPT_EVENTS_H3 = 100
MIN_POS = 5
BOOT = 100
Y = f"y_{H}"
COLS = feature_list(H, False)
CUT = pd.Timestamp(f"{ADAPT_YEARS[1] + 1}-01-01") - pd.Timedelta(days=PURGE_DAYS)   # first excluded adaptation day


# ---------------------------------------------------------------------------------------------- data
def build_dataset2(force: bool = False) -> pd.DataFrame:
    """The world dataset with the rain climatology restricted to 2006-2012 (Clarification 1)."""
    if DATASET2.exists() and not force:
        return pd.read_parquet(DATASET2)
    t0 = time.time()
    events, cells = load_events(), build_cells()
    R, D, cids = load_rain()
    elig = eligible_cell_years(events, range(FIRST_YEAR, LAST_YEAR + 1))
    parts = []
    for yr, g in elig.groupby("year"):
        days = pd.date_range(f"{yr}-01-01", f"{yr}-12-31", freq="D")
        parts.append(pd.DataFrame({"cell": np.repeat(g["cell"].values, len(days)), "date": np.tile(days.values, len(g))}))
    rows = label_rows(pd.concat(parts, ignore_index=True), events, horizons=(1, 3, 7))
    saved = wfeatures.CLIM_YEARS
    wfeatures.CLIM_YEARS = CLIM_YEARS_2012
    try:
        df = build_rows(R, D, cids, cells, rows, horizons=(1, 3, 7))
    finally:
        wfeatures.CLIM_YEARS = saved
    df["year"] = df["date"].dt.year
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    df.to_parquet(DATASET2)
    print(f"dataset2 {df.shape} in {time.time() - t0:.0f}s; positives {Y}={int(df[Y].sum())}", flush=True)
    return df


def load_frame() -> pd.DataFrame:
    df = build_dataset2()
    cells = pd.read_parquet(WORLD / "cells.parquet")[["cell", "iso3"]]
    return df.merge(cells, on="cell", how="left")


def adapt_events(events: pd.DataFrame, cells_iso: pd.DataFrame, iso: str) -> pd.DataFrame:
    """Catalogued cell-days of `iso` inside the adaptation window (before the purge cut)."""
    e = events.merge(cells_iso, on="cell", how="left")
    e = e[(e["iso3"] == iso) & (e["date"] >= f"{ADAPT_YEARS[0]}-01-01") & (e["date"] < CUT)]
    return e[["cell", "date"]]


def availability(df: pd.DataFrame, events: pd.DataFrame, cells_iso: pd.DataFrame) -> pd.DataFrame:
    e = events.merge(cells_iso, on="cell", how="left").assign(year=lambda x: x["date"].dt.year)
    rows = []
    for iso, g in e.groupby("iso3"):
        a = g[(g["year"] >= ADAPT_YEARS[0]) & (g["date"] < CUT)]
        t = g[g["year"].isin(TEST_YEARS)]
        d = df[df["iso3"] == iso]
        rows.append({"iso3": iso, "events_2006_2023": len(g), "events_adapt": len(a), "events_test": len(t),
                     "test_rows": int(d["year"].isin(TEST_YEARS).sum()),
                     "test_positive_rows": int(d.loc[d["year"].isin(TEST_YEARS), Y].sum())})
    return pd.DataFrame(rows).sort_values("events_2006_2023", ascending=False)


def targets(av: pd.DataFrame) -> list[str]:
    return av.loc[av["events_2006_2023"] >= TARGET_MIN_EVENTS, "iso3"].tolist()


# ------------------------------------------------------------------------------------------- frames
def pooled_frame(df: pd.DataFrame, iso: str, rng) -> pd.DataFrame:
    """Other countries, adaptation years only, purged (the same sampler as the published pipeline)."""
    other = df[(df["iso3"] != iso) & (df["year"] <= ADAPT_YEARS[1])]
    return _train_frame(other, ADAPT_YEARS[1] + 1, Y, rng)


def test_frame(df: pd.DataFrame, iso: str) -> pd.DataFrame:
    return df[(df["iso3"] == iso) & df["year"].isin(TEST_YEARS) & df[Y].notna()]


def draw_cells(ev: pd.DataFrame, n: int, rng) -> tuple[list, int]:
    """Random cells, added until they hold >= n adaptation events (Clarification 2). Returns cells, events held."""
    if n == 0:
        return [], 0
    per = ev.groupby("cell").size()
    order = rng.permutation(per.index.values)
    chosen, held = [], 0
    for c in order:
        chosen.append(c)
        held += int(per[c])
        if held >= n:
            return chosen, held
    return chosen, held


def adaptation_frame(df: pd.DataFrame, iso: str, cells: list, rng) -> pd.DataFrame:
    tgt = df[(df["iso3"] == iso) & df["cell"].isin(cells) & (df["year"] <= ADAPT_YEARS[1])]
    return _train_frame(tgt, ADAPT_YEARS[1] + 1, Y, rng) if len(tgt) else tgt.assign(w=np.float32(1))


# ------------------------------------------------------------------------------------------ methods
class Constant:
    """Base-rate predictor used when a model cannot be fitted (Clarification 7)."""

    def __init__(self, rate: float):
        self.rate = float(rate)

    def predict(self, df):
        return np.full(len(df), self.rate)


def _rate(tr: pd.DataFrame) -> float:
    w = tr["w"].values
    return float((w * tr[Y].values).sum() / max(w.sum(), 1e-9)) if len(tr) else 0.0


def _npos(tr: pd.DataFrame) -> int:
    return int(tr[Y].sum()) if len(tr) else 0


def fit_ensemble(tr: pd.DataFrame, cfg=CFG):
    if _npos(tr) < MIN_POS:
        return Constant(_rate(tr))
    last = tr["year"].max()
    ok = tr["year"].nunique() >= 3 and int(tr.loc[tr["year"] == last, Y].sum()) >= 3
    return SevenHillsEnsemble(COLS, cfg, calibrate=ok, monotone=monotone(COLS)).fit(tr, Y, weight="w")


class _Rule:
    def __init__(self, m):
        self.m = m

    def predict(self, d):
        return self.m.predict_proba(np.log1p(d[["r3", "r30"]].clip(lower=0).values))[:, 1]


def fit_rain_rule(tr: pd.DataFrame):
    if _npos(tr) < MIN_POS:
        return Constant(_rate(tr))
    X = np.log1p(tr[["r3", "r30"]].clip(lower=0).values)
    m = LogisticRegression(C=1.0, max_iter=500).fit(X, tr[Y].values, sample_weight=tr["w"].values)
    return _Rule(m)


def recalibrate(pooled, tr: pd.DataFrame):
    """Isotonic map fitted on the adaptation set; ties broken by the original score (Clarification: ranking kept)."""
    if _npos(tr) < MIN_POS:
        return lambda p: p
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(pooled.predict(tr), tr[Y].values,
                                                                             sample_weight=tr["w"].values)
    return lambda p: (1 - 1e-6) * iso.predict(p) + 1e-6 * np.asarray(p)   # stays in [0, 1]; ties broken by the score


def tune(pooled: SevenHillsEnsemble, tr: pd.DataFrame):
    if _npos(tr) < MIN_POS:
        return pooled
    out = copy.copy(pooled)
    out.bags_ = []
    for m in pooled.bags_:
        n = lgb.LGBMClassifier(**m.get_params())
        n.set_params(n_estimators=50, learning_rate=0.01, min_child_samples=20)
        n.fit(tr[COLS], tr[Y].values, sample_weight=tr["w"].values, init_model=m.booster_)
        out.bags_.append(n)
    return out


# ---------------------------------------------------------------------------------------- scoring
def metrics_row(y: np.ndarray, p: np.ndarray, p_ref: np.ndarray) -> dict:
    b, b_ref = brier(y, p), brier(y, p_ref)
    return {"PR_AUC": pr_auc(y, p), "ROC_AUC": roc_auc(y, p), "Brier": b,
            "BSS": float(1 - b / b_ref) if b_ref > 0 else np.nan, "ECE": ece(y, p)}


def paired_boot(te: pd.DataFrame, preds_a: list, preds_b: list, fn, n: int = BOOT, seed: int = 0):
    """Block bootstrap (cell x month) of mean-over-repeats fn(A) - fn(B) on identical rows.
    Returns the point estimate and the bootstrap values (intervals are taken by the caller)."""
    y = te[Y].values
    blocks = te.groupby(["cell", te["date"].dt.to_period("M")], sort=False).ngroup().values
    order = np.argsort(blocks, kind="stable")
    parts = np.split(order, np.flatnonzero(np.diff(blocks[order])) + 1)
    rng = np.random.default_rng(seed)

    def diff(idx):
        return float(np.mean([fn(y[idx], a[idx]) - fn(y[idx], b[idx]) for a, b in zip(preds_a, preds_b)]))

    est = diff(np.arange(len(y)))
    vals = []
    for _ in range(n):
        idx = np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))])
        vals.append(diff(idx))
    return est, np.asarray(vals)


def interval(vals: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def run_target(df, events, cells_iso, iso: str, rows: list, contrasts: list) -> None:
    t0 = time.time()
    rng = np.random.default_rng(100 + sum(map(ord, iso)))
    te = test_frame(df, iso)
    y = te[Y].values
    pooled_tr = pooled_frame(df, iso, rng)
    pooled = fit_ensemble(pooled_tr)
    p_pool = pooled.predict(te)
    clim0 = Climatology(unit="cell", group="continent").fit(pooled_tr, Y, weight="w")
    p_ref0 = clim0.predict(te)
    rows.append({"iso3": iso, "N": 0, "held": 0, "rep": 0, "method": "pooled0", **metrics_row(y, p_pool, p_ref0)})
    rows.append({"iso3": iso, "N": 0, "held": 0, "rep": 0, "method": "climatology", **metrics_row(y, p_ref0, p_ref0)})
    ev = adapt_events(events, cells_iso, iso)
    print(f"{iso}: test rows {len(te):,} pos {int(y.sum())}, adaptation events {len(ev)} "
          f"(pooled fit {time.time() - t0:.0f}s)", flush=True)
    for n in NS[1:]:
        if n > len(ev):
            print(f"  N={n}: skipped (only {len(ev)} adaptation events)", flush=True)
            continue
        keep = {m: [] for m in ("local", "local_tuned", "pooled_recal", "pooled_tune")}
        for rep in range(REPEATS):
            cells, held = draw_cells(ev, n, rng)
            tr = adaptation_frame(df, iso, cells, rng)
            clim = Climatology(unit="cell", group="continent").fit(tr, Y, weight="w") if _npos(tr) else clim0
            p_ref = clim.predict(te)
            P = {"climatology": p_ref,
                 "rain_rule": fit_rain_rule(tr).predict(te),
                 "local": fit_ensemble(tr).predict(te),
                 "local_tuned": fit_ensemble(tr, replace(CFG, min_child_samples=20)).predict(te),
                 "pooled_recal": recalibrate(pooled, tr)(p_pool),
                 "pooled_tune": tune(pooled, tr).predict(te)}
            for m, p in P.items():
                rows.append({"iso3": iso, "N": n, "held": held, "rep": rep, "method": m, **metrics_row(y, p, p_ref)})
                if m in keep:
                    keep[m].append(p.astype(np.float32))
        if n in (30, 100):
            mean_pr = {m: np.mean([pr_auc(y, p) for p in keep[m]]) for m in ("local", "local_tuned")}
            lb = max(mean_pr, key=mean_pr.get)
            for a in ("pooled_recal", "pooled_tune"):
                est, vals = paired_boot(te, keep[a], keep[lb], pr_auc)
                (lo, hi), (lo2, hi2) = interval(vals, 0.95), interval(vals, 0.975)
                contrasts.append({"iso3": iso, "N": n, "contrast": f"PR_AUC {a} - {lb}", "est": est,
                                  "lo_975": lo2, "hi_975": hi2, "lo_95": lo, "hi_95": hi})
        if n == 100:
            ref = [pooled.predict(te)] * REPEATS
            est, vals = paired_boot(te, keep["pooled_recal"], ref, ece)
            lo, hi = interval(vals, 0.95)
            contrasts.append({"iso3": iso, "N": n, "contrast": "ECE pooled_recal - pooled0", "est": est,
                              "lo_95": lo, "hi_95": hi})
        print(f"  N={n}: done ({time.time() - t0:.0f}s elapsed)", flush=True)


def decide(contrasts: pd.DataFrame, av: pd.DataFrame, tgts: list) -> dict:
    def h1(iso: str) -> bool | None:
        c = contrasts[(contrasts["iso3"] == iso) & contrasts["contrast"].str.startswith("PR_AUC")]
        if not {30, 100} <= set(c["N"]):
            return None
        return any(all(((c["contrast"].str.contains(a)) & (c["N"] == n) & (c["lo_975"] > 0)).any() for n in (30, 100))
                   for a in ("pooled_recal", "pooled_tune"))
    ece_c = contrasts[(contrasts["iso3"] == "IND") & (contrasts["contrast"] == "ECE pooled_recal - pooled0")]
    others = [t for t in tgts if t != "IND" and int(av.loc[av["iso3"] == t, "events_adapt"].iloc[0]) >= MIN_ADAPT_EVENTS_H3]
    res = {t: h1(t) for t in others}
    tested = [v for v in res.values() if v is not None]
    return {"H1_india": h1("IND"), "H2_india": bool(len(ece_c) and ece_c["hi_95"].iloc[0] < 0),
            "H3_others": res, "H3_supported": bool(tested and sum(tested) >= len(tested) / 2 and len(tested) > 0)}


def main(args: list[str]) -> None:
    cmd = args[0] if args else "run"
    if cmd == "dataset":
        build_dataset2(force=True)
        return
    df = load_frame()
    events, cells_iso = load_events(), pd.read_parquet(WORLD / "cells.parquet")[["cell", "iso3"]]
    av = availability(df, events, cells_iso)
    tgts = targets(av)
    av.assign(target=av["iso3"].isin(tgts)).to_csv(OUT / "transfer_targets.csv", index=False)
    print(av.head(14).to_string(index=False), "\ntargets:", tgts, flush=True)
    if cmd == "targets":
        return
    rows, contrasts = [], []
    for iso in (["IND"] + [t for t in tgts if t != "IND"]):
        run_target(df, events, cells_iso, iso, rows, contrasts)
        pd.DataFrame(rows).to_csv(OUT / "transfer_scores.csv", index=False)
        pd.DataFrame(contrasts).to_csv(OUT / "transfer_contrasts.csv", index=False)
    dec = decide(pd.DataFrame(contrasts), av, tgts)
    (OUT / "transfer_decision.json").write_text(json.dumps(dec, indent=2, default=lambda o: bool(o)))
    print(json.dumps(dec, indent=2, default=lambda o: bool(o)))


if __name__ == "__main__":
    main(sys.argv[1:])
