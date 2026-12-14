"""Probabilistic and categorical verification metrics with block-bootstrap uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _safe(fn, y, p):
    y = np.asarray(y)
    if y.min() == y.max():
        return np.nan
    return float(fn(y, p))


def pr_auc(y, p):
    return _safe(average_precision_score, y, p)


def roc_auc(y, p):
    return _safe(roc_auc_score, y, p)


def brier(y, p):
    return float(brier_score_loss(y, np.clip(p, 0, 1)))


def brier_skill(y, p, p_ref):
    """BSS = 1 - BS / BS_ref (positive = better than the reference forecast)."""
    b_ref = brier(y, p_ref)
    return float(1 - brier(y, p) / b_ref) if b_ref > 0 else np.nan


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)))


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    rows = []
    for b in np.array_split(order, n_bins):
        if len(b):
            rows.append({"p_mean": p[b].mean(), "obs_freq": y[b].mean(), "n": len(b)})
    return pd.DataFrame(rows)


def contingency(y, alert) -> dict:
    y, a = np.asarray(y, bool), np.asarray(alert, bool)
    hits = int((y & a).sum()); misses = int((y & ~a).sum())
    fa = int((~y & a).sum()); cn = int((~y & ~a).sum())
    pod = hits / (hits + misses) if hits + misses else np.nan
    far = fa / (hits + fa) if hits + fa else np.nan  # false alarm RATIO
    csi = hits / (hits + misses + fa) if hits + misses + fa else np.nan
    return {"hits": hits, "misses": misses, "false_alarms": fa, "correct_neg": cn,
            "POD": pod, "FAR": far, "CSI": csi, "precision": 1 - far if far == far else np.nan,
            "alert_rate": float(a.mean())}


def summary(y, p, p_clim=None) -> dict:
    out = {"n": int(len(y)), "base_rate": float(np.mean(y)), "PR_AUC": pr_auc(y, p), "ROC_AUC": roc_auc(y, p),
           "Brier": brier(y, p), "ECE": ece(y, p)}
    if p_clim is not None:
        out["BSS_vs_clim"] = brier_skill(y, p, p_clim)
    return out


def block_bootstrap(df: pd.DataFrame, fn, block_cols=("district", "month"), n: int = 300, seed: int = 0,
                    alpha: float = 0.05) -> tuple[float, float, float]:
    """Resample whole blocks (e.g. district-months) so autocorrelated days are not treated as independent."""
    rng = np.random.default_rng(seed)
    codes = df.groupby(list(block_cols), sort=False, observed=True).ngroup().values  # vectorised block ids
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    idx_by_block = np.split(order, bounds)
    n_blocks = len(idx_by_block)
    est = fn(df)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, n_blocks, n_blocks)
        idx = np.concatenate([idx_by_block[k] for k in pick])
        v = fn(df.iloc[idx])
        if v == v:
            vals.append(v)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if vals else (np.nan, np.nan)
    return est, float(lo), float(hi)
