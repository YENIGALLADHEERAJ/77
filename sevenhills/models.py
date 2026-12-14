"""Forecast models: baselines and the Seven Hills monotone gradient-boosted ensemble."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ModelConfig
from .features import monotone_constraints

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Climatology:
    """P(y | unit, month), shrunk towards the group-month rate (beta prior, strength k).

    Nepal: unit = district, group = province. World: unit = cell, group = continent.
    `weight` handles training sets whose negatives were subsampled.
    """

    def __init__(self, k: float = 50.0, unit: str = "district", group: str = "province"):
        self.k, self.unit, self.group = k, unit, group

    def fit(self, df: pd.DataFrame, y: str, weight: str | None = None):
        d = df.assign(month=df["date"].dt.month, _w=1.0 if weight is None else df[weight].values)
        d["_wy"] = d["_w"] * d[y]
        gr = d.groupby([self.group, "month"])[["_wy", "_w"]].sum()
        prov = (gr["_wy"] / gr["_w"]).rename("prov_rate")
        g = d.groupby([self.unit, self.group, "month"])[["_wy", "_w"]].sum().reset_index()
        g = g.merge(prov.reset_index(), on=[self.group, "month"], how="left")
        g["rate"] = (g["_wy"] + self.k * g["prov_rate"]) / (g["_w"] + self.k)
        self.table_ = g.set_index([self.unit, "month"])["rate"]
        self.group_table_ = prov
        self.global_ = float(d["_wy"].sum() / d["_w"].sum())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([df[self.unit], df["date"].dt.month])
        p = self.table_.reindex(idx).values
        gidx = pd.MultiIndex.from_arrays([df[self.group], df["date"].dt.month])
        p = np.where(np.isnan(p), self.group_table_.reindex(gidx).values, p)
        return np.where(np.isnan(p), self.global_, p)


def add_history_feature(tr: pd.DataFrame, te: pd.DataFrame, y: str, col: str = "hist_rate"):
    """District x month landslide base rate as a feature, without target leakage.

    Training rows get a leave-one-year-out estimate (their own year's labels are excluded);
    test rows get the estimate from all training years. Test labels are never touched.
    """
    tr = tr.copy()
    te = te.copy()
    tr[col] = np.nan
    for yr in tr["year"].unique():
        m = tr["year"] == yr
        tr.loc[m, col] = Climatology().fit(tr[~m], y).predict(tr[m])
    te[col] = Climatology().fit(tr, y).predict(te)
    return tr, te


class RainThreshold:
    """Empirical rainfall-threshold baseline (the classic event-rain vs antecedent-rain family).

    Logistic model on log event rainfall (last 3 days + forecast window) and log 30-day antecedent
    rainfall, i.e. a regional threshold line in log-rain space, nothing else.
    """

    def __init__(self, prefix: str, horizon: int, with_forecast: bool):
        self.prefix, self.h, self.wf = prefix, horizon, with_forecast

    def _x(self, df):
        ev = df[f"{self.prefix}_r3"].fillna(0)
        if self.wf:
            ev = ev + df[f"fut_rain_{self.h}"].fillna(0)
        return np.column_stack([np.log1p(ev), np.log1p(df[f"{self.prefix}_r30"].fillna(0))])

    def fit(self, df, y):
        self.m_ = LogisticRegression(C=1.0, max_iter=500).fit(self._x(df), df[y].values)
        return self

    def predict(self, df):
        return self.m_.predict_proba(self._x(df))[:, 1]


class Logistic:
    def __init__(self, cols):
        self.cols = cols

    def fit(self, df, y):
        x = df[self.cols]
        self.med_ = x.median()
        self.m_ = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
        self.m_.fit(x.fillna(self.med_).values, df[y].values)
        return self

    def predict(self, df):
        return self.m_.predict_proba(df[self.cols].fillna(self.med_).values)[:, 1]


class SevenHillsEnsemble:
    """Bagged LightGBM with physically-motivated monotone constraints.

    * Each bag is trained on a bootstrap sample of *years* (block bootstrap), so the spread of the
      ensemble reflects year-to-year regime and reporting variability, not just row noise.
    * Probabilities are re-calibrated (Platt scaling on the logit) using a time-forward fit: an inner
      model trained on years < Y-1 is scored on year Y-1. No test-year information is used.
    """

    def __init__(self, cols: list[str], cfg: ModelConfig = ModelConfig(), calibrate: bool = True,
                 monotone: list[int] | None = None):
        self.cols, self.cfg, self.calibrate = cols, cfg, calibrate
        self.monotone = monotone if monotone is not None else monotone_constraints(cols)

    def _params(self, seed):
        c = self.cfg
        return dict(objective="binary", num_leaves=c.num_leaves, learning_rate=c.learning_rate,
                    n_estimators=c.n_estimators, min_child_samples=c.min_child_samples,
                    colsample_bytree=c.feature_fraction, subsample=c.bagging_fraction, subsample_freq=1,
                    reg_lambda=c.reg_lambda, monotone_constraints=self.monotone,
                    monotone_constraints_method="advanced", random_state=seed, verbose=-1, n_jobs=-1)

    def _fit_bags(self, df, y, n_bags, weight=None):
        years = np.array(sorted(df["year"].unique()))
        rng = np.random.default_rng(self.cfg.seed)
        bags = []
        for b in range(n_bags):
            pick = rng.choice(years, size=len(years), replace=True) if n_bags > 1 else years
            parts = [df[df["year"] == yr] for yr in pick]
            d = pd.concat(parts, ignore_index=True)
            m = lgb.LGBMClassifier(**self._params(self.cfg.seed + b))
            m.fit(d[self.cols], d[y].values, sample_weight=None if weight is None else d[weight].values)
            bags.append(m)
        return bags

    def fit(self, df: pd.DataFrame, y: str, weight: str | None = None):
        """`weight`: optional column of sample weights (e.g. 1/sampling-rate for subsampled negatives)."""
        self.a_, self.b_ = 1.0, 0.0
        last = df["year"].max()
        if self.calibrate and df["year"].nunique() >= 3:
            inner = self._fit_bags(df[df["year"] < last], y, 1, weight)[0]
            hold = df[df["year"] == last]
            w = None if weight is None else hold[weight].values
            z = _logit(inner.predict_proba(hold[self.cols])[:, 1]).reshape(-1, 1)
            pl = LogisticRegression(C=1e4, max_iter=1000).fit(z, hold[y].values, sample_weight=w)
            self.a_, self.b_ = float(pl.coef_[0, 0]), float(pl.intercept_[0])
            keys = [c for c in ("district", "cell", "date") if c in hold.columns]
            self.calib_holdout_ = (hold[keys].copy(), hold[y].values, self._cal(inner.predict_proba(hold[self.cols])[:, 1]))
            self.calib_weights_ = w
        self.bags_ = self._fit_bags(df, y, self.cfg.n_bags, weight)
        return self

    def _cal(self, p):
        return 1 / (1 + np.exp(-(self.a_ * _logit(p) + self.b_)))

    def predict_bags(self, df) -> np.ndarray:
        return np.column_stack([self._cal(m.predict_proba(df[self.cols])[:, 1]) for m in self.bags_])

    def predict(self, df) -> np.ndarray:
        return self.predict_bags(df).mean(axis=1)

    def predict_interval(self, df):
        pb = self.predict_bags(df)
        lo, hi = np.quantile(pb, self.cfg.interval, axis=1)
        return pb.mean(axis=1), lo, hi

    def contributions(self, df) -> pd.DataFrame:
        """Mean SHAP-style contributions (LightGBM pred_contrib) in log-odds, averaged over bags."""
        acc = None
        for m in self.bags_:
            c = m.booster_.predict(df[self.cols], pred_contrib=True)
            acc = c if acc is None else acc + c
        acc = acc / len(self.bags_)
        return pd.DataFrame(acc[:, :-1], columns=self.cols, index=df.index)

    def importance(self) -> pd.Series:
        imp = sum(pd.Series(m.booster_.feature_importance("gain"), index=self.cols) for m in self.bags_)
        return (imp / imp.sum()).sort_values(ascending=False)
