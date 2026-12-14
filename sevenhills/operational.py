"""Operational daily forecast: frozen models, latest inputs, alerts and CAP messages.

Issue time is the morning of day t (Nepal time). Inputs:
  * NASA POWER observations up to the last published day (about 3 days of latency).
  * Gap days between the last POWER day and t-1 are filled with the GFS model's own recent days
    (Open-Meteo `past_days`). Soil wetness is held at its last observed value. Every filled day is
    flagged. If more than MAX_GAP days are filled, the district is reported as NO DATA (fail-safe).
  * GFS forecast precipitation for t ... t+H-1 (live forecast API).
Models are trained once on all labelled years (2016-2024) with the frozen configuration used in
validation, and saved as text so the daily job does not retrain.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .alerts import NPT, Thresholds, cap_message, choose_thresholds
from .districts import load_districts, static_features
from .features import STATIC_COLS, feature_columns, obs_features
from .models import SevenHillsEnsemble
from .replay import friendly
from .weather import _get, _points, fetch_power

MODELS = config.OUTPUTS / "models"
FC = config.OUTPUTS / "forecast"
MODELS.mkdir(parents=True, exist_ok=True)
FC.mkdir(parents=True, exist_ok=True)
MAX_GAP = 5


# ------------------------------------------------------------------------------ frozen models
MONSOON = set(config.MONSOON_MONTHS)


def season_calibration(dates, y, p) -> list[float]:
    """Season-aware Platt layer on top of the global one: y ~ logit p + monsoon + monsoon * logit p,
    fitted on the calibration hold-out (the last training year) only."""
    from sklearn.linear_model import LogisticRegression
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    mo = pd.DatetimeIndex(dates).month.isin(MONSOON).astype(float)
    X = np.column_stack([z, mo, z * mo])
    lr = LogisticRegression(C=1e4, max_iter=2000).fit(X, y)
    return [float(lr.intercept_[0]), *map(float, lr.coef_[0])]


def apply_season(coefs, p, dates) -> np.ndarray:
    """Season-aware layer on calibrated probabilities `p` (n, or n x bags)."""
    c0, cz, cm, czm = coefs
    p = np.asarray(p, dtype=float)
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    mo = pd.DatetimeIndex(dates).month.isin(MONSOON).astype(float)
    mo = mo[:, None] if p.ndim == 2 else mo
    return 1 / (1 + np.exp(-(c0 + cz * z + cm * mo + czm * z * mo)))


class FrozenEnsemble:
    def __init__(self, spec: dict):
        self.cols = spec["cols"]
        self.a_, self.b_ = spec["a"], spec["b"]
        self.season_cal = spec.get("season_cal")
        self.use_season_cal = bool(spec.get("use_season_cal", False))
        self.boosters = [lgb.Booster(model_str=s) for s in spec["boosters"]]
        th = spec["thresholds_season"] if (self.use_season_cal and spec.get("thresholds_season")) else spec["thresholds"]
        self.th = Thresholds(**th)
        self.interval = tuple(spec["interval"])

    def _cal(self, p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        return 1 / (1 + np.exp(-(self.a_ * z + self.b_)))

    def predict_interval(self, df, season: bool | None = None):
        """`season`: apply the season-aware calibration layer (default: as frozen in the spec)."""
        pb = np.column_stack([self._cal(b.predict(df[self.cols])) for b in self.boosters])
        if (self.use_season_cal if season is None else season) and self.season_cal is not None:
            pb = apply_season(self.season_cal, pb, df["date"].values)
        lo, hi = np.quantile(pb, self.interval, axis=1)
        return pb.mean(axis=1), lo, hi

    def contributions(self, df):
        acc = sum(b.predict(df[self.cols], pred_contrib=True) for b in self.boosters) / len(self.boosters)
        return pd.DataFrame(acc[:, :-1], columns=self.cols, index=df.index)


def freeze(m: SevenHillsEnsemble, thresholds: Thresholds, **extra) -> dict:
    """Serialisable spec of a fitted ensemble (LightGBM text models + calibration + thresholds)."""
    return {"cols": m.cols, "a": m.a_, "b": m.b_, "interval": list(m.cfg.interval),
            "thresholds": thresholds.__dict__, "boosters": [b.booster_.model_to_string() for b in m.bags_], **extra}


def train_frozen(panel: pd.DataFrame, horizons=config.HORIZONS) -> None:
    """Train on every labelled year and save. Thresholds come from the calibration hold-out (2024)."""
    for h in horizons:
        for fut in ("gfs", "none"):
            cols = feature_columns(panel, h, fut == "gfs", config.PRODUCTS)
            tr = panel[panel[f"y_{h}"].notna()]
            m = SevenHillsEnsemble(cols).fit(tr, f"y_{h}")
            keys, yy, pp = m.calib_holdout_
            spec = freeze(m, choose_thresholds(yy, pp), h=h, fut=fut, trained_through=str(tr["date"].max().date()))
            # stored but inactive: adopted only by the pre-registered 2025-2026 hold-out rule (holdout.py)
            spec["season_cal"], spec["use_season_cal"] = season_calibration(keys["date"].values, yy, pp), False
            ps = apply_season(spec["season_cal"], pp, keys["date"].values)
            spec["thresholds_season"] = choose_thresholds(yy, ps).__dict__
            (MODELS / f"sevenhills_h{h}_{fut}.json").write_text(json.dumps(spec))
            print(f"saved h={h} fut={fut} thresholds={spec['thresholds']}", flush=True)


def load_frozen(h: int, fut: str) -> FrozenEnsemble:
    return FrozenEnsemble(json.loads((MODELS / f"sevenhills_h{h}_{fut}.json").read_text()))


# ------------------------------------------------------------------------------ latest inputs
def _power_recent(start: date, end: date) -> pd.DataFrame:
    frames = []
    for _, p in _points().iterrows():
        j = _get("https://power.larc.nasa.gov/api/temporal/daily/point", {
            "parameters": "PRECTOTCORR,GWETTOP,GWETROOT,GWETPROF", "community": "AG",
            "longitude": p.hot_lon, "latitude": p.hot_lat,
            "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"), "format": "JSON"})
        df = pd.DataFrame(j["properties"]["parameter"]).replace(-999.0, np.nan)
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df.columns = ["rain", "sm_top", "sm_root", "sm_prof"]
        df["district"] = p.district
        frames.append(df.rename_axis("date").reset_index())
    return pd.concat(frames, ignore_index=True)


def _gfs_live(past_days: int = 10, forecast_days: int = 8, batch: int = 20) -> pd.DataFrame:
    pts = _points()
    frames = []
    for i in range(0, len(pts), batch):
        chunk = pts.iloc[i:i + batch]
        js = _get("https://api.open-meteo.com/v1/forecast", {
            "latitude": ",".join(map(str, chunk.hot_lat)), "longitude": ",".join(map(str, chunk.hot_lon)),
            "daily": "precipitation_sum", "models": "gfs_seamless", "past_days": past_days,
            "forecast_days": forecast_days, "timezone": "Asia/Kathmandu"})
        js = js if isinstance(js, list) else [js]
        for (_, p), j in zip(chunk.iterrows(), js):
            d = pd.DataFrame(j["daily"]).rename(columns={"time": "date", "precipitation_sum": "gfs_rain"})
            d["date"] = pd.to_datetime(d["date"])
            d["district"] = p.district
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def assemble(issue: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (observed-weather table up to issue-1 with gap flags, GFS table, gap summary per district)."""
    hist = fetch_power()
    last_hist = hist["date"].max().date()
    recent = _power_recent(last_hist + timedelta(days=1), issue - timedelta(days=1)) if last_hist < issue - timedelta(days=1) else hist.iloc[:0]
    w = pd.concat([hist, recent], ignore_index=True).drop_duplicates(["district", "date"], keep="last")
    w = w[w["date"] < pd.Timestamp(issue)]
    gfs = _gfs_live()
    gaps = []
    out = []
    for name, g in w.groupby("district"):
        g = g.set_index("date").sort_index()
        full = pd.date_range(g.index.min(), pd.Timestamp(issue) - pd.Timedelta(days=1), freq="D")
        g = g.reindex(full)
        g["district"] = name
        last_obs = g["rain"].last_valid_index()
        filled = g.index > last_obs
        fill = gfs[gfs["district"] == name].set_index("date")["gfs_rain"]
        g.loc[filled, "rain"] = fill.reindex(g.index[filled]).values
        for c in ("sm_top", "sm_root", "sm_prof"):
            g[c] = g[c].ffill()
        n_gap = int(filled.sum())
        n_missing = int(g.loc[filled, "rain"].isna().sum())
        gaps.append({"district": name, "last_observed": str(last_obs.date()), "gap_days_filled_with_gfs": n_gap,
                     "unfilled_days": n_missing, "inputs_ok": n_gap <= MAX_GAP and n_missing == 0})
        out.append(g.rename_axis("date").reset_index())
    return pd.concat(out, ignore_index=True), gfs, pd.DataFrame(gaps)


def forecast(issue: date | None = None, horizons=config.HORIZONS) -> pd.DataFrame:
    issue = issue or datetime.now(NPT).date()
    w, gfs, gaps = assemble(issue)
    # features for issue day t are built from data shifted by one day, so add an (empty) row for t itself
    stub = pd.DataFrame({"district": w["district"].unique(), "date": pd.Timestamp(issue)})
    obs = obs_features(pd.concat([w, stub], ignore_index=True), "power")
    row = obs[obs["date"] == pd.Timestamp(issue)].copy()
    st = static_features()[["district"] + STATIC_COLS]
    row = row.merge(st, on="district").merge(load_districts()[["district", "province"]], on="district")
    doy = pd.Timestamp(issue).dayofyear
    row["doy_sin"], row["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    recs = []
    for h in horizons:
        win = pd.date_range(pd.Timestamp(issue), periods=h, freq="D")
        fw = gfs[gfs["date"].isin(win)].groupby("district")["gfs_rain"].agg(["sum", "max", "count"])
        r = row.copy()
        r[f"fut_rain_{h}"] = r["district"].map(fw["sum"])
        r[f"fut_rmax_{h}"] = r["district"].map(fw["max"])
        has_fc = r["district"].map(fw["count"]).fillna(0).eq(h)
        for fut in ("gfs", "none"):
            m = load_frozen(h, fut)
            p, lo, hi = m.predict_interval(r)
            c = m.contributions(r)
            drivers = []
            for idx in r.index:
                top = c.loc[idx][c.loc[idx] > 0].sort_values(ascending=False)
                names = []
                for col in top.index:
                    n = friendly(col)
                    if n not in names:
                        names.append(n)
                    if len(names) == 3:
                        break
                drivers.append(names)
            d = r[["district", "province"]].copy()
            d["date"], d["h"], d["fut"] = pd.Timestamp(issue), h, fut
            d["p"], d["lo"], d["hi"] = p, lo, hi
            d["level"] = m.th.level(p)
            d["drivers"] = drivers
            d["fut_rain"] = r[f"fut_rain_{h}"].values if fut == "gfs" else np.nan
            ok = d["district"].map(gaps.set_index("district")["inputs_ok"]).fillna(False).values
            if fut == "gfs":
                ok = ok & has_fc.values
            d["inputs_ok"] = ok
            d.loc[~d["inputs_ok"], ["p", "lo", "hi"]] = np.nan
            d.loc[~d["inputs_ok"], "level"] = -1  # -1 = NO DATA, rendered as "treat as elevated"
            d["y"], d["yfatal"] = np.nan, np.nan
            recs.append(d)
    out = pd.concat(recs, ignore_index=True)
    out.to_parquet(FC / "latest.parquet")
    gaps.to_csv(FC / "input_gaps.csv", index=False)
    _write_cap(out, issue)
    meta = {"issued": str(issue), "generated_at": datetime.now(NPT).isoformat(timespec="minutes"),
            "inputs": gaps.to_dict("records")}
    (FC / "latest_meta.json").write_text(json.dumps(meta, indent=2))
    return out


def _write_cap(out: pd.DataFrame, issue: date):
    cap_dir = FC / "cap"
    cap_dir.mkdir(exist_ok=True)
    for f in cap_dir.glob("*.xml"):
        f.unlink()
    issued = datetime(issue.year, issue.month, issue.day, 6, 0, tzinfo=NPT)
    sel = out[(out["fut"] == "gfs") & (out["level"] >= 2)]
    for _, r in sel.iterrows():
        xml = cap_message(r["district"], int(r["level"]), r["p"], r["lo"], r["hi"], int(r["h"]), issued, r["drivers"])
        (cap_dir / f"{r['district'].replace(' ', '_')}_h{int(r['h'])}.xml").write_text(xml, encoding="utf8")
