"""Historical disaster replays.

* Sept 2024 (rainfall-triggered, in scope): models trained ONLY on data up to Dec 2023 (with purge).
* Aug 2026 Langtang rock-ice avalanche (out of scope for a rainfall model): models trained on all
  labelled data (to Dec 2024); shown to document the blind spot honestly, not to "catch" the event.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .alerts import apply_hysteresis, choose_thresholds
from .features import feature_columns
from .models import SevenHillsEnsemble
from .validation import split, with_gfs

OUT = config.OUTPUTS / "replay"
OUT.mkdir(parents=True, exist_ok=True)

FRIENDLY = {
    "fut_rain": "forecast rain", "fut_rmax": "forecast peak-day rain", "_r1": "yesterday's rain",
    "_r3": "3-day rain", "_r7_anom": "7-day rain vs normal", "_r7": "7-day rain", "_r14": "14-day rain",
    "_r30": "30-day rain", "_r60": "60-day rain", "_r90": "90-day rain", "_rmax3": "recent peak-day rain",
    "_api": "antecedent wetness index", "_season_cum": "monsoon rain so far", "sm_root_d7": "root-zone wetting (7 d)",
    "sm_top_d7": "surface wetting (7 d)", "sm_prof_d7": "profile wetting (7 d)", "sm_root": "root-zone soil wetness",
    "sm_top": "surface soil wetness", "sm_prof": "soil profile wetness", "sus_": "landslide-prone terrain",
    "slope": "steep slopes", "relief": "relief", "elev": "elevation", "area_km2": "district size", "doy_": "season",
}


def friendly(col: str) -> str:
    for k, v in FRIENDLY.items():
        if k in col:
            return v
    return col


def _drivers(model: SevenHillsEnsemble, df: pd.DataFrame, k: int = 3) -> list[list[str]]:
    c = model.contributions(df)
    out = []
    for _, row in c.iterrows():
        top = row[row > 0].sort_values(ascending=False)
        names = []
        for col in top.index:
            n = friendly(col)
            if n not in names:
                names.append(n)
            if len(names) == k:
                break
        out.append(names)
    return out


def _replay(panel, gfs_fut, cutoff_test_year, start, end, horizons=(1, 3), products=("power",)):
    recs, meta = [], {}
    for h in horizons:
        y = f"y_{h}"
        tr, _ = split(panel, cutoff_test_year, h)
        window = panel[(panel["date"] >= start) & (panel["date"] <= end)].copy()
        for fut in ("gfs", "none"):
            cols = feature_columns(panel, h, fut != "none", products)
            m = SevenHillsEnsemble(cols).fit(tr, y)
            _, yy, pp = m.calib_holdout_
            th = choose_thresholds(yy, pp)
            meta[f"h{h}_{fut}"] = {"thresholds": th.__dict__, "train_end": str(tr["date"].max().date()),
                                   "n_train": int(len(tr))}
            df = window
            if fut == "gfs":
                if gfs_fut is None:
                    continue
                df = with_gfs(window, gfs_fut, tr, h, "power")
                if df.empty:
                    continue
            p, lo, hi = m.predict_interval(df)
            d = df[["district", "date", y, f"yfatal_{h}"]].copy()
            d["p"], d["lo"], d["hi"] = p, lo, hi
            d["level_raw"] = th.level(p)
            d = d.sort_values(["district", "date"])
            d["level"] = d.groupby("district")["level_raw"].transform(lambda s: apply_hysteresis(s))
            d["drivers"] = _drivers(m, df.loc[d.index])
            d["h"], d["fut"] = h, fut
            if "fut_rain_%d" % h in df:
                d["fut_rain"] = df.loc[d.index, f"fut_rain_{h}"].values
            recs.append(d.rename(columns={y: "y", f"yfatal_{h}": "yfatal"}))
    return pd.concat(recs, ignore_index=True), meta


def run_replays(products=None):
    panel = pd.read_parquet(config.PROCESSED / "panel.parquet")
    gpath = config.PROCESSED / "gfs_future.parquet"
    gfs = pd.read_parquet(gpath) if gpath.exists() else None
    products = products or tuple(p for p in ("power", "era5") if f"{p}_r1" in panel.columns)
    out = {}
    r24, m24 = _replay(panel, gfs, 2024, "2024-09-12", "2024-10-06", products=products)
    r26, m26 = _replay(panel, gfs, 2025, "2026-08-12", "2026-09-06", products=products)
    for name, r, m in (("sept2024", r24, m24), ("aug2026", r26, m26)):
        r.to_parquet(OUT / f"{name}.parquet")
        out[name] = m
    # observed rainfall series at the 2026 Langtang site district, for the out-of-scope panel
    w = panel[(panel["district"].isin(["Rasuwa", "Nuwakot"])) & (panel["date"].between("2026-07-15", "2026-09-06"))]
    out["aug2026_rain"] = w[["district", "date", "power_r1"]].assign(date=w["date"].dt.strftime("%Y-%m-%d")).to_dict("records")
    (OUT / "replay_meta.json").write_text(json.dumps(out, indent=2, default=str))
    _summarise(r24)
    return r24, r26


def _summarise(r):
    """Event-level check for 24-28 Sept 2024: which districts with reported landslides were warned, and how early."""
    rows = []
    for (h, fut), g in r.groupby(["h", "fut"]):
        g = g[(g["date"] >= "2024-09-24") & (g["date"] <= "2024-09-28")]
        hit = g[g["y"] == 1]
        rows.append({"h": h, "fut": fut, "positive_windows": int(len(hit)),
                     "warned(level>=2)": float((hit["level"] >= 2).mean()) if len(hit) else np.nan,
                     "watch_or_above": float((hit["level"] >= 1).mean()) if len(hit) else np.nan,
                     "false_alarm_ratio(level>=2)": float((g[g["level"] >= 2]["y"] == 0).mean()) if (g["level"] >= 2).any() else np.nan})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "sept2024_summary.csv", index=False)
    print(s.to_string())
    lt = lead_times(r)
    lt.to_csv(OUT / "sept2024_lead_times.csv", index=False)
    print(lt.groupby("fut")["lead_days"].describe())


def lead_times(r: pd.DataFrame, h: int = 3, level: int = 2) -> pd.DataFrame:
    """For each district-day with reported landslides (24-28 Sept 2024), the earliest issue day
    whose h-day forecast covered it at >= `level`. lead_days = event day - issue day (NaN = missed)."""
    events = r[(r["h"] == 1) & (r["y"] == 1) & r["date"].between("2024-09-24", "2024-09-28")][
        ["district", "date", "yfatal"]].drop_duplicates(["district", "date"])
    rows = []
    for fut, g in r[r["h"] == h].groupby("fut"):
        g = g.set_index(["district", "date"])
        for _, e in events.iterrows():
            lead = np.nan
            for k in range(h - 1, -1, -1):  # earliest issue first
                key = (e["district"], e["date"] - pd.Timedelta(days=k))
                if key in g.index and g.loc[key, "level"] >= level:
                    lead = k
                    break
            rows.append({"fut": fut, "district": e["district"], "event_date": e["date"].date(),
                         "fatal": bool(e["yfatal"]), "lead_days": lead})
    return pd.DataFrame(rows)
