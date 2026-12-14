"""Build the Seven Hills interactive risk map (one self-contained HTML file that also works offline)."""
from __future__ import annotations

import base64
import io
import json
import math

import numpy as np
import pandas as pd

from . import config
from .districts import load_districts, simplified_geojson, static_features
from .labels import load_incidents

DASH = config.OUTPUTS / "dashboard"
DASH.mkdir(parents=True, exist_ok=True)
VAL = config.OUTPUTS / "validation"
REP = config.OUTPUTS / "replay"

LON0, LON1, LAT0, LAT1 = 80.0, 88.25, 26.3, 30.5
W = 1000.0
KX = W / (LON1 - LON0)
KY = KX / math.cos(math.radians(28.4))
H = (LAT1 - LAT0) * KY


def _xy(lon, lat):
    return (lon - LON0) * KX, (LAT1 - lat) * KY


def _paths():
    gj = simplified_geojson(0.006)
    out = {}
    for f in gj["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        d = []
        for poly in polys:
            for ring in poly[:1]:
                pts = [_xy(x, y) for x, y in ring]
                d.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z")
        out[f["properties"]["district"]] = "".join(d)
    return out


def _susceptibility_png() -> str:
    """METEOR susceptibility reprojected to the map's lon/lat grid (0.0125 deg), as a PNG data URI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    res = 0.0125
    w, h = int((LON1 - LON0) / res), int((LAT1 - LAT0) / res)
    dst = np.full((h, w), np.nan, dtype="float32")
    with rasterio.open(config.METEOR_DIR / "SusceptibilityRainfall.tif") as src:
        raw = src.read(1)
        src_arr = np.where(raw < -1e30, np.nan, raw).astype("float32")  # mask float64 nodata before the cast
        reproject(src_arr, dst, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=from_bounds(LON0, LAT0, LON1, LAT1, w, h), dst_crs="EPSG:4326",
                  dst_nodata=np.nan, resampling=Resampling.average)
    v = np.clip((dst - 0.5) / 0.45, 0, 1)  # emphasise the upper half of the susceptibility range
    rgba = np.zeros((h, w, 4), dtype="float32")
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 0.36, 0.25, 0.16  # earth brown
    rgba[..., 3] = np.where(np.isfinite(dst), v ** 1.6 * 0.55, 0)
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _pack_replay(r: pd.DataFrame, districts: list[str]):
    """{variant: {p, lo, hi, lv, y, f, dr}} with arrays [date][district]."""
    names = sorted({n for ds in r["drivers"] for n in ds})
    dates = sorted(r["date"].unique())
    out = {"dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates], "drivers": names, "v": {}}
    for (h, fut), g in r.groupby(["h", "fut"]):
        g = g.set_index(["date", "district"])
        v = {k: [] for k in ("p", "lo", "hi", "lv", "y", "dr", "fr")}
        for d in dates:
            row = {k: [] for k in v}
            for dist in districts:
                if (d, dist) in g.index:
                    x = g.loc[(d, dist)]
                    num = lambda v: None if pd.isna(v) else round(float(v), 4)
                    row["p"].append(num(x["p"])); row["lo"].append(num(x["lo"]))
                    row["hi"].append(num(x["hi"])); row["lv"].append(int(x["level"]))
                    row["y"].append(None if pd.isna(x["y"]) else int(x["y"]))
                    row["dr"].append([names.index(n) for n in x["drivers"]])
                    fr = x.get("fut_rain", np.nan)
                    row["fr"].append(None if pd.isna(fr) else round(float(fr), 1))
                else:
                    for k in row:
                        row[k].append(None)
            for k in v:
                v[k].append(row[k])
        out["v"][f"h{h}_{fut}"] = v
    return out


def _observed(start, end, districts):
    inc = load_incidents()
    inc = inc[(inc["date"] >= start) & (inc["date"] <= end)]
    g = inc.groupby(["date", "district"]).agg(n=("deaths", "size"), deaths=("deaths", "sum"),
                                               missing=("missing", "sum")).reset_index()
    return [{"d": r.date.strftime("%Y-%m-%d"), "i": districts.index(r.district), "n": int(r.n),
             "k": int(r.deaths + r.missing)} for r in g.itertuples() if r.district in districts]


def _validation():
    out = {}
    for name in ("scores_all", "scores_monsoon", "scores_gfs_subset", "scores_per_year", "leave_province_out"):
        p = VAL / f"{name}.csv"
        if p.exists():
            out[name] = json.loads(pd.read_csv(p).to_json(orient="records"))
    p = VAL / "leakage_demo.json"
    if p.exists():
        out["leakage"] = json.loads(p.read_text())
    # reliability curves from the forward-chaining predictions (large, so a small copy is committed for CI)
    pp = VAL / "predictions.parquet"
    cache = VAL / "reliability.json"
    if not pp.exists() and cache.exists():
        out["reliability"] = json.loads(cache.read_text())
    if pp.exists():
        P = pd.read_parquet(pp, columns=["h", "model", "fut", "p", "y"])
        rel = {}
        for key, g in P[(P["model"] == "sevenhills")].groupby(["h", "fut"]):
            g = g.sort_values("p")
            bins = np.array_split(np.arange(len(g)), 10)
            rel[f"h{key[0]}_{key[1]}"] = [[round(float(g["p"].iloc[b].mean()), 4),
                                           round(float(g["y"].iloc[b].mean()), 4)] for b in bins]
        out["reliability"] = rel
        cache.write_text(json.dumps(rel))
    return out


def _holdout():
    """The sealed 2025-2026 test (holdout.py), next 3 days with the calibration the daily job uses."""
    need = ["holdout_scores.csv", "holdout_alerts.csv", "holdout_decision.json"]
    if not all((VAL / n).exists() for n in need):
        return None
    dec = json.loads((VAL / "holdout_decision.json").read_text())
    used = dec["season_calibration"]["adopt"]
    sc, al = pd.read_csv(VAL / "holdout_scores.csv"), pd.read_csv(VAL / "holdout_alerts.csv")
    # climatology and GFS rows are never season-calibrated; antecedent-only rows follow the adopted choice
    sc3 = sc[(sc["h"] == 3) & np.where((sc["model"] == "sevenhills") & (sc["fut"] == "none") & (sc["subset"] == "all"),
                                       sc["season_cal"] == used, ~sc["season_cal"])]
    al3 = al[(al["h"] == 3) & np.where((al["fut"] == "none") & (al["subset"] == "all"), al["season_cal"] == used, ~al["season_cal"])]
    return {"scores": json.loads(sc3.to_json(orient="records")), "alerts": json.loads(al3.to_json(orient="records")),
            "decision": dec}


def _era5_note() -> str:
    f = VAL / "era5_study.csv"
    if not f.exists():
        return "ERA5 and IMERG are planned upgrades."
    e = pd.read_csv(f)
    r = e[(e["fut"] == "none") & (e["subset"] == "all") & (e["comparison"] == "PE5 - P")]
    if len(r) and r.iloc[0]["diff_lo"] > 0:
        return "ERA5 added skill in testing and is a candidate input; IMERG is the planned upgrade."
    return "ERA5 was tested and added nothing a daily job could use; IMERG is the planned upgrade."


def _labels_for_page(districts) -> tuple[list, int]:
    """Observed incidents for the September 2024 replay and the training-label count. Cached so that the daily
    job does not have to download BIPAD."""
    cache = REP / "page_labels.json"
    try:
        obs = _observed("2024-09-12", "2024-10-12", districts)
        inc = load_incidents()
    except FileNotFoundError:
        c = json.loads(cache.read_text())
        return c["sept2024"], c["n_incidents"]
    n = int(inc["date"].between(config.PANEL_START, config.PANEL_END).sum())
    cache.write_text(json.dumps({"sept2024": obs, "n_incidents": n}))
    return obs, n


def build() -> str:
    d = load_districts()
    s = static_features().set_index("district")
    districts = list(d["district"])
    paths = _paths()
    pts = {r.district: _xy(r.lon, r.lat) for r in d.itertuples()}
    geo = [{"n": n, "pv": d.set_index("district").loc[n, "province"], "d": paths[n],
            "x": round(pts[n][0], 1), "y": round(pts[n][1], 1), "sus": round(float(s.loc[n, "sus_mean"]), 3)}
           for n in districts]
    data = {"W": W, "H": round(H, 1), "geo": geo}
    r24 = pd.read_parquet(REP / "sept2024.parquet")
    data["sept2024"] = _pack_replay(r24, districts)
    obs24, n_incidents = _labels_for_page(districts)
    data["sept2024"]["obs"] = obs24
    r26 = pd.read_parquet(REP / "aug2026.parquet")
    data["aug2026"] = _pack_replay(r26, districts)
    meta = json.loads((REP / "replay_meta.json").read_text())
    data["aug2026_rain"] = meta.get("aug2026_rain", [])
    data["meta"] = {k: v for k, v in meta.items() if k != "aug2026_rain"}
    for f in ("sept2024_summary.csv", "sept2024_lead_times.csv"):
        p = REP / f
        if p.exists():
            data[f.replace(".csv", "")] = json.loads(pd.read_csv(p).to_json(orient="records"))
    latest = config.OUTPUTS / "forecast" / "latest.parquet"
    if latest.exists():
        lf = pd.read_parquet(latest)
        data["latest"] = _pack_replay(lf, districts)
        data["latest"]["obs"] = []
        lm = json.loads((config.OUTPUTS / "forecast" / "latest_meta.json").read_text())
        last_obs = sorted({r["last_observed"] for r in lm["inputs"]})
        data["latest"]["note"] = {"issued": lm["issued"], "generated": lm["generated_at"],
                                  "last_observed": last_obs[0] if last_obs else None,
                                  "gap_max": max(r["gap_days_filled_with_gfs"] for r in lm["inputs"]),
                                  "no_data": sum(not r["inputs_ok"] for r in lm["inputs"])}
    data["val"] = _validation()
    data["holdout"] = _holdout()
    data["n_incidents"] = n_incidents
    data["era5_note"] = _era5_note()
    lsx, lsy = _xy(85.519, 28.256)  # Langtang Lirung
    data["langtang"] = {"x": round(lsx, 1), "y": round(lsy, 1)}
    from .page import render
    html = render(data, _susceptibility_png())
    out = DASH / "index.html"
    out.write_text(html, encoding="utf8")
    return str(out)
