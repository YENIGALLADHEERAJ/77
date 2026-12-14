"""Build the Seven Hills world risk map (self-contained HTML, works offline)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from shapely.geometry import shape

from .. import config
from .grid import CELLS as RAW_CELLS
from .grid import COUNTRIES, build_cells
from .labels import load_events
from .page import render

OUT = config.OUTPUTS / "world"
NEPAL_PAGE = "https://claude.ai/artifact/RauGi679oxYvQnFxtidzfH"


def _countries(tol: float = 0.15):
    gj = json.loads(COUNTRIES.read_text(encoding="utf8"))
    out = []
    for f in gj["features"]:
        g = shape(f["geometry"]).simplify(tol, preserve_topology=True)
        polys = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
        rings = []
        for p in polys:
            if p.is_empty or p.area < 0.3:
                continue
            xy = np.asarray(p.exterior.coords)
            rings.append(np.round(xy, 1).ravel().tolist())
        if rings:
            out.append(rings)
    return out


LABEL_COUNTS = OUT / "label_counts.json"
FROZEN_CELLS = config.OUTPUTS / "models" / "world_cells.parquet"


def _label_counts(cells: pd.DataFrame) -> dict:
    """Catalogued events per continent. Cached so the daily job does not need the 300 MB catalogue."""
    try:
        ev = load_events().merge(cells[["continent"]].reset_index(), on="cell", how="inner")
    except FileNotFoundError:
        return json.loads(LABEL_COUNTS.read_text())
    counts = ev.groupby("continent").size().sort_values(ascending=False).astype(int).to_dict()
    out = {"label_counts": counts, "n_events": int(len(ev))}
    LABEL_COUNTS.write_text(json.dumps(out, indent=2))
    return out


def _nepal_text() -> str:
    """The September 2024 replay sentence, from the replay results (never typed by hand)."""
    f = config.OUTPUTS / "replay" / "sept2024_lead_times.csv"
    if not f.exists():
        return ""
    g = pd.read_csv(f)
    g = g[g["fut"] == "gfs"]
    if g.empty:
        return ""
    return (f"With the GFS rain forecast, Warnings covered {g['lead_days'].notna().mean():.0%} of the district-days with "
            f"reported landslides on 24–28 September, {(g['lead_days'] >= 1).mean():.0%} at least a day ahead.")


def build() -> str:
    # the daily job has only the frozen artifacts; a full checkout has the raw grid
    cells = (build_cells() if RAW_CELLS.exists() else pd.read_parquet(FROZEN_CELLS)).set_index("cell")
    today = pd.read_parquet(OUT / "today.parquet")
    meta = json.loads((OUT / "today_meta.json").read_text())
    names = sorted(cells["country"].dropna().unique().tolist())
    cidx = {n: i for i, n in enumerate(names)}
    today = today.sort_values("cell")
    data = {
        "meta": meta,
        "countries": names,
        "outline": _countries(),
        "cell": today["cell"].astype(int).tolist(),
        "p": np.round(today["p"].values, 5).tolist(),
        "lo": np.round(today["lo"].values, 5).tolist(),
        "hi": np.round(today["hi"].values, 5).tolist(),
        "r7": np.round(today["r7"].fillna(0).values, 1).tolist(),
        "anom": np.round(today["r7_anom"].fillna(0).values, 2).tolist(),
        "lab": today["has_labels"].astype(int).tolist(),
        "ci": [cidx.get(cells.at[c, "country"], -1) for c in today["cell"]],
        "nepal_page": NEPAL_PAGE,
        "nepal_text": _nepal_text(),
    }
    if "level" in today.columns:
        data["lv"] = today["level"].astype(int).tolist()
        data["thresholds"] = meta.get("thresholds")
    if "fr" in today.columns and today["fr"].notna().any():
        data["fr"] = [None if pd.isna(v) else round(float(v), 1) for v in today["fr"].values]
    if (OUT / "gefs_scores_a.csv").exists():
        data["gefs_scores"] = json.loads(pd.read_csv(OUT / "gefs_scores_a.csv").to_json(orient="records"))
    if (OUT / "gefs_decision.json").exists():
        data["gefs_decision"] = json.loads((OUT / "gefs_decision.json").read_text())
    for name in ("scores", "leave_continent_out"):
        p = OUT / f"{name}.csv"
        if p.exists():
            data[name] = json.loads(pd.read_csv(p).to_json(orient="records"))
    data.update(_label_counts(cells))
    html = render(data)
    out = OUT / "index.html"
    out.write_text(html, encoding="utf8")
    return str(out)


if __name__ == "__main__":
    print(build())
