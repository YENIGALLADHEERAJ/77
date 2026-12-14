"""Build the Seven Hills world risk map (self-contained HTML, works offline)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from shapely.geometry import shape

from .. import config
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


def build() -> str:
    cells = build_cells().set_index("cell")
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
    }
    if "level" in today.columns:
        data["lv"] = today["level"].astype(int).tolist()
        data["thresholds"] = meta.get("thresholds")
    for name in ("scores", "leave_continent_out"):
        p = OUT / f"{name}.csv"
        if p.exists():
            data[name] = json.loads(pd.read_csv(p).to_json(orient="records"))
    ev = load_events().merge(cells[["continent"]].reset_index(), on="cell", how="inner")
    data["label_counts"] = ev.groupby("continent").size().sort_values(ascending=False).astype(int).to_dict()
    data["n_events"] = int(len(ev))
    html = render(data)
    out = OUT / "index.html"
    out.write_text(html, encoding="utf8")
    return str(out)


if __name__ == "__main__":
    print(build())
