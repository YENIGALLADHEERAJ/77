"""Global 0.5-degree analysis grid, aligned with the NOAA CPC daily precipitation grid.

A cell is part of the forecast domain if at least MIN_PRONE of its land area is moderate, high or
very high susceptibility in the NASA global landslide susceptibility map (Stanley & Kirschbaum 2017;
30 arc-second classes 1 = very low ... 5 = very high, 0 = water / no data).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import config

GLOBAL_RAW = config.RAW / "global"
SUS_TIF = GLOBAL_RAW / "susceptibility" / "global-landslide-susceptibility.tif"
COUNTRIES = GLOBAL_RAW / "naturalearth" / "ne_110m_admin_0_countries.geojson"
WORLD = config.INTERIM / "world"
WORLD.mkdir(parents=True, exist_ok=True)
CELLS = WORLD / "cells.parquet"
RES = 0.5
MIN_PRONE = 0.10


def cell_id(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Stable integer id of the 0.5-degree cell containing (lat, lon); lon in [-180, 180)."""
    i = np.floor((90.0 - np.asarray(lat)) / RES).astype(int)          # 0 at the north pole row
    j = np.floor((np.asarray(lon) + 180.0) / RES).astype(int) % 720   # 0 at the dateline
    return i * 720 + j


def cell_center(cid: np.ndarray):
    cid = np.asarray(cid)
    i, j = cid // 720, cid % 720
    return 90.0 - RES * (i + 0.5), -180.0 + RES * (j + 0.5)


def build_cells(force: bool = False) -> pd.DataFrame:
    if CELLS.exists() and not force:
        return pd.read_parquet(CELLS)
    import rasterio
    with rasterio.open(SUS_TIF) as src:
        a = src.read(1)  # int8, 15841 x 43200, top = 72N, left = 180W
        top = src.bounds.top
    rows_per = int(round(RES / (1 / 120)))  # 60 pixels per 0.5 deg
    n_rows = (a.shape[0] // rows_per) * rows_per
    a = a[:n_rows]
    ci, cj = n_rows // rows_per, a.shape[1] // rows_per
    blocks = a.reshape(ci, rows_per, cj, rows_per)
    land = (blocks >= 1) & (blocks <= 5)
    n_land = land.sum(axis=(1, 3)).astype(np.float32)
    frac = {k: ((blocks == k).sum(axis=(1, 3)) / np.maximum(n_land, 1)).astype(np.float32) for k in range(1, 6)}
    mean_cls = (sum(k * (blocks == k).sum(axis=(1, 3)) for k in range(1, 6)) / np.maximum(n_land, 1)).astype(np.float32)
    del blocks, a, land
    lat_top_row = 90.0 - top  # rows above 72N are not in the raster
    i0 = int(round(lat_top_row / RES))
    ii, jj = np.meshgrid(np.arange(ci), np.arange(cj), indexing="ij")
    cid = (ii + i0) * 720 + jj
    df = pd.DataFrame({"cell": cid.ravel(), "land_frac": (n_land / rows_per ** 2).ravel(),
                       "sus_mean": mean_cls.ravel(), **{f"sus_frac{k}": frac[k].ravel() for k in range(1, 6)}})
    df["sus_frac_prone"] = df["sus_frac3"] + df["sus_frac4"] + df["sus_frac5"]
    df["sus_frac_high"] = df["sus_frac4"] + df["sus_frac5"]
    df = df[(df["land_frac"] > 0.05) & (df["sus_frac_prone"] >= MIN_PRONE)].reset_index(drop=True)
    df["lat"], df["lon"] = cell_center(df["cell"].values)
    df = df.join(_continents(df["lat"].values, df["lon"].values))
    df.to_parquet(CELLS)
    return df


def _continents(lat, lon) -> pd.DataFrame:
    """Country and continent of each cell centre (nearest country for coastal cells)."""
    from shapely.geometry import Point, shape
    from shapely.strtree import STRtree
    gj = json.loads(COUNTRIES.read_text(encoding="utf8"))
    geoms = [shape(f["geometry"]) for f in gj["features"]]
    props = [f["properties"] for f in gj["features"]]
    tree = STRtree(geoms)
    pts = [Point(x, y) for x, y in zip(lon, lat)]
    idx = tree.nearest(pts)  # nearest geometry (0 distance if inside)
    return pd.DataFrame({"country": [props[k].get("ADMIN") for k in idx],
                         "iso3": [props[k].get("ADM0_A3") for k in idx],
                         "continent": [props[k].get("CONTINENT") for k in idx],
                         "region": [props[k].get("REGION_WB") for k in idx]})
