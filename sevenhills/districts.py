"""District geometry (77 post-2015 districts, OCHA COD) and static per-district features."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from shapely.geometry import Point, mapping, shape
from shapely.ops import transform

from . import config
from .labels import canonical_district

PROVINCES = {"1": "Koshi", "2": "Madhesh", "3": "Bagmati", "4": "Gandaki",
             "5": "Lumbini", "6": "Karnali", "7": "Sudurpashchim"}


@lru_cache(maxsize=1)
def load_districts() -> pd.DataFrame:
    """One row per district: name, pcode, province, shapely geometry (WGS84)."""
    gj = json.loads(config.DISTRICTS_GEOJSON.read_text(encoding="utf8"))
    rows = []
    for f in gj["features"]:
        p = f["properties"]
        geom = shape(f["geometry"]).buffer(0)
        rows.append({
            "district": canonical_district(p["DIST_EN"]),
            "pcode": p["DIST_PCODE"],
            "province": PROVINCES[str(p["ADM1_EN"])],
            "geometry": geom,
        })
    df = pd.DataFrame(rows).sort_values("district").reset_index(drop=True)
    assert df["district"].is_unique and len(df) == 77, "expected 77 unique districts"
    rp = df["geometry"].map(lambda g: g.representative_point())
    df["lon"] = rp.map(lambda p: round(p.x, 4))
    df["lat"] = rp.map(lambda p: round(p.y, 4))
    return df


def _utm45():
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", "EPSG:32645", always_xy=True).transform


def static_features(cache=config.INTERIM / "static_features.parquet") -> pd.DataFrame:
    """Per-district statistics of the BGS METEOR susceptibility map and the Copernicus DEM.

    Also returns a susceptibility-weighted "hot point" (where the most landslide-prone terrain is),
    used to sample weather where it matters rather than at the geometric centre.
    """
    if cache.exists():
        return pd.read_parquet(cache)
    import rasterio
    from rasterio.mask import mask

    from pyproj import Transformer

    d = load_districts()
    to_utm = _utm45()
    to_wgs = Transformer.from_crs("EPSG:32645", "EPSG:4326", always_xy=True).transform
    rows = []
    with rasterio.open(config.METEOR_DIR / "SusceptibilityRainfall.tif") as src:
        for _, r in d.iterrows():
            g = transform(to_utm, r["geometry"])
            arr, tr = mask(src, [mapping(g)], crop=True, filled=False)
            a = arr[0]
            valid = ~a.mask & np.isfinite(a.data) & (a.data > -1e30)
            v = a.data[valid]
            rec = {"district": r["district"], "area_km2": g.area / 1e6}
            if v.size:
                rec.update(sus_mean=float(v.mean()), sus_p90=float(np.percentile(v, 90)),
                           sus_frac_high=float((v >= 0.6).mean()), sus_frac_vhigh=float((v >= 0.8).mean()))
                # weighted hot point: centroid of top-10% susceptibility cells (UTM -> lon/lat)
                rr, cc = np.nonzero(valid & (a.data >= np.percentile(v, 90)))
                xs, ys = rasterio.transform.xy(tr, rr, cc)
                lon, lat = to_wgs(float(np.mean(xs)), float(np.mean(ys)))
                if not r["geometry"].buffer(0.02).contains(Point(lon, lat)):  # crescent-shaped district
                    lon, lat = r["lon"], r["lat"]
                rec["hot_lon"], rec["hot_lat"] = round(lon, 4), round(lat, 4)
            else:
                rec.update(sus_mean=np.nan, sus_p90=np.nan, sus_frac_high=np.nan, sus_frac_vhigh=np.nan,
                           hot_lon=r["lon"], hot_lat=r["lat"])
            rows.append(rec)
    s = pd.DataFrame(rows)
    s = s.merge(_dem_stats(d), on="district", how="left")
    s.to_parquet(cache)
    return s


def _dem_stats(d: pd.DataFrame) -> pd.DataFrame:
    """Elevation and slope statistics from Copernicus GLO-90 tiles (mosaicked on the fly)."""
    import rasterio
    from rasterio.mask import mask
    from rasterio.merge import merge

    tiles = sorted(config.DEM_DIR.glob("*.tif"))
    if not tiles:
        return pd.DataFrame({"district": d["district"]})
    srcs = [rasterio.open(t) for t in tiles]
    mosaic, tr = merge(srcs)
    meta = srcs[0].meta.copy()
    for s in srcs:
        s.close()
    meta.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=tr, count=1)
    dem = mosaic[0].astype("float32")
    # slope in degrees on the geographic grid (cell size varies with latitude)
    lat_c = tr.f + tr.e * (np.arange(dem.shape[0]) + 0.5)
    dy = abs(tr.e) * 111_320.0
    dx = (tr.a * 111_320.0 * np.cos(np.deg2rad(lat_c)))[:, None]
    gy, gx = np.gradient(dem)
    slope = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy)))
    rows = []
    from rasterio.io import MemoryFile
    with MemoryFile() as mf:
        meta.update(count=2, dtype="float32", nodata=np.nan)
        with mf.open(**meta) as ds:
            ds.write(np.stack([dem, slope.astype("float32")]))
            for _, r in d.iterrows():
                arr, _ = mask(ds, [mapping(r["geometry"])], crop=True, nodata=np.nan)
                e, s = arr[0], arr[1]
                ok = np.isfinite(e) & np.isfinite(s)
                e, s = e[ok], s[ok]
                rows.append({"district": r["district"],
                             "elev_mean": float(e.mean()) if e.size else np.nan,
                             "elev_p10": float(np.percentile(e, 10)) if e.size else np.nan,
                             "relief": float(np.percentile(e, 95) - np.percentile(e, 5)) if e.size else np.nan,
                             "slope_mean": float(s.mean()) if s.size else np.nan,
                             "slope_frac_30": float((s >= 30).mean()) if s.size else np.nan})
    return pd.DataFrame(rows)


def simplified_geojson(tolerance: float = 0.004) -> dict:
    d = load_districts()
    feats = []
    for _, r in d.iterrows():
        g = r["geometry"].simplify(tolerance, preserve_topology=True)
        feats.append({"type": "Feature", "properties": {"district": r["district"], "province": r["province"]},
                      "geometry": mapping(g)})
    return {"type": "FeatureCollection", "features": feats}
