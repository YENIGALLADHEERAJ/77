"""Weather inputs, cached per district.

Products (all keyless):
  * power  - NASA POWER (MERRA-2): PRECTOTCORR precipitation, GWETTOP / GWETROOT / GWETPROF soil wetness.
             Daily in local solar time. Complete 2001 -> present. Primary forcing.
  * era5   - ECMWF ERA5 via Open-Meteo archive: precipitation and soil moisture. Secondary forcing.
             Open-Meteo weights calls by location x days, so this is fetched incrementally (resumable).
  * gfs    - NOAA GFS forecasts *as issued*, via Open-Meteo previous-runs API (2021+): for a forecast
             valid on day t+j, made on issue day t, we use `precipitation_previous_day{j+1}`, i.e. the run
             initialised at least (j+1) x 24 h before every valid hour, which is guaranteed to exist at t.

NOT used: CHIRPS daily. Its daily values are rescaled to pentad totals, so "yesterday's" value
already contains rainfall from the next few days. That is silent leakage for a forecaster.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

from . import config
from .districts import static_features

WX = config.INTERIM / "weather"
WX.mkdir(parents=True, exist_ok=True)
_session = requests.Session()
_session.headers["User-Agent"] = "SevenHills-research/0.1"


def _get(url: str, params: dict, tries: int = 6) -> dict:
    for k in range(tries):
        r = _session.get(url, params=params, timeout=180)
        if r.status_code == 429:
            msg = r.text[:200]
            if "Daily" in msg or "daily" in msg:
                raise RuntimeError(f"daily quota reached: {msg}")
            time.sleep(min(60 * (k + 1), 300))
            continue
        if r.status_code >= 500:
            time.sleep(10 * (k + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"failed after {tries} tries: {url}")


def _points() -> pd.DataFrame:
    s = static_features()
    return s[["district", "hot_lon", "hot_lat"]]


# ---------------------------------------------------------------- NASA POWER (MERRA-2)
def fetch_power(end: str = "2026-11-30") -> pd.DataFrame:
    out = WX / "power.parquet"
    if out.exists():
        return pd.read_parquet(out)
    frames = []
    for _, p in _points().iterrows():
        j = _get("https://power.larc.nasa.gov/api/temporal/daily/point", {
            "parameters": "PRECTOTCORR,GWETTOP,GWETROOT,GWETPROF", "community": "AG",
            "longitude": p.hot_lon, "latitude": p.hot_lat,
            "start": config.WEATHER_START.replace("-", ""), "end": end.replace("-", ""), "format": "JSON"})
        par = j["properties"]["parameter"]
        df = pd.DataFrame(par)
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df = df.replace(-999.0, np.nan)
        df.columns = ["rain", "sm_top", "sm_root", "sm_prof"]
        df["district"] = p.district
        frames.append(df.rename_axis("date").reset_index())
        time.sleep(0.5)
    w = pd.concat(frames, ignore_index=True)
    w.to_parquet(out)
    return w


# ---------------------------------------------------------------- ERA5 via Open-Meteo
ERA5_PERIODS = [("2015-10-01", "2024-12-31"), ("2026-03-01", "2026-11-30")]


def fetch_era5(batch: int = 4) -> pd.DataFrame | None:
    """Resumable: one parquet per district. Returns the full table once every district is cached."""
    d = WX / "era5"
    d.mkdir(exist_ok=True)
    pts = _points()
    todo = [p for _, p in pts.iterrows() if not (d / f"{p.district}.parquet").exists()]
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        per = {p.district: [] for p in chunk}
        for start, end in ERA5_PERIODS:
            js = _get("https://archive-api.open-meteo.com/v1/archive", {
                "latitude": ",".join(str(p.hot_lat) for p in chunk),
                "longitude": ",".join(str(p.hot_lon) for p in chunk),
                "start_date": start, "end_date": end, "models": "era5",
                "daily": "precipitation_sum,soil_moisture_0_to_7cm_mean,soil_moisture_28_to_100cm_mean",
                "timezone": "Asia/Kathmandu"})
            js = js if isinstance(js, list) else [js]
            for p, j in zip(chunk, js):
                df = pd.DataFrame(j["daily"]).rename(columns={
                    "time": "date", "precipitation_sum": "rain", "soil_moisture_0_to_7cm_mean": "sm_top",
                    "soil_moisture_28_to_100cm_mean": "sm_root"})
                per[p.district].append(df)
        for name, parts in per.items():
            df = pd.concat(parts, ignore_index=True)
            df["date"] = pd.to_datetime(df["date"])
            df["district"] = name
            df.to_parquet(d / f"{name}.parquet")
        print(f"era5: {len(list(d.glob('*.parquet')))}/{len(pts)} districts cached", flush=True)
        time.sleep(15)
    files = sorted(d.glob("*.parquet"))
    if len(files) < len(pts):
        return None
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# ---------------------------------------------------------------- GFS as-issued forecasts
# The previous-runs archive returns values only from 2024 on (earlier years come back as nulls), so
# as-issued forecast evaluation covers the 2024 monsoon (validation) and the 2025 and 2026 monsoons
# (the sealed 2025-2026 hold-out test, sevenhills/holdout.py).
GFS_PERIODS = [("2024-05-15", "2024-10-15"), ("2025-05-15", "2025-10-15"), ("2026-05-15", "2026-10-15")]
MAX_LEAD = 7


def fetch_gfs(batch: int = 4) -> pd.DataFrame | None:
    """Daily (Nepal local date) forecast precipitation by lead: columns fc_lead1 ... fc_lead7.

    fc_lead{k} on valid date D = total precipitation for D from runs initialised >= k days earlier.
    """
    d = WX / "gfs"
    d.mkdir(exist_ok=True)
    pts = _points()

    def covers(f) -> bool:  # a cached district counts only if it holds every period in GFS_PERIODS
        if not f.exists():
            return False
        dates = set(pd.read_parquet(f, columns=["date"])["date"].dt.normalize())
        return all(pd.Timestamp(a) in dates and pd.Timestamp(b) in dates for a, b in GFS_PERIODS)

    todo = [p for _, p in pts.iterrows() if not covers(d / f"{p.district}.parquet")]
    hourly = ",".join(f"precipitation_previous_day{k}" for k in range(1, MAX_LEAD + 1))
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        per = {p.district: [] for p in chunk}
        for start, end in GFS_PERIODS:
            js = _get("https://previous-runs-api.open-meteo.com/v1/forecast", {
                "latitude": ",".join(str(p.hot_lat) for p in chunk),
                "longitude": ",".join(str(p.hot_lon) for p in chunk),
                "start_date": start, "end_date": end, "models": "gfs_seamless",
                "hourly": hourly, "timezone": "Asia/Kathmandu"})
            js = js if isinstance(js, list) else [js]
            for p, j in zip(chunk, js):
                h = pd.DataFrame(j["hourly"])
                h["date"] = pd.to_datetime(h.pop("time")).dt.normalize()
                cols = [c for c in h.columns if c.startswith("precipitation_previous_day")]
                # a day counts only if all 24 hourly values exist (min_count), otherwise NaN
                daily = h.groupby("date")[cols].sum(min_count=24)
                daily.columns = [f"fc_lead{c.rsplit('day', 1)[1]}" for c in cols]
                per[p.district].append(daily.reset_index())
        for name, parts in per.items():
            df = pd.concat(parts, ignore_index=True)
            df["district"] = name
            df.to_parquet(d / f"{name}.parquet")
        done = sum(covers(d / f"{q.district}.parquet") for _, q in pts.iterrows())
        print(f"gfs: {done}/{len(pts)} districts cover every period", flush=True)
        time.sleep(15)
    files = [d / f"{p.district}.parquet" for _, p in pts.iterrows()]
    if not all(covers(f) for f in files):
        return None
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["power", "gfs", "era5"]
    for w in which:
        try:
            {"power": fetch_power, "gfs": fetch_gfs, "era5": fetch_era5}[w]()
            print(w, "done", flush=True)
        except RuntimeError as e:
            print(w, "stopped:", e, flush=True)
