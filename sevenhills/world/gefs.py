"""GEFSv12 control-run rain forecasts on the world grid (NOAA, AWS Open Data, keyless).

  reforecast   noaa-gefs-retrospective: GEFSv12/reforecast/{Y}/{YMD}00/c00/Days:1-10/apcp_sfc_{YMD}00_c00.grib2
               00 UTC runs every day of 2000-2019, made with the GEFSv12 model that became NOAA's operational
               ensemble on 23 Sep 2020. A long record from one fixed model, the standard way to train and test
               statistical post-processing of forecasts (MOS).
  operational  noaa-gefs-pds: gefs.{YMD}/00/atmos/pgrb2sp25/gec00.t00z.pgrb2s.0p25.f{LLL}
               the control run as issued, 23 Sep 2020 to today (updated in real time).

Timing. For an issue on day t Seven Hills uses the 00 UTC run of day t-1, which is complete on AWS by
about 06 UTC on t-1 and so exists whenever the job runs on day t. Leads 0-96 h are split into four UTC
days: t-1 (the CPC gap day, see rain.py), t, t+1 and t+2, the forecast window of features.py.

Volume. Only the sixteen 6-hour accumulation buckets (0-6 ... 90-96 h) are read, by byte range from the
.idx index files: about 5 MB per run instead of 25 MB (reforecast) or 230 MB (operational).

Regridding. Cell centres and edges of the 0.5-degree grid are points of the 0.25-degree GEFS grid, so a
cell value is the exact trapezoidal area mean over a 3 x 3 stencil (weights 1/4, 1/2, 1/4 per axis).

    python -m sevenhills.world.gefs archive          # reforecast 2008-12 .. 2019-12, operational 2020-09 .. 2023-12
    python -m sevenhills.world.gefs check            # alignment and skill of day-ahead forecasts against CPC
"""
from __future__ import annotations

import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from .. import config
from .grid import WORLD

GEFS = WORLD / "gefs"
REFORECAST_END = pd.Timestamp("2019-12-31")
OPERATIONAL_START = pd.Timestamp("2020-09-23")
ARCHIVE_MONTHS = [*pd.period_range("2008-12", "2019-12", freq="M"), *pd.period_range("2020-09", "2023-12", freq="M")]
LEAD_DAYS = 4            # UTC days t-1, t, t+1, t+2 of the run initialised at 00 UTC on t-1
BUCKET_H = 6
NI, NJ = 1440, 721       # 0.25-degree global grid, 90N -> 90S, 0E -> 359.75E
FROZEN_CELLS = config.OUTPUTS / "models" / "world_cells.parquet"

_local = threading.local()
_ACC = re.compile(r":APCP:surface:(\d+)-(\d+) hour acc")


def _session() -> requests.Session:
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4))
        s.headers["User-Agent"] = "sevenhills-research"
        _local.s = s
    return s


def _get(url: str, rng: str | None = None, tries: int = 6) -> bytes | None:
    """Body of `url` (optionally a byte range); None if the object does not exist."""
    for k in range(tries):
        try:
            r = _session().get(url, headers={"Range": rng} if rng else None, timeout=120)
        except requests.RequestException:
            time.sleep(3 * (k + 1))
            continue
        if r.status_code in (403, 404):     # S3 answers 403 for missing keys in some buckets
            return None
        if r.status_code in (200, 206):
            return r.content
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"GEFS download failed after {tries} tries: {url}")


def sources(init: pd.Timestamp) -> list[tuple[str, int | None]]:
    """(GRIB url, lead hour) for the 00 UTC control run of `init`. One reforecast file holds every lead
    (lead None); operational runs have one file per lead. Empty if no GEFSv12 run is archived."""
    init = pd.Timestamp(init)
    ymd = init.strftime("%Y%m%d")
    if init <= REFORECAST_END:
        return [(f"https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast/{init.year}/{ymd}00/c00/"
                 f"Days:1-10/apcp_sfc_{ymd}00_c00.grib2", None)]
    if init >= OPERATIONAL_START:
        return [(f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{ymd}/00/atmos/pgrb2sp25/gec00.t00z.pgrb2s.0p25.f{L:03d}", L)
                for L in range(BUCKET_H, 24 * LEAD_DAYS + 1, BUCKET_H)]
    return []


def buckets(idx_text: str, lead: int | None = None) -> list[tuple[int, int, int | None]]:
    """(end hour, first byte, last byte or None) of every 6-hour APCP bucket ending at or before day 4.

    `lead` restricts to the bucket ending at that hour (operational files carry one bucket each)."""
    lines = [ln for ln in idx_text.splitlines() if ln.strip()]
    offsets = [int(ln.split(":")[1]) for ln in lines]
    out = []
    for k, ln in enumerate(lines):
        m = _ACC.search(ln)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if b - a != BUCKET_H or b > 24 * LEAD_DAYS or (lead is not None and b != lead):
            continue
        out.append((b, offsets[k], offsets[k + 1] - 1 if k + 1 < len(offsets) else None))
    return out


def decode(msg: bytes) -> np.ndarray:
    """One GRIB2 message -> (721, 1440) float32 field in mm (kg m-2), north to south, 0E first."""
    import eccodes
    gid = eccodes.codes_new_from_message(msg)
    try:
        geo = (eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj"),
               eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"),
               eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"),
               eccodes.codes_get(gid, "jScansPositively"))
        if geo != (NI, NJ, 90.0, 0.0, 0):
            raise ValueError(f"unexpected GEFS grid {geo}")
        v = eccodes.codes_get_values(gid)
        if eccodes.codes_get(gid, "bitmapPresent"):
            v = np.where(v == eccodes.codes_get(gid, "missingValue"), np.nan, v)
    finally:
        eccodes.codes_release(gid)
    return v.reshape(NJ, NI).astype(np.float32)


class Stencil:
    """Area mean of the 0.25-degree field over each 0.5-degree cell (cell ids as in grid.cell_id)."""

    W = np.outer([0.25, 0.5, 0.25], [0.25, 0.5, 0.25]).astype(np.float32)

    def __init__(self, cell_ids: np.ndarray):
        cid = np.asarray(cell_ids)
        i, j = cid // 720, cid % 720
        a = 2 * i + 1                                    # row of the cell centre: 90 - 0.5 (i + 0.5) = 90 - 0.25 a
        b = (2 * j + 1 + 720) % NI                       # column: lon -180 + 0.5 (j + 0.5), wrapped to 0..360
        self.rows = (a[:, None] + np.array([-1, 0, 1]))[:, :, None]
        self.cols = ((b[:, None] + np.array([-1, 0, 1])) % NI)[:, None, :]

    def __call__(self, field: np.ndarray) -> np.ndarray:
        return (field[self.rows, self.cols] * self.W).sum(axis=(1, 2))


def run_cells(init: pd.Timestamp, stencil: Stencil, n: int) -> np.ndarray | None:
    """(LEAD_DAYS, n) daily rain (mm) per UTC day from the 00 UTC run of `init`, or None if that run
    is not archived or incomplete. Never fills gaps: a missing run is reported as missing."""
    days = np.zeros((LEAD_DAYS, n), dtype=np.float32)
    got = set()
    for url, lead in sources(init):
        idx = _get(url + ".idx")
        if idx is None:
            return None
        for end_h, first, last in buckets(idx.decode("ascii", "replace"), lead):
            if end_h in got:
                continue
            msg = _get(url, f"bytes={first}-{'' if last is None else last}")
            if msg is None:
                return None
            days[(end_h - 1) // 24] += stencil(decode(msg))
            got.add(end_h)
    if got != set(range(BUCKET_H, 24 * LEAD_DAYS + 1, BUCKET_H)):
        return None
    return np.maximum(days, 0.0)


def cell_ids() -> np.ndarray:
    """Domain cells in the order of the CPC rain matrix and the frozen cell table."""
    from .rain import RAIN_INDEX
    if RAIN_INDEX.exists():
        return np.load(RAIN_INDEX)["cells"]
    return pd.read_parquet(FROZEN_CELLS)["cell"].values


def archive_month(month: pd.Period, workers: int = 12) -> None:
    f = GEFS / f"{month}.npz"
    if f.exists():
        return
    ids = cell_ids()
    st = Stencil(ids)
    inits = pd.date_range(month.start_time, month.end_time.normalize(), freq="D")
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda d: run_cells(d, st, len(ids)), inits))
    fc = np.full((len(inits), LEAD_DAYS, len(ids)), np.nan, dtype=np.float32)
    ok = np.array([r is not None for r in res])
    for k, r in enumerate(res):
        if r is not None:
            fc[k] = r
    GEFS.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".part.npz")
    np.savez_compressed(tmp, fc=fc, inits=inits.values.astype("datetime64[D]"), cells=ids, ok=ok)
    tmp.replace(f)
    print(f"gefs {month}: {ok.sum()}/{len(ok)} runs in {time.time() - t0:.0f}s", flush=True)


def archive(months=None, workers: int = 12) -> None:
    for m in months or ARCHIVE_MONTHS:
        archive_month(pd.Period(m, freq="M"), workers)


def load_forecasts():
    """Per init day: 4-day window total and wettest day (n_inits x cells), plus the init index.

    Issue day t uses init t-1. Runs that are not archived are NaN."""
    files = sorted(GEFS.glob("????-??.npz"))
    if not files:
        raise FileNotFoundError("no GEFS archive; run `python -m sevenhills.world.gefs archive`")
    tot, mx, inits = [], [], []
    ids = None
    for f in files:
        z = np.load(f)
        if ids is None:
            ids = z["cells"]
        elif not np.array_equal(ids, z["cells"]):
            raise ValueError(f"{f.name}: cell order differs from the other months")
        tot.append(z["fc"].sum(axis=1))
        mx.append(z["fc"].max(axis=1))
        inits.append(pd.DatetimeIndex(z["inits"]))
    inits = inits[0].append(inits[1:]) if len(inits) > 1 else inits[0]
    return np.concatenate(tot), np.concatenate(mx), inits, ids


def attach(rows: pd.DataFrame, h: int, fc=None) -> pd.DataFrame:
    """Replace the forecast-window features of `rows` (cell, date = issue day t) with GEFS values from
    the run initialised on t-1. Rows without an archived run get NaN, never observed rain."""
    if h != LEAD_DAYS - 1:
        raise ValueError(f"the GEFS window covers h={LEAD_DAYS - 1} only")
    tot, mx, inits, ids = fc if fc is not None else load_forecasts()
    col = pd.Series(np.arange(len(ids)), index=ids).reindex(rows["cell"].values).values
    t = pd.Series(np.arange(len(inits)), index=inits).reindex((rows["date"] - pd.Timedelta(days=1)).values).values
    ok = ~np.isnan(col) & ~np.isnan(t)
    ci, ti = np.where(ok, col, 0).astype(int), np.where(ok, t, 0).astype(int)
    out = rows.copy()
    out[f"fut_rain_{h}"] = np.where(ok, tot[ti, ci], np.nan).astype(np.float32)
    out[f"fut_rmax_{h}"] = np.where(ok, mx[ti, ci], np.nan).astype(np.float32)
    return out


def check(init: str = "2016-07-01", days: int = 60) -> pd.DataFrame:
    """Alignment and skill: correlate GEFS UTC-day forecasts with CPC days at lags -1, 0, +1, pooled
    over `days` runs from `init`. Uses the archive if present, else downloads the runs."""
    from .rain import load_rain
    R, D, ids = load_rain()
    tot = []
    st = Stencil(ids)
    for d in pd.date_range(init, periods=days, freq="D"):
        r = run_cells(d, st, len(ids))
        if r is None:
            continue
        for lead in range(LEAD_DAYS):
            day = d + pd.Timedelta(days=lead)
            for lag in (-1, 0, 1):
                k = D.get_indexer([day + pd.Timedelta(days=lag)])[0]
                if k < 0:
                    continue
                obs = np.asarray(R[k])
                m = ~np.isnan(obs)
                tot.append({"lead_day": lead, "cpc_lag": lag, "r": np.corrcoef(r[lead][m], obs[m])[0, 1],
                            "fc_mean": float(r[lead][m].mean()), "obs_mean": float(obs[m].mean())})
    out = pd.DataFrame(tot).groupby(["lead_day", "cpc_lag"]).mean().reset_index()
    print(out.round(3).to_string(index=False), flush=True)
    return out


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "archive"
    if stage == "archive":
        archive(sys.argv[2:] or None)
    elif stage == "check":
        check(*sys.argv[2:3])
