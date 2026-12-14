"""Daily rain for every domain cell from NOAA CPC Global Unified Gauge-Based Analysis (0.5 deg).

Stored as one float32 matrix (days x cells) plus its date and cell index.
Leakage note: CPC's "day" ends at a country-dependent local observation time, so a value labelled
day D can include rain up to the morning of D+1 in some countries. Seven Hills therefore treats
observed rain as final only through day t-2 for an issue on day t; day t-1 belongs to the
forecast window (see world/features.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .grid import GLOBAL_RAW, WORLD, build_cells

RAIN = WORLD / "cpc_rain.npy"
RAIN_INDEX = WORLD / "cpc_rain_index.npz"


def _cpc_indices(cells: pd.DataFrame):
    i = (cells["cell"].values // 720).astype(int)              # same row order as CPC lat (89.75 -> -89.75)
    j = (cells["cell"].values % 720).astype(int)               # 0 at -180
    k = (j + 360) % 720                                         # CPC lon 0.25 ... 359.75
    return i, k


def build_rain(force: bool = False):
    if RAIN.exists() and RAIN_INDEX.exists() and not force:
        return load_rain()
    import xarray as xr
    cells = build_cells()
    i, k = _cpc_indices(cells)
    files = sorted((GLOBAL_RAW / "cpc").glob("precip.*.nc"))
    parts, dates = [], []
    for f in files:
        with xr.open_dataset(f) as ds:
            arr = ds["precip"].values  # (time, 360, 720)
            sub = arr[:, i, k].astype(np.float32)
            sub[(sub < 0) | (sub > 2000)] = np.nan
            parts.append(sub)
            dates.append(pd.to_datetime(ds["time"].values))
        print("cpc", f.name, sub.shape, f"missing {np.isnan(sub).mean():.1%}", flush=True)
    R = np.concatenate(parts, axis=0)
    D = pd.DatetimeIndex(np.concatenate(dates))
    # trim trailing days that are entirely missing (the current year's file is padded or not yet filled)
    valid = ~np.all(np.isnan(R), axis=1)
    last = int(np.nonzero(valid)[0].max()) + 1
    R, D = R[:last], D[:last]
    np.save(RAIN, R)
    np.savez(RAIN_INDEX, dates=D.values.astype("datetime64[D]"), cells=cells["cell"].values)
    return R, D, cells["cell"].values


def load_rain():
    R = np.load(RAIN, mmap_mode="r")
    idx = np.load(RAIN_INDEX)
    return R, pd.DatetimeIndex(idx["dates"]), idx["cells"]
