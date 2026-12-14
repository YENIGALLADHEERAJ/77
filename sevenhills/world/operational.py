"""Operational daily world forecast from frozen artifacts.

Artifacts (outputs/models/): world_h3.json (antecedent-only model: LightGBM text models, calibration,
thresholds), world_h3_gefs.json (the same plus the GEFS rain forecast; written only if the pre-registered
test in forecast_skill.py passed), world_clim.npz (per-cell 2006-2015 daily rain climatology) and
world_cells.parquet (domain cells). The daily job then needs only the current (and, early in the year,
previous) CPC yearly file and one GEFS control run from AWS.

Model choice each day: the GEFS model if it is frozen and the 00 UTC GEFS run of the day before the
issue day is complete; otherwise the antecedent-only model, and the output says which one was used.

    python -m sevenhills.world.operational freeze        # antecedent-only model, trained through 2018
    python -m sevenhills.world.operational freeze_gefs   # GEFS model, if outputs/world/gefs_decision.json allows
    python -m sevenhills.world.operational forecast      # forecast for (last CPC day + 2)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from .. import config
from ..alerts import Thresholds, choose_thresholds
from ..operational import FrozenEnsemble, freeze
from . import gefs
from .features import _climatology, build_rows, feature_list, monotone
from .grid import GLOBAL_RAW, build_cells
from .labels import eligible_cell_years, load_events
from .pipeline import CFG, H, LAST_YEAR, OPERATIONAL_TRAIN_END, OUT, _train_frame, build_dataset
from .rain import _cpc_indices, load_rain

MODELS = config.OUTPUTS / "models"
SPEC = MODELS / "world_h3.json"
SPEC_GEFS = MODELS / "world_h3_gefs.json"
DECISION = OUT / "gefs_decision.json"
CLIM = MODELS / "world_clim.npz"
CELLS = MODELS / "world_cells.parquet"


def freeze_world() -> None:
    from ..models import SevenHillsEnsemble
    df = build_dataset()
    y = f"y_{H}"
    tr = _train_frame(df, OPERATIONAL_TRAIN_END + 1, y, np.random.default_rng(2))
    cols = feature_list(H, False)
    m = SevenHillsEnsemble(cols, CFG, monotone=monotone(cols)).fit(tr, y, weight="w")
    _, yy, pp = m.calib_holdout_
    spec = freeze(m, choose_thresholds(yy, pp), h=H, trained_through=str(tr["date"].max().date()))
    SPEC.write_text(json.dumps(spec))
    R, D, cids = load_rain()
    clim = _climatology(np.asarray(R), D).astype(np.float32)
    np.savez_compressed(CLIM, clim=clim, cells=cids)
    cells = build_cells()
    monitored = set(eligible_cell_years(load_events(), [LAST_YEAR + 1], lookback=10)["cell"])
    cells.assign(has_labels=cells["cell"].isin(monitored)).to_parquet(CELLS)
    print("saved", SPEC.name, CLIM.name, CELLS.name, "thresholds", spec["thresholds"], flush=True)


def freeze_world_gefs() -> None:
    """Freeze the GEFS model of test B (same frame, same fit), only if the pre-registered rule passed."""
    from .forecast_skill import fit_variant, operational_frame
    if not DECISION.exists() or not json.loads(DECISION.read_text())["use_gefs"]:
        SPEC_GEFS.unlink(missing_ok=True)
        print("GEFS model not frozen: the pre-registered test did not pass (see outputs/world/gefs_decision.json)")
        return
    fc = gefs.load_forecasts()
    tr = operational_frame(build_dataset(), fc)
    m = fit_variant(tr, "gefs", fc)
    _, yy, pp = m.calib_holdout_
    spec = freeze(m, choose_thresholds(yy, pp), h=H, trained_through=str(tr["date"].max().date()))
    spec["rain_forecast"] = "GEFSv12 control, 00 UTC run of the day before issue, UTC days t-1..t+2"
    SPEC_GEFS.write_text(json.dumps(spec))
    print("saved", SPEC_GEFS.name, "thresholds", spec["thresholds"], flush=True)


def gefs_window(issue_day: pd.Timestamp, cells: pd.DataFrame):
    """(window total, wettest day, init) from the 00 UTC run of issue_day - 1; None if not complete."""
    init = issue_day - pd.Timedelta(days=1)
    try:
        run = gefs.run_cells(init, gefs.Stencil(cells["cell"].values), len(cells))
    except RuntimeError as e:  # network failure: fall back, never guess
        print("GEFS unavailable:", e, flush=True)
        return None
    if run is None:
        return None
    return run.sum(axis=0), run.max(axis=0), init


def _cpc_year(year: int, refresh: bool) -> "np.ndarray | None":
    import xarray as xr
    f = GLOBAL_RAW / "cpc" / f"precip.{year}.nc"
    if refresh or not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"https://downloads.psl.noaa.gov/Datasets/cpc_global_precip/precip.{year}.nc", timeout=600)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        f.write_bytes(r.content)
    return xr.open_dataset(f)


def recent_rain(cells: pd.DataFrame, refresh: bool = True):
    """Rain for the domain cells over the current and previous year (enough for 90-day windows)."""
    year = datetime.now(timezone.utc).year
    i, k = _cpc_indices(cells)
    parts, dates = [], []
    for y in (year - 1, year):
        ds = _cpc_year(y, refresh=(refresh and y == year))
        if ds is None:
            continue
        with ds:
            arr = ds["precip"].values[:, i, k].astype(np.float32)
            arr[(arr < 0) | (arr > 2000)] = np.nan
            parts.append(arr)
            dates.append(pd.to_datetime(ds["time"].values))
    R = np.concatenate(parts)
    D = pd.DatetimeIndex(np.concatenate(dates))
    valid = ~np.all(np.isnan(R), axis=1)
    last = int(np.nonzero(valid)[0].max()) + 1
    return R[:last], D[:last]


def forecast(issue: str | None = None, refresh: bool = True, use_gefs: bool = True) -> pd.DataFrame:
    spec = json.loads(SPEC.read_text())
    cells = pd.read_parquet(CELLS)
    z = np.load(CLIM)
    assert np.array_equal(z["cells"], cells["cell"].values), "climatology and cell table out of sync"
    R, D = recent_rain(cells, refresh)
    issue_day = pd.Timestamp(issue) if issue else D[-1] + pd.Timedelta(days=2)
    gap = (issue_day - D[-1]).days
    if gap < 2:
        raise ValueError("observed rain must end at least two days before the issue day (t-2 rule)")
    pad = np.full((gap, R.shape[1]), np.nan, dtype=np.float32)  # days after the last CPC day are unknown
    R2 = np.concatenate([R, pad])
    D2 = D.append(pd.date_range(D[-1] + pd.Timedelta(days=1), periods=gap, freq="D"))
    rows = pd.DataFrame({"cell": cells["cell"].values, "date": issue_day})
    f = build_rows(R2, D2, cells["cell"].values, cells, rows, horizons=(H,), clim_all=z["clim"])
    # build_rows fills the forecast window from the NaN padding; it must come from GEFS or not be used at all
    f[f"fut_rain_{H}"], f[f"fut_rmax_{H}"] = np.nan, np.nan
    win = gefs_window(issue_day, cells) if (use_gefs and SPEC_GEFS.exists()) else None
    if win is not None:
        spec = json.loads(SPEC_GEFS.read_text())
        pos = pd.Series(np.arange(len(cells)), index=cells["cell"].values).loc[f["cell"]].values
        f[f"fut_rain_{H}"], f[f"fut_rmax_{H}"] = win[0][pos], win[1][pos]
        source = f"GEFS control run, 00 UTC {win[2].date()}"
    else:
        source = ("none: GEFS model not validated" if not SPEC_GEFS.exists()
                  else "none: GEFS run unavailable, antecedent-only fallback")
    m = FrozenEnsemble(spec)
    p, lo, hi = m.predict_interval(f)
    th = Thresholds(**spec["thresholds"])
    out = f[["cell", "date", "continent", "lat"]].assign(
        lon=cells.set_index("cell").loc[f["cell"], "lon"].values, p=p, lo=lo, hi=hi,
        r7=f["r7"].values, r7_anom=f["r7_anom"].values, fr=f[f"fut_rain_{H}"].values, level=th.level(p))
    out["has_labels"] = out["cell"].map(cells.set_index("cell")["has_labels"]).fillna(False)
    # fail-safe: cells whose recent rain is mostly missing are reported as no data, never as low risk
    out.loc[f["missing30"].values > 0.5, "level"] = -1
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "today.parquet")
    meta = {"issue_day": str(issue_day.date()), "cpc_last_day": str(D[-1].date()), "cells": int(len(out)),
            "trained_through": spec["trained_through"], "horizon_days": H, "thresholds": spec["thresholds"],
            "rain_forecast": source,
            "cells_at_warning": int((out["level"] >= 2).sum()), "cells_no_data": int((out["level"] < 0).sum()),
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="minutes")}
    (OUT / "today_meta.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    return out


if __name__ == "__main__":
    for stage in sys.argv[1:] or ["forecast"]:
        {"freeze": freeze_world, "freeze_gefs": freeze_world_gefs, "forecast": forecast}[stage]()
