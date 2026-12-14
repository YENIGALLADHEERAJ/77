"""End-to-end Seven Hills pipeline.

    python scripts/run_pipeline.py panel       # build features + labels
    python scripts/run_pipeline.py validate    # forward-chaining validation, leakage demo, spatial test
    python scripts/run_pipeline.py replay      # train on <= 2023 / <= 2024, replay Sept 2024 and Aug 2026
    python scripts/run_pipeline.py dashboard   # build the interactive risk map
    python scripts/run_pipeline.py robustness  # leakage demo + leave-one-province-out only
    python scripts/run_pipeline.py report      # write docs/VALIDATION.md from the outputs
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from sevenhills import config  # noqa: E402

PANEL = config.PROCESSED / "panel.parquet"
GFS_FUT = config.PROCESSED / "gfs_future.parquet"


def products_available():
    from sevenhills.weather import WX
    era5_dir = WX / "era5"
    n = len(list(era5_dir.glob("*.parquet"))) if era5_dir.exists() else 0
    return ("power", "era5") if n == 77 else ("power",)


def stage_panel():
    from sevenhills.features import build_panel, gfs_future_rain
    from sevenhills.weather import fetch_era5, fetch_gfs, fetch_power
    weather = {"power": fetch_power()}
    if "era5" in products_available():
        weather["era5"] = fetch_era5()
    panel = build_panel(weather)
    panel.to_parquet(PANEL)
    print("panel", panel.shape, "products", list(weather), flush=True)
    try:
        g = fetch_gfs()
    except RuntimeError as e:
        g = None
        print("gfs not complete:", e)
    if g is not None:
        gfs_future_rain(g).to_parquet(GFS_FUT)
        print("gfs future rows", len(g))


def stage_validate():
    from sevenhills import validation as V
    panel = pd.read_parquet(PANEL)
    gfs = pd.read_parquet(GFS_FUT) if GFS_FUT.exists() else None
    products = tuple(p for p in ("power", "era5") if f"{p}_r1" in panel.columns)
    t0 = time.time()
    P, T, I = V.run(panel, gfs, primary="power", products=products)
    print(f"validation runs done in {time.time() - t0:.0f}s", flush=True)
    for subset in ("all", "monsoon"):
        V.score(P, T, subset).to_csv(V.VAL / f"scores_{subset}.csv", index=False)
    # like-for-like comparison on the GFS-available subset only
    if gfs is not None and (P["fut"] == "gfs").any():
        keys = P[P["fut"] == "gfs"][["district", "date", "h"]].drop_duplicates()
        sub = P.merge(keys, on=["district", "date", "h"])
        V.score(sub, T, "gfs_subset").to_csv(V.VAL / "scores_gfs_subset.csv", index=False)
    V.per_year(P).to_csv(V.VAL / "scores_per_year.csv", index=False)
    stage_robustness()


def stage_robustness():
    """Leakage demonstration and leave-one-province-out test."""
    from sevenhills import validation as V
    panel = pd.read_parquet(PANEL)
    products = tuple(p for p in ("power", "era5") if f"{p}_r1" in panel.columns)
    print("leakage demo ...", flush=True)
    V.save_json(V.random_split_demo(panel, 3, products), "leakage_demo.json")
    print("leave-province-out ...", flush=True)
    V.leave_province_out(panel, 3, products).to_csv(V.VAL / "leave_province_out.csv", index=False)


def stage_report():
    from sevenhills.report import write
    print(write())


def stage_replay():
    from sevenhills.replay import run_replays
    run_replays()


def stage_dashboard():
    from sevenhills.dashboard import build
    print(build())


if __name__ == "__main__":
    stages = sys.argv[1:] or ["panel", "validate", "replay", "dashboard"]
    for s in stages:
        print(f"== {s}", flush=True)
        globals()[f"stage_{s}"]()
