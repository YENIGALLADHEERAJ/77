"""Central configuration for Seven Hills."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"

BIPAD_CSV = RAW / "bipad" / "bipad_records_2016-2024.csv"
DISTRICTS_GEOJSON = RAW / "boundaries" / "nepal-districts-77.geojson"
METEOR_DIR = RAW / "meteor"
DEM_DIR = RAW / "dem"

# Label coverage. BIPAD's first record is 2016-03-25; we start the panel on 1 April 2016.
PANEL_START = "2016-04-01"
PANEL_END = "2024-12-31"
# Weather is fetched from earlier so that 90-day antecedent windows are complete,
# and from 2001 for a pre-period rainfall climatology (2001-2015) that never sees test years.
WEATHER_START = "2001-01-01"
CLIMATOLOGY_YEARS = (2001, 2015)

HORIZONS = (1, 3, 7)  # days ahead (window length starting on the issue day)
TEST_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)  # forward-chaining test folds
PURGE_DAYS = 30  # training rows whose label window ends within this many days of the test start are dropped

MONSOON_MONTHS = (6, 7, 8, 9)

# Observed-weather products used by every published and operational Nepal model. ERA5 is excluded:
# it appears about 5 days late, so features through t-1 cannot be built on the issue day. Its added
# value is measured separately (sevenhills/era5_study.py), never mixed silently into the results.
PRODUCTS = ("power",)


@dataclass(frozen=True)
class ModelConfig:
    n_bags: int = 10
    num_leaves: int = 15
    learning_rate: float = 0.03
    n_estimators: int = 400
    min_child_samples: int = 200
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    reg_lambda: float = 5.0
    seed: int = 7
    interval: tuple = field(default=(0.1, 0.9))


for _p in (INTERIM, PROCESSED, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)
