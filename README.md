# Seven Hills

**Leakage-safe landslide hazard forecasting for the world, with honest validation.**

Seven Hills forecasts the chance of landslides in the next days for every landslide-prone place on
Earth, and says where that forecast has been tested and where it has not. It has two layers:

- **World layer** (`sevenhills/world/`): 25,693 landslide-prone 0.5° cells on all continents. Daily
  NOAA CPC gauge rainfall, the Unified Global Landslide Catalogue for labels, and skill reported per
  continent. Cells without catalogued landslides are marked *untested*.
- **Regional layers** where better labels exist. **Nepal** (`sevenhills/`, BIPAD records, 77 districts)
  is the first: forecasts for the next 1, 3 or 7 days, as-issued GFS rain forecasts, Watch / Warning /
  Emergency alerts in CAP format, a daily operational job, and replays of the September 2024 and August 2026 disasters.

A **precursor track** analyses ground-motion time series for slopes and ice masses that accelerate
before failing. That is the failure mode behind the August 2026 Langtang disaster, which no rainfall
model can see.

> **Research prototype, not an official warning service.** Always follow DHM, NDRRMA and local authorities.

## Results so far (all on years the models never saw)

| Test | Result | Details |
|---|---|---|
| World, 2014–2021, next 3 days, no rain forecast | PR-AUC **0.124** [0.103–0.137] vs climatology 0.096; better on 5 of 6 continents and in all 8 test years | `docs/WORLD.md` |
| World, unseen continent (2016–2018) | ROC-AUC 0.61–0.78 (transfer variant), above a seasonal baseline everywhere but below in-region skill | `docs/WORLD.md` |
| Nepal, 2024 monsoon, as-issued GFS, next 3 days | PR-AUC **0.335** vs climatology 0.277; Brier skill +11% | `docs/VALIDATION.md` |
| Nepal, 24–28 Sept 2024 replay (trained to 2023) | Warnings covered 67% of district windows with reported landslides, mean lead 1.3 days | `docs/VALIDATION.md` |
| Leakage demo (Nepal 2024, same rows) | Random split claims PR-AUC 0.51; honest time-forward 0.37 | `docs/VALIDATION.md` |
| Langtang, 26 Aug 2026 | Out of scope: rock-ice avalanche without rain; precursor track required | `docs/RESEARCH.md` |

Skill above climatology is real but modest without a rain forecast. The largest gains come from
better rainfall forecasts, so global forecast ingestion is the next step.

## Detection vs forecasting

| | Detection (mapping) | Susceptibility | **Forecasting (this repo)** | **Precursor monitoring (this repo)** |
|---|---|---|---|---|
| Question | Where did slides happen? | Where are slopes prone? | Will slides occur here in the next N days? | Is this slope accelerating to failure? |
| Lead time | none (after the fact) | none (static) | hours–days | weeks, for slopes that creep first |

## Quick start (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -I scripts\download_static.py     # boundaries, METEOR susceptibility, DEM, inventories
.\.venv\Scripts\python.exe -m sevenhills.weather power gfs era5  # weather + archived forecasts (ERA5 is quota-limited, resumable)
.\.venv\Scripts\python.exe scripts\run_pipeline.py panel validate replay dashboard
.\.venv\Scripts\python.exe -m sevenhills.report                 # writes docs/VALIDATION.md
.\.venv\Scripts\python.exe -m pytest -q tests
```

Open `outputs/dashboard/index.html` in any browser.

World layer:

```powershell
.\.venv\Scripts\python.exe -I scripts\download_global.py               # UGLC, NASA susceptibility, NOAA CPC rain, outlines
.\.venv\Scripts\python.exe -c "from sevenhills.world.grid import build_cells; build_cells()"
.\.venv\Scripts\python.exe -c "from sevenhills.world.rain import build_rain; build_rain()"
.\.venv\Scripts\python.exe -m sevenhills.world.pipeline dataset validate today
.\.venv\Scripts\python.exe -m sevenhills.world.report                  # writes docs/WORLD.md
.\.venv\Scripts\python.exe -m sevenhills.world.dashboard               # outputs/world/index.html
```

## Repository map

| Path | What it does |
|---|---|
| `docs/RESEARCH.md` | Literature, model / dataset comparison, architecture, roadmap |
| `docs/VALIDATION.md` | Auto-generated test results (forward-chaining, leakage demo, spatial test, case study) |
| `sevenhills/labels.py` | BIPAD incidents → district-day labels |
| `sevenhills/districts.py` | Boundaries, METEOR susceptibility and DEM statistics per district |
| `sevenhills/weather.py` | NASA POWER, ERA5, GFS as-issued forecasts (why CHIRPS daily is *not* used) |
| `sevenhills/features.py` | Leakage-safe features: observed data ≤ t−1, forecast window t…t+H−1 |
| `sevenhills/models.py` | Climatology, rain-threshold, logistic baselines; monotone LightGBM ensemble with time-forward calibration |
| `sevenhills/validation.py` | Forward-chaining folds with purge, block-bootstrap CIs, leakage demo, leave-province-out |
| `sevenhills/alerts.py` | Threshold selection, hysteresis, fail-safe, CAP 1.2 messages |
| `sevenhills/replay.py` | Sept 2024 and Aug 2026 disaster replays |
| `sevenhills/precursor.py` | Velocity / acceleration tests, inverse-velocity failure window, runout reach, offset tracking |
| `sevenhills/dashboard.py`, `page.py` | Self-contained interactive risk map (Nepal) |
| `sevenhills/world/` | Global layer: grid, CPC rain, UGLC labels, leakage-safe features, validation, daily map, report |
| `docs/WORLD.md` | Auto-generated global results |
| `tests/` | Leakage and algorithm tests |

## Data and licences

BIPAD (NDRRMA, Government of Nepal); NASA POWER (MERRA-2); NOAA GFS via Open-Meteo; ECMWF ERA5 via
Open-Meteo (CC-BY 4.0); BGS METEOR susceptibility (ODbL); Copernicus GLO-90 DEM; OCHA COD
boundaries; Burrows et al. 2023 Sentinel-1-timed inventory; Unified Global Landslide Catalogue
(UGLC, **CC-BY-NC-4.0: non-commercial use only**); NASA global landslide susceptibility map; NOAA CPC
global daily precipitation; Natural Earth. Raw data is downloaded by scripts and not redistributed here.
