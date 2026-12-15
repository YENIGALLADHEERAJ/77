# Seven Hills

**Leakage-safe landslide hazard forecasting for the world, with honest validation.**

Seven Hills forecasts the chance of landslides in the next days for every landslide-prone place on
Earth, and says where that forecast has been tested and where it has not. It has two layers:

- **World layer** (`sevenhills/world/`): 25,693 landslide-prone 0.5° cells on all continents. Daily
  NOAA CPC gauge rainfall, NOAA's GEFS rain forecast, the Unified Global Landslide Catalogue for labels, and
  skill reported per continent. Cells without catalogued landslides are marked *untested*.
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
| World, 2014–2019, next 3 days, **with GEFS rain forecast** (pre-registered) | PR-AUC **0.146** vs 0.124 without it, difference +0.022 [+0.018 to +0.027]; climatology 0.095. Slightly worse in South America | `docs/WORLD.md` |
| World, Sept 2020–2023, GEFS as NOAA issued it | PR-AUC 0.054 vs 0.039 without it, difference +0.015 [+0.006 to +0.023]; sparse labels, so compare only the difference | `docs/WORLD.md` |
| World, unseen continent (2016–2018) | ROC-AUC 0.61–0.78 (transfer variant), above a seasonal baseline everywhere but below in-region skill | `docs/WORLD.md` |
| **Nepal, sealed 2025–2026 hold-out**, monsoon, as-issued GFS, next 3 days | PR-AUC **0.347** [0.319–0.380] vs climatology 0.296; Brier skill +11% | `docs/VALIDATION.md` |
| Nepal, sealed 2025–2026 hold-out, all days, no rain forecast, next 3 days | PR-AUC 0.311 [0.274–0.346] vs climatology 0.271; Brier skill +9% | `docs/VALIDATION.md` |
| Nepal, Warnings in the 2025 and 2026 monsoons (GFS, next 3 days) | Caught 65% and 58% of landslide windows; 79% and 53% of Warning district-days had no reported landslide | `docs/VALIDATION.md` |
| Nepal, 2024 monsoon, as-issued GFS, next 3 days | PR-AUC 0.356 vs climatology 0.273; Brier skill +13% | `docs/VALIDATION.md` |
| Nepal, 24–28 Sept 2024 replay (trained to 2023) | Warnings covered 82% of district windows with reported landslides | `docs/VALIDATION.md` |
| Leakage demo (Nepal 2024, same rows) | Random split claims PR-AUC 0.50; honest time-forward 0.39 | `docs/VALIDATION.md` |
| Langtang, 26 Aug 2026 | Out of scope: rock-ice avalanche without rain; precursor track required | `docs/RESEARCH.md` |

Skill above climatology is real but modest. The daily world job now uses the GEFS forecast. In Nepal, on the hold-out, adding the GFS forecast to the 3-day model was not
shown to help (PR-AUC +0.008, 95% interval −0.007 to +0.022), although observed future rain would (+0.025 over GFS).

Nepal results were re-run on 14–15 December 2026 after finding that the first label file dated every BIPAD incident
one day early (`outputs/validation/bipad_date_audit.json`). No model in this repository is pretrained: every
LightGBM and logistic model is trained here from the data listed below.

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
.\.venv\Scripts\python.exe -m sevenhills.bipad_api              # BIPAD landslide incidents with local dates (public API)
.\.venv\Scripts\python.exe -m sevenhills.weather power gfs era5  # weather + archived forecasts (ERA5 is quota-limited, resumable)
.\.venv\Scripts\python.exe scripts\run_pipeline.py panel validate replay freeze holdout dashboard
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
.\.venv\Scripts\python.exe -m sevenhills.world.gefs archive            # GEFSv12 rain forecasts 2008-2023 (~5 MB per run, about an hour)
.\.venv\Scripts\python.exe -m sevenhills.world.forecast_skill          # pre-registered GEFS test (writes outputs/world/gefs_*)
.\.venv\Scripts\python.exe -m sevenhills.world.operational freeze freeze_gefs forecast
.\.venv\Scripts\python.exe -m sevenhills.world.report                  # writes docs/WORLD.md
.\.venv\Scripts\python.exe -m sevenhills.world.dashboard               # outputs/world/index.html
```

## Repository map

| Path | What it does |
|---|---|
| `docs/RESEARCH.md` | Literature, model / dataset comparison, architecture, roadmap |
| `docs/VALIDATION.md` | Auto-generated test results (forward-chaining, leakage demo, spatial test, case study) |
| `sevenhills/bipad_api.py` | BIPAD public API: incidents with Nepal local dates, and the audit of the old CSV export's one-day shift |
| `sevenhills/labels.py` | BIPAD incidents → district-day labels |
| `sevenhills/districts.py` | Boundaries, METEOR susceptibility and DEM statistics per district |
| `sevenhills/weather.py` | NASA POWER, ERA5, GFS as-issued forecasts (why CHIRPS daily is *not* used) |
| `sevenhills/features.py` | Leakage-safe features: observed data ≤ t−1, forecast window t…t+H−1 |
| `sevenhills/models.py` | Climatology, rain-threshold, logistic baselines; monotone LightGBM ensemble with time-forward calibration |
| `sevenhills/validation.py` | Forward-chaining folds with purge, block-bootstrap CIs, leakage demo, leave-province-out |
| `sevenhills/alerts.py` | Threshold selection, hysteresis, fail-safe, CAP 1.2 messages |
| `sevenhills/replay.py` | Sept 2024 and Aug 2026 disaster replays |
| `sevenhills/holdout.py` | Sealed 2025–2026 hold-out test of the frozen models (pre-registered), season-aware calibration decision |
| `sevenhills/era5_study.py` | Pre-registered ERA5-vs-POWER comparison (research only) |
| `sevenhills/precursor.py` | Velocity / acceleration tests, inverse-velocity failure window, runout reach, offset tracking |
| `sevenhills/dashboard.py`, `page.py` | Self-contained interactive risk map (Nepal) |
| `sevenhills/world/` | Global layer: grid, CPC rain, UGLC labels, leakage-safe features, validation, daily map, report |
| `sevenhills/world/gefs.py`, `forecast_skill.py` | GEFSv12 rain forecasts from AWS (byte-range GRIB2, exact regridding) and their pre-registered skill test |
| `scripts/langtang_insar_feasibility.py` | Can free InSAR products see the Langtang source? (archive reach and coherence) |
| `docs/DATA_LICENSES.md` | Licence and required attribution of every dataset |
| `docs/WORLD.md` | Auto-generated global results |
| `tests/` | Leakage and algorithm tests |

## Data and licences

BIPAD (NDRRMA, Government of Nepal); NASA POWER (MERRA-2); NOAA GFS and ECMWF ERA5 via Open-Meteo
(CC-BY 4.0; the free API is **non-commercial**); BGS METEOR susceptibility (ODbL); Copernicus GLO-90 DEM;
OCHA COD boundaries; Burrows et al. 2023 Sentinel-1-timed inventory; Unified Global Landslide Catalogue
(UGLC, **CC-BY-NC-4.0: non-commercial use only**); NASA global landslide susceptibility map; NOAA CPC
global daily precipitation; NOAA GEFSv12; Natural Earth. Raw data is downloaded by scripts and not
redistributed here. Terms and required attribution for each source: `docs/DATA_LICENSES.md`. The code has
no licence yet.
