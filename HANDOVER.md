# Handover: continue Seven Hills on the GPU laptop

Written 15 December 2026. Read this first, then `README.md`. Detail lives in `docs/RESEARCH.md`,
`docs/VALIDATION.md` (Nepal) and `docs/WORLD.md` (world layer).

## 1. What this project is

Seven Hills forecasts landslide hazard: a **Nepal layer** (district × day, BIPAD labels, 77 districts) and a
**world layer** (25,693 0.5° cells, UGLC labels, NOAA CPC rain + GEFS rain forecast). A **precursor track**
(`sevenhills/precursor.py`) is for slopes that creep before failing, the failure mode of the Aug 2026
Langtang disaster, which no rainfall model can see.

Everything is a research prototype, not a warning service. Keep it scientifically honest: no leakage,
every skill claim tied to a time-forward test or the sealed hold-out.

## 2. State of the work (all committed and pushed)

| Area | Status |
|---|---|
| Nepal pipeline, models, alerts (CAP), dashboard, replays | Done. Re-run on corrected label dates on 14–15 Dec 2026 |
| Nepal sealed 2025–2026 hold-out | **Scored once, now used up.** Beats climatology (PR-AUC 0.347 vs 0.296, monsoon, GFS, 3 days). GFS gain over no-forecast not established |
| ERA5 vs POWER study | Done, no operational gain, so `config.PRODUCTS = ("power",)` |
| World layer, GEFS rain forecast | Pre-registered test **passed**; the daily world job uses GEFS |
| Langtang InSAR feasibility | Done: LiCSAR stops 2024/early 2025 and coherence above 5,500 m is about 0.07. Needs offset tracking |
| Precursor track on real data | **Not started.** Algorithms exist and are tested on synthetic slopes only |

Honest skill is real but modest (see README table). Do not inflate it.

## 3. Rules that must carry over (decisions already made)

1. **2025–2026 Nepal is sealed and already scored.** Never train or tune on it. `PANEL_END = 2024-12-31` on purpose.
2. **Pre-register any new test** in a committed docstring *before* running it (see `holdout.py`, `era5_study.py`, `world/forecast_skill.py`).
3. **Nepal labels come from the public BIPAD API** (`sevenhills/bipad_api.py`, local dates), not the old CSV (every date was one day early).
4. **No leakage:** observed data ≤ t−1, forecast window t…t+H−1. Tests are in `tests/`; keep them green.
5. **CHIRPS daily is rejected** (pentad-rescaled, leaks future rain).
6. **Licences:** UGLC is CC-BY-NC, Open-Meteo free API is non-commercial (`docs/DATA_LICENSES.md`). The code has **no licence yet**; that is the owner's decision.
7. **Git:** commit plain messages with the owner's own identity, **no Claude co-author or attribution lines**, push after each finished task.
8. The model config was frozen after a disclosed dev peek at the 2022/2024 Nepal folds (stated in `docs/VALIDATION.md`).

## 4. Setting up on the laptop

The GitHub zip has code, docs, frozen models and small outputs (about 84 MB), but **not the raw data**
(about 4.5 GB in `data/raw` and `data/interim`, gitignored). Two ways to get it:

**A. Copy it (fastest).** From the old machine copy `data/raw/` and `data/interim/` (and optionally
`outputs/world/*.parquet`, `outputs/validation/*predictions.parquet`) into the same paths in the unzipped repo.
**B. Re-download** with the scripts below. GEFS archive is the slow step (about an hour); ERA5 is quota-limited and resumable.

```powershell
# Windows / PowerShell, from the repo root. Python 3.12+ (developed on 3.13).
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Nepal (option B only)
.\.venv\Scripts\python.exe -I scripts\download_static.py
.\.venv\Scripts\python.exe -m sevenhills.bipad_api
.\.venv\Scripts\python.exe -m sevenhills.weather power gfs era5
.\.venv\Scripts\python.exe scripts\run_pipeline.py panel validate replay freeze holdout dashboard

# World (option B only)
.\.venv\Scripts\python.exe -I scripts\download_global.py
.\.venv\Scripts\python.exe -c "from sevenhills.world.grid import build_cells; build_cells()"
.\.venv\Scripts\python.exe -c "from sevenhills.world.rain import build_rain; build_rain()"
.\.venv\Scripts\python.exe -m sevenhills.world.pipeline dataset validate today
.\.venv\Scripts\python.exe -m sevenhills.world.gefs archive

# Check everything works
.\.venv\Scripts\python.exe -m pytest -q tests
```

Gotchas:
- Run Python from **script files**; PowerShell strips quotes in inline `-c` code (the `-c` lines above only work for simple calls like these).
- Use `python -I` for scripts that read downloaded files (isolated mode).
- `eccodes` wheel handles GRIB2 on Windows; if it fails, `pip install eccodes` again inside the venv.
- Everything today is **CPU**: LightGBM, logistic, scikit-learn. The old machine had no NVIDIA GPU. Nothing in the current pipeline needs CUDA, so the laptop will not make the existing steps faster by itself.
- gitignored data means a fresh clone cannot run the daily GitHub Action's Nepal job without downloads; the world job only needs the committed frozen artifacts plus CPC rain.

## 5. Suggested next steps (where a GPU actually helps)

In rough priority order. Each needs its own pre-registered test before any skill claim.

1. **Precursor test for Langtang 2026 (`docs/RESEARCH.md`, "Next research step").** Steps: locate the
   source area from post-event imagery; Sentinel-2 offset tracking 2023–2026 with same-month controls from earlier
   years; Sentinel-1 amplitude offset tracking for monsoon months; HyP3 InSAR only for 4,000–5,500 m slopes
   (needs a free NASA Earthdata login); then run `precursor.analyse` blind, using data only up to each date.
   GPU helps with dense image correlation (e.g. PyTorch/CuPy phase correlation) over many scenes.
   Sentinel-2 L2A tile 45RUM has 89 scenes under 30% cloud (Oct 2025 – 12 Aug 2026), via the Earth Search STAC.
2. **Better labels with a landslide-mapping foundation model** (Prithvi-EO-2.0, TerraFM; refs in `docs/RESEARCH.md` §9). Labels, not predictions: use it for inventories only. This is the real GPU job.
3. **World layer upgrades** (`docs/WORLD.md`, "Not yet included"): GEFS ensemble spread (30 operational members, 5 in the reforecast), soil moisture (SMAP / ERA5-Land) and IMERG (Earthdata account), labels after 2023.
4. **A neural sequence model baseline** (e.g. LSTM/TCN on the district-day panel) against the monotone LightGBM. Plausible but unproven here; the label count is small, so expect to need strong regularisation, and compare only on forward-chaining folds, never on the sealed hold-out.
5. **Open owner decisions:** pick a code licence; decide whether to wire CAP output to an SMS/CAP aggregator (needs a partner such as NDRRMA / DHM).

## 6. Where things are

| Need | Look at |
|---|---|
| All commands and repo map | `README.md` |
| Config, product pinning, dates | `sevenhills/config.py` |
| Nepal features / models / validation | `sevenhills/features.py`, `models.py`, `validation.py` |
| Sealed hold-out logic | `sevenhills/holdout.py` |
| World pipeline and GEFS | `sevenhills/world/` (`gefs.py`, `forecast_skill.py`, `operational.py`) |
| Daily jobs | `.github/workflows/daily-forecast.yml`, `scripts/forecast_today.py` |
| Frozen models | `outputs/models/` (Nepal `sevenhills_h{1,3,7}_{gfs,none}.json`, world `world_h3*.json`) |
| GEFS go/no-go decision | `outputs/world/gefs_decision.json` |
| Label date audit | `outputs/validation/bipad_date_audit.json` |

Repo: https://github.com/YENIGALLADHEERAJ/sevenhills (private). On the laptop you can also `git clone` it instead of
downloading the zip, which keeps history and lets you push.
