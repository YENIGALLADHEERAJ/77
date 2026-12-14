# Seven Hills — Research, Recommendations and Roadmap

*Landslide risk forecasting for the world. Nepal is the first and best-validated region. Written 14 December 2026.
The global layer is described in `docs/WORLD.md`.*

> **Scope statement.** Seven Hills is a decision-support research system. It is **not** a validated
> operational warning service. Every skill number quoted in this repository comes from a
> held-out, time-forward test described in `docs/VALIDATION.md`. Nothing here should replace
> warnings from Nepal's DHM, NDRRMA or local authorities.

---

## 1. Detection versus forecasting

The literature, and most "AI for landslides" products, blur three different tasks. Seven Hills
keeps them apart because they need different data, different validation and give very different
lead times.

| Task | Question | Typical inputs | Lead time | Honest status |
|---|---|---|---|---|
| **Detection / mapping** | *Where did landslides already happen?* | Post-event optical (Sentinel-2) / SAR imagery, DEM | Negative (after the fact) | Mature. Foundation models help. Useful for inventories and rescue, **not warnings**. |
| **Susceptibility** | *Where are slopes predisposed?* | Terrain, geology, land cover, past inventories | Static (no time) | Mature. Tells you *where*, never *when*. |
| **Hazard forecasting (rainfall-triggered)** | *Will landslides occur in this area in the next N days?* | Antecedent rainfall, soil moisture, rainfall forecasts + susceptibility | Hours to ~2 weeks | Feasible at **regional / district** scale with modest skill. Slope-scale timing is not achievable from satellites alone. |
| **Precursor monitoring (slow → fast slopes)** | *Is this specific slope accelerating towards failure?* | InSAR / optical offset tracking time series | Weeks–months, *only* for slopes that creep first | Works for a subset of large landslides (Intrieri et al. 2019). Many rainfall landslides show no detectable precursor. |

**Seven Hills implements the third row (the main engine) and provides the fourth row as a
watch-list module.** Detection models are used only for building better labels, never as a
"prediction".

## 2. The Nepal case studies and what they teach

### 2.1 August 2026 Langtang / Rasuwa disaster: a warning about scope
On 26 August 2026 a rock-ice avalanche from the Langtang Lirung massif turned into a long-runout
debris flow down the Bhote Koshi / Trishuli, devastating Rasuwa and Nuwakot and Gyirong in Tibet.
The official toll in Nepal reached **5,366 dead and 1,370 missing** (NDRRMA, 3 Dec 2026), Nepal's
deadliest disaster since the 2015 earthquake.

Key facts for system design:
- **No rain was reported** at Rasuwa that morning. ERA5 (retrieved here) shows only 4–16 mm/day
  near the site in the preceding ten days. **A rainfall-driven landslide forecaster, including
  ours, NASA's LHASA and every published Nepal ML model, would not have flagged this event.** We
  say this plainly instead of tuning a demo to "catch" it.
- Satellite imagery reportedly showed the ice mass **moving and accelerating in the weeks before
  collapse**. This is exactly the precursor-monitoring case, which is why Seven Hills has a second
  track that ranks moving slopes **upstream of settlements**, not just slopes in settlements.
- The flash-flood sensors were tuned to monsoon floods and the upstream stations were destroyed.
  Lesson: alert logic must assume **sensor loss** and include **runout / downstream exposure**.

### 2.2 September 2024 Kathmandu-valley monsoon event: in scope
On 26–28 September 2024 extreme late-monsoon rainfall caused floods and hundreds of landslides
across Bagmati Province (ERA5 near Kathmandu: 57.6, 127.6 and 173.2 mm on 26, 27 and 28 Sept).
BIPAD records **1,001 landslide incidents in 2024** (Nepal local dates), the most in the 2016–2024 record. This is
the primary **historical-disaster test** for Seven Hills: the model is trained only on 2016–2023,
then asked what it would have said on the days before.

## 3. Pretrained / foundation models: compared and selected

| Model | What it is | Relevance | Decision |
|---|---|---|---|
| **Prithvi-EO-2.0** (NASA/IBM, 300M/600M, multi-temporal HLS) | ViT-MAE geospatial foundation model, TerraTorch fine-tuning | Strong for **mapping** landslides from imagery. Fine-tuned on Landslide4Sense in NASA-IMPACT's 2026 World Landslide Congress materials | **Recommended for the detection / label-building module** (Phase 3). Needs a GPU to fine-tune. |
| **TerraFM** (2025, 120M) | Multisensor (S1+S2) foundation model | Self-reported 43.1 landslide-IoU vs 31.5 for Prithvi-EO-2.0 on Landslide4Sense | Promising, but results are author-reported. Benchmark both before choosing. |
| **Clay v1.5** | Open multi-sensor embeddings | Used as auxiliary context for CNN landslide detection (arXiv 2606.14081) | Good, cheap embedding source for static per-district context. |
| **TerraMind, SatMAE, DOFA** | Other EO foundation models | No landslide forecasting results found | Not selected. |
| **Weather foundation models** (GraphCast, Aurora, ECMWF AIFS) | Global ML weather forecasts | The forecast skill of the *rainfall input* dominates landslide forecast skill at 1–10 days | Treated as interchangeable **rainfall forecast providers**. We evaluate with archived **GFS** forecasts because a lead-time archive exists (from 2024). ECMWF / AIFS are drop-in upgrades. |

**Why foundation models are *not* the core of the forecaster.** The forecasting target
(landslide impacts on a future day) is driven by *future rainfall on a predisposed slope*. Image
foundation models encode *what the ground looks like*, which changes slowly and is already
captured by susceptibility. With about 3,800 labelled incidents, a well-regularised gradient-boosted
model on physically meaningful hydro-meteorological features is the stronger and more honest
choice. This matches NASA LHASA 2.0 (XGBoost) and Doerksen et al. 2026 (tabular classifier on top
of embeddings). Foundation-model embeddings enter as optional static features, and we keep them
only if they improve the time-forward test.

## 4. Datasets and data sources

| Need | Selected source | Access | Notes / risks |
|---|---|---|---|
| **Labels (impact landslides)** | **BIPAD portal (NDRRMA)** verified incidents, training 2016–2024, sealed hold-out 2025–2026; district + local date + casualties | Public API (`sevenhills/bipad_api.py`). An earlier CSV export (copy from the MIT-licensed `landslide-forecast-nepal` repo) had every date one day early and is kept only for that audit | Impact-based (police / local reports), so **reporting bias** (roads, populated areas). Reporting increases over time (2024: 1,001). Every record names its municipality and ward, but its point is usually a ward reference point (in 83% of wards with 5+ incidents, all share one), so it locates a ward, not a slope. The forecast unit is the **district**; a municipality-level model is now possible with public data and is untested. |
| Labels (physical landslides, timed) | Burrows et al. 2023, Sentinel-1-timed monsoon inventory (2015, 2017–19), Zenodo 7970874 | Open | Used for independent checking of within-district patterns. |
| Labels (long inventory) | BGS/NERC 12,838 monsoon landslides 1988–2018 | data.gov.uk | Annual resolution only. Good for susceptibility, not daily timing. |
| Global context | NASA Global Landslide Catalog / Cooperative Open Online Landslide Repository | Open | Sparse in Nepal. Not used for training. |
| **Rainfall + soil wetness (observed), primary** | **NASA POWER (MERRA-2)**: PRECTOTCORR, GWETTOP / GWETROOT / GWETPROF, 2001 → present | No key, no quota | Coarse (0.5°), so it smooths mountain storms. Chosen as primary because it is complete and leakage-clean. |
| Rainfall + soil moisture, secondary | **ERA5** daily via Open-Meteo archive | No key, daily quota | 0.25°. Fetched incrementally. IMERG (needs an Earthdata login) is the planned upgrade. The pipeline is product-agnostic. |
| **Rainfall forecast (as issued)** | **GFS archived forecasts with lead time** (Open-Meteo previous-runs) | No key | Lets us score with the forecast that *would have been available*. The archive only holds values from **2024** on (earlier years return nulls), so as-issued skill covers one monsoon. |
| ✗ Rejected: CHIRPS daily | v3 daily is the pentad total disaggregated with ERA5 / IMERG timing | — | **Leakage trap:** a day's value is rescaled to its 5-day pentad, so "yesterday" carries information about the next days. Fine for climatology, wrong for a forecaster. |
| **Susceptibility** | **BGS METEOR** 90 m rainfall-triggered susceptibility of Nepal (2020) | Zenodo 18891753, ODbL | An independently produced, published layer. Used as a static covariate and to distribute district hazard within districts. |
| Terrain | Copernicus GLO-90 DEM | Public AWS | Relief, slope statistics per district. |
| Boundaries | OCHA COD 77-district boundaries | Open | Matches BIPAD's post-2015 district names. |
| Ground motion (precursor) | Sentinel-1 InSAR (COMET-LiCSAR / LiCSBAS, ASF HyP3 + MintPy, EGMS-style), Sentinel-2 offset tracking | Free, some need login | Phase 3. Limits: 6–12 day revisit, decorrelation in vegetated / snowy terrain, phase ambiguity for fast motion. |

## 5. Architecture and training choices

**Forecast unit:** district × issue-day. For each issue day *t* and horizon *H* ∈ {1, 3, 7} days:
*y = 1 if BIPAD records ≥1 landslide incident in the district during days t … t+H−1.*

**Information set at issue time** (enforced in code and checked by tests):
- Observed weather only up to day *t−1*. Reanalyses are published with a few days' latency. The
  operational mode would fill that gap with short-range forecasts or IMERG Early, and this is documented as a limitation.
- Rainfall forecasts for *t … t+H−1* in two modes: **(a) as-issued GFS** (honest), and
  **(b) "perfect forecast" observed rainfall** (an *upper bound* that shows how much skill better
  weather forecasts would add). **(b) is never reported as forecast skill.**
- Labels only from days before *t*. District history rates are computed **inside each training
  fold only**.

**Features:** antecedent rainfall sums (1, 3, 7, 14, 30, 60 d), antecedent precipitation index,
rainfall intensity relative to the district's training-period climatology, soil moisture in 3
layers and their 7-day changes, cumulative monsoon rainfall since 1 June, seasonality
(day-of-year sin/cos), static susceptibility statistics (METEOR mean / P90 / high-class
fraction), relief and slope statistics, district area, and the forecast rainfall for the horizon.

**Models compared:**
1. *Climatology*: district × month base rate (training years only).
2. *Rainfall-threshold baseline*: empirical antecedent-rainfall percentile rule, the classic
   intensity–duration family (Guzzetti et al.) adapted to daily data.
3. *Logistic regression* (standardised features).
4. **LightGBM with monotone constraints** (probability must not *decrease* with more rainfall or
   wetter soil), a physically consistent, auditable gradient-boosted model. **Selected.**

**Uncertainty:** a bagged ensemble (bootstrap over training *years*, so the spread reflects
year-to-year regime variability) gives a predictive interval for each probability. Calibration
uses isotonic regression fitted on the last training year (time-forward). Skill metrics get
95% block-bootstrap confidence intervals, resampling by district-month blocks so autocorrelated
days are not treated as independent.

## 6. Validation protocol (the most important part)

- **Primary: forward-chaining by year.** Train on years < Y, test on Y, for Y = 2019 … 2024.
  No future year ever informs a past prediction.
- **Purge gap** of 30 days between training end and test start, so multi-day label windows cannot
  straddle folds. Antecedent windows reaching back into training years are legitimate past information.
- **Spatial generalisation:** leave-one-province-out, to test unseen regions.
- **Leakage demonstration:** we also report the (inflated) score of a *random* split to show
  how much a careless split overstates skill.
- **Metrics:** PR-AUC (primary, since base rates are a few percent), ROC-AUC, Brier score and
  **Brier skill score vs climatology**, reliability diagram / expected calibration error, and at
  the operating alert threshold: hit rate (POD), false-alarm ratio, CSI, and **alert burden**
  (alert-days per district per monsoon).
- **Fatal-event recall:** the share of incidents with deaths that fell inside an active alert,
  and the alert lead time before them.
- **Historical disaster replay:** September 2024 (in scope) and August 2026 Langtang (shown as an
  out-of-scope failure mode).

## 7. Deployment architecture

```
            ┌───────────── daily 06:00 NPT job ──────────────┐
ERA5/IMERG ─┤ ingest → features (≤ t-1) ─┐                    │
GFS/ECMWF  ─┤ forecast rain (t … t+H)  ──┼─► ensemble model ─► calibrated p ± interval
METEOR/DEM ─┤ static layers  ───────────┘         │                     │
BIPAD      ─┘ labels (retraining, monthly)        ▼                     ▼
                                       alert rules (levels,     risk map (district +
InSAR/S2 offset ── precursor watch-list ──► hysteresis)   ──►   90 m susceptibility
tracking (Phase 3)  (accelerating slopes +                       overlay), JSON API,
                     downstream reach)                           SMS / CAP alerts
```

- **Batch, not streaming.** Inputs update daily, so a scheduled job (GitHub Actions / cron /
  Airflow) writes static GeoJSON + JSON. A static map then works on slow mountain networks and
  survives server outages.
- **Alerts in the Common Alerting Protocol (CAP) format**, so they can feed national SMS gateways.
  Alert levels use **hysteresis** (raise fast, lower slowly) to avoid flicker.
- **Fail-safe:** if inputs are missing (as when the Rasuwa stations were destroyed), the system
  says "*no data, treat as elevated*" instead of silently reporting low risk.

## 8. Roadmap

| Phase | Deliverable | Status |
|---|---|---|
| 1 | Research, data audit, this document | **Done** |
| 2 | Data pipeline, leakage-safe features, baselines, LightGBM ensemble, forward-chaining validation, Sept-2024 replay, interactive risk map, alert generator, **daily operational job** (`scripts/forecast_today.py`, frozen models, CAP output, no-data fail-safe, GitHub Actions schedule) | **Built in this repository** |
| 3 | Precursor track: InSAR (LiCSBAS / HyP3 + MintPy) and Sentinel-2 offset-tracking velocity time series, inverse-velocity failure-window estimation, downstream runout reach; Prithvi / TerraFM landslide mapping for better labels | Algorithms built; failure-window coverage measured on 600 held-out synthetic slopes. Real-data processing is the next research step (see below). |
| 4 | Operational pilot with partners (NDRRMA / DHM / ICIMOD), IMERG + ECMWF inputs, municipal-scale units with point-located labels, community feedback loop | Requires partnership |

### Next research step: a retrospective precursor test for Langtang 2026
*Was the August 2026 collapse detectable with free satellite data, and how early?*
- **Imagery exists.** Sentinel-2 L2A tile 45RUM has 89 scenes with less than 30% cloud between 6 Oct 2025 and 12 Aug 2026 (Earth Search STAC, public COGs). They are dense from October to April, sparse in the monsoon. The last clear scene is 12 Aug 2026, 14 days before the collapse.
- **Precision mismatch.** Optical offset tracking resolves about 1 m (a tenth of a 10 m pixel). The reported precursor (~10 mm/month) is about a thousand times smaller. If that figure is right, the signal is visible only to Sentinel-1 InSAR, where the 6–12 day revisit, snow and ice decorrelation, and phase ambiguity (see `max_measurable_velocity`) are the limits.
- **Seasonal confound.** Glaciers speed up every summer. A summer-2026 speed-up means nothing without the same season in 2024 and 2025 as a baseline.
- **InSAR feasibility, checked 14 Dec 2026** (`scripts/langtang_insar_feasibility.py`, `outputs/precursor/langtang_insar_*.csv`):
  - Three COMET LiCSAR frames cover the Langtang Lirung source area (019D_06217, 121D_06267 descending; 085A_06253 ascending).
    Their processed interferograms **stop between July 2024 and February 2025**, so none spans the months before the collapse.
    A retrospective test needs on-demand processing of 2025–2026 Sentinel-1 data (ASF HyP3, which needs a free NASA Earthdata
    login, or a local ISCE2 / SNAP chain).
  - Even then, phase InSAR is unlikely to see the source itself. Over the archive, mean coherence **above 5,500 m is 0.06–0.09**
    at 12, 24 and 48 days in all three frames, with no pixel above 0.4: the ice and rock faces decorrelate within one revisit.
    Between 4,000 and 5,500 m it is 0.18–0.37, usable in places; below 4,000 m up to 0.51.
  - **Conclusion:** for a high-altitude rock-ice source like this one, satellite precursor monitoring has to rely on **offset
    tracking** (Sentinel-2 optical, or Sentinel-1 amplitude), which resolves metre-scale motion, not millimetres. Phase InSAR
    remains the right tool for lower, vegetated or rocky slopes that creep before failing.
- **Plan (revised):** (1) locate the source area from post-event imagery; (2) Sentinel-2 offset tracking over 2023–2026 for
  metre-scale motion, with the same months of earlier years as controls; (3) Sentinel-1 amplitude offset tracking for the
  cloudy monsoon months; (4) InSAR via HyP3 only for the 4,000–5,500 m slopes below the source; (5) run `precursor.analyse`
  blind, using data only up to each date, and report when, if ever, it would have raised "accelerating".

## 9. Key sources
- Doerksen K. et al. (2026) *AI-powered sub-seasonal forecasting of monsoon-triggered landslide impacts in Nepal*, npj Natural Hazards, doi:10.1038/s44304-026-00282-9 — https://github.com/kelsdoerksen/landslide-forecast-nepal
- Stanley T. et al. (2021) *Data-driven landslide nowcasting at the global scale* (LHASA 2.0), Frontiers in Earth Science — https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2021.640043
- Burrows K. et al. (2023) *Retrieval of monsoon landslide timings with Sentinel-1*, GRL — https://zenodo.org/records/7970874
- BGS METEOR Nepal rainfall-triggered susceptibility map — https://zenodo.org/records/18891753
- Szwarcman D. et al. (2024) Prithvi-EO-2.0, arXiv 2412.02732. TerraFM, arXiv 2506.06281. Clay–CNN hybrids, arXiv 2606.14081
- NASA-IMPACT World Landslide Congress 2026 AI workshop — https://github.com/NASA-IMPACT/world-landslide-congress-2026
- Intrieri E. et al. (2019) *Forecasting the time of failure of landslides at slope-scale: a literature review*, Earth-Science Reviews. Fukuzono (1985) inverse-velocity method
- Assessment of landslide pre-failure monitoring with satellite InSAR — https://doi.org/10.3390/geosciences7020036
- Review of Nepal landslide inventories 2010–2021, Natural Hazards (2025) — https://durham-repository.worktribe.com/OutputFile/3798605
- 2026 Nepal–Tibet floods — https://en.wikipedia.org/wiki/2026_Nepal%E2%80%93Tibet_floods ; UN News — https://news.un.org/en/story/2026/08/1168233
