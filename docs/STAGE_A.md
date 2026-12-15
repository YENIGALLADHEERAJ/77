# Seven Hills, Stage A: research report and recommendation

*Written 15 December 2026. Extends the existing Nepal and world landslide system; it does not restart it.
Companion documents: `docs/RESEARCH.md` (Nepal), `docs/VALIDATION.md`, `docs/WORLD.md`, `docs/DATA_LICENSES.md`.*

## 0. How to read this report

Every claim is tagged:

- **[V]** verified this session from a page or file I retrieved (source in the text).
- **[L]** measured on this repository's own data (command and file named).
- **[U]** unverified: from memory, a search snippet, or an author's self-report. Do not cite it until checked.
- **[A]** an assumption or a judgement of mine.

**Stage A is partly done.** Done: the closest prior work, the Indian label and rainfall audit, the model licence
check, the GSoC 2027 calendar, and the recommendation. Not done: a systematic literature search (one pass of
web search is not one), Planetary Computer / Earth Engine / Sentinel access review, flood datasets beyond two
systems, and SIH 2027 dates. Section 9 lists what is still open.

## 1. Recommendation in one paragraph

**Headline research question:** *In a region with few labelled landslides (India first), does a model trained
on pooled data from other regions and then recalibrated with the small local record forecast
rainfall-triggered landslides better than a local-only model, and are its probabilities still calibrated?*
This builds on assets that already exist: a leakage-safe pipeline, a sealed Nepal hold-out, a world layer with
leave-continent-out tests, and a daily operational job. Floods are deferred (section 6). A neural or
foundation-model component is not the core; it is tested only as a challenger. The biggest risk is not the
method but **India's label record**, which section 4 shows is thin after 2018.

## 2. Existing systems: what they do and where they stop

| System | What it does | Evidence | Gap relevant to us |
|---|---|---|---|
| **NASA LHASA 2.x** | Machine-learning probability of landslide occurrence on a ~1 km grid, daily, global | [V] repo `nasa/lhasa`; Stanley et al. 2021 (Frontiers in Earth Science, doi:10.3389/feart.2021.640043): version 2 was twice as likely as version 1 to predict historical landslides at the same global false-positive rate | [V] Same paper: v2 "failed to predict a probability greater than 0.12 for the majority of landslides" in several inventories (GLC, LRC, USLI, Australia, Burundi, Rio de Janeiro), and accuracy diverged strongly between inventories. Direct evidence that one global model does not transfer evenly |
| **Doerksen et al. 2026**, npj Natural Hazards, doi:10.1038/s44304-026-00282-9 | District-wise landslide impact forecast over a 14-day window for Nepal, from topography, antecedent rainfall and sub-seasonal rainfall forecasts; satellite embeddings via a tool called LandslideNet | [V] abstract read: trained on 2016–2022 impact records, shown on the 2023 and 2024 monsoons with F1 of 0.7 or more. Full text was a PDF I could not extract, so methods, split design and calibration are **not read** | Closest prior work. Single country, one 14-day horizon; the abstract mentions no cross-region transfer and no calibration. Not a claim about the full paper |
| **GSI Regional Landslide Forecasting System, Darjeeling–Kalimpong** | Rainfall-threshold model combined with expert review, daily bulletins | [V] full text read, Scientific Reports 2026 (s41598-026-72605-9; code zenodo.org/records/21848646). 2,316 block-days over 373 monsoon days in 11 units, 521 landslides; 361 correct predictions, 1,862 true negatives, 19 missed alerts, 74 false alerts (EDuMaP framework) | Errors were mostly over-warning. Skill is for the hybrid system, not the model alone. Rainfall inputs (NCUM forecasts) were not independently verified. No study of how stakeholders act on the bulletins. Data only on request. A concrete India comparison target and partner route, and a source of post-2018 Indian events |
| **GSI + BGS LANDSLIP** | Regional early warning from terrain-specific rainfall thresholds; daily bulletins since the 2020 monsoon in Darjeeling and the Nilgiris | [V] PIB release 1777174 (2 Dec 2021). Plan to be operational in 10 states from 2025 is a 2021 plan; current status [U] | Rainfall-threshold, region-by-region calibration; no published cross-region transfer found |
| **Google Flood Hub** | ML river forecasts up to 7 days, over 80 countries (blog) or 150+ (product page); covers India and Bangladesh | [V] Google Research pages; Nature paper "Global prediction of extreme floods in ungauged watersheds" (PMC10954541) | Floods only. It is the model for how to transfer to ungauged regions |
| **GloFAS** (Copernicus / ECMWF) | Global flood forecasting, ~5 km grid | [V] PMC10954541 | Floods only |
| **Prithvi-EO-2.0** | Geospatial foundation model for mapping, not forecasting | See section 3 | Detection, not hazard timing |

**Ungauged-basin hydrology is the strongest precedent**: Google trained one model on all gauges and tested it
on held-out basins, beating GloFAS out of sample [V, PMC10954541]. The same logic (one pooled model, tested on
unseen places) is what we propose for landslides. That is a methodological analogy, not evidence it will work.

## 3. Pretrained models

| Model | Licence | Compute | Verdict |
|---|---|---|---|
| **Prithvi-EO-2.0** (tiny 5M, 100M, 300M, 600M; ViT masked-autoencoder, HLS 30 m, 4.2M pretraining samples) | Repo is MIT [V, GitHub NASA-IMPACT/Prithvi-EO-2.0]. The Hugging Face card did not show a licence field in my scrape: **check the weights licence on the Hub before use [U]** | Official notebook runs on a Colab T4 [V, HF model card] | Use for **label building** (mapping), not for forecasting |
| Landslide4Sense benchmark result | mIoU 29.4 (300M), 28.6 (600M) [V, NTRS paper] | n/a | Low absolute numbers: a mapping model here is a rough tool, not ground truth |
| TerraFM, Clay, TerraMind, SatMAE, DOFA | Not checked this session | n/a | [U] The 43.1 vs 31.5 IoU claim for TerraFM in `RESEARCH.md` is author-reported and unverified |

**Techniques.** For a ~1,500-label problem, my judgement is [A]: gradient boosting with monotone constraints
stays the base model; a small sequence model (LSTM/TCN) is a challenger on forward-chaining folds only;
LoRA, contrastive pretraining and GNNs are not justified by the label count and are excluded unless an
experiment says otherwise. Self-supervised pretraining of the foundation model is not something we can afford or
need.

## 4. Datasets, India audit

| Dataset | Verified facts | Limits |
|---|---|---|
| **NRSC / ISRO Landslide Atlas** | ~80,000 landslides, 1998–2022, 17 states and 2 UTs (Himalaya and Western Ghats); seasonal (2014 and 2017 monsoon, pan-India), event-based and route-wise inventories; high-resolution optical and Sentinel data [V, nrsc.gov.in] | **Seasonal, not daily**: cannot label a daily forecast. Download terms and format not confirmed [U]. Useful for susceptibility and as an independent check |
| **GSI National Landslide Susceptibility Mapping** | 1:50,000, 2013–2020; inventory from the GSI website and BHUKOSH portal [V, PMC12847720; MDPI 10(3):114] | Static susceptibility, not timing. Licence [U] |
| **IMD gridded rainfall** | 0.25°, daily, 1901–2024 on the IMD portal; Earth Engine copy to 2025-12-30; up to 6,955 gauges; day ends 08:30 IST; cite Pai et al. 2014 (MAUSAM 65:1); non-commercial reuse [V] | Non-commercial: same constraint class as UGLC. 24-hour total ends 03:00 UTC, so align with the existing t−1 rule |
| **UGLC in our pipeline** | **India: 1,489 cell-days, 212 cells, 591 fatal [L]** (`data/interim/world/events.parquet` joined to `cells.parquet`, iso3 = IND). By year: 2007 75, 2010 198, 2015 172, 2017 175, 2018 146, **2019 6, 2020 3, 2021 2, 2022 1, 2023 6** | **Effectively ends in 2018** (18 rows from 2019). CC-BY-NC |
| UGLC, other countries [L] | USA 8,918, Italy 3,460, UK 1,002, Colombia 853, Philippines 747, Nepal 646, China 454 | Heavily skewed toward North America and Europe |

**What this means (the key finding).** India has enough labels (about 1,500 cell-days, 212 cells) to test
*spatial* transfer inside 2006–2018, but **no usable recent period**, so it cannot serve as a
forward-in-time hold-out. A credible India test is therefore leave-India-out inside the same years, not "train
on the past, test on 2024". Recent Indian labels would have to come from a new source (news-mined events, state
disaster authority records, or a mapping model on post-event imagery). That is a data task and a partnership
task, and I have not found an Indian equivalent of BIPAD [U: only one search done].

## 5. Research gap and contribution

**Candidate gap [A, supported but not established].** Cross-region transfer for landslide *susceptibility* (static maps)
is well studied: I saw titles from 2025–2026 on cross-regional transfer learning [V titles only: Wang 2025,
Kong 2025, Su 2025; a 2026 Springer paper on data-rich to data-sparse]. In a second pass (10 results on
daily forecasting, plus the Doerksen abstract) I again found no paper testing transfer of *dynamic,
rainfall-triggered, calibrated forecasting* to an unseen country. Two things point the same way: LHASA v2
reports uneven accuracy across inventories [V], and Doerksen 2026 is single-country by its abstract [V].
That is two web passes, not a systematic review, so the novelty claim still waits on item 1 of section 9.
Overlap check, abstracts read [V]: arXiv 2605.17419 (Ozeki et al., May 2026) makes models robust to rainfall-forecast
displacement, tested on two years across 19 regions of Japan, with no cross-country transfer; Nature Communications
2023 s41467-023-38135-y (Italy, 20 years) is a single-country deep-learning forecast. Neither tests transfer to an
unseen country. Still unread: Springer s10064-026-05231-4 (CNN-LSTM daily probabilities at 15 m) and the
Doerksen full text. A 2026 Scientific
Reports snippet also supports a method point: random cross-validation gives biased assessment in regional
landslide prediction [V snippet], which agrees with this repo's leakage rules.

**Hypotheses (to pre-register before running).**

- **H1.** For a held-out country, a pooled model plus local recalibration reaches higher PR-AUC than a
  local-only model when the local record has fewer than N events.
- **H2.** Local recalibration improves the Brier score and expected calibration error versus the pooled model
  uncalibrated.
- **H3 (supporting ablation).** GEFS ensemble spread improves calibration or cuts false alarms. The sealed
  Nepal hold-out found no established GFS gain at 3 days, so this may be null, and a null is reportable.

**What already exists to build on [L/V from repo docs].** Leave-continent-out results on a world model: on an
unseen continent, ROC-AUC about 0.57–0.78, below in-region skill (`outputs/world/leave_continent_out.csv`).
That is the starting baseline H1 must beat, using country rather than continent.

## 6. Floods

Deferred. Reasons [A]: the current pipeline, labels and validation are landslide-specific; the strongest
existing flood systems (Flood Hub, GloFAS) are operational and well evaluated, so a student project would
not add research value by matching them on rivers; and the brief itself asks not to solve everything at once.
Revisit in Stage E if the transfer method generalises, using Google's ungauged-basin protocol as the design.

## 7. Evaluation design (fixed before any training)

- **Splits:** leave-country-out (India, Nepal, others), then leave-region-out within India (Himalayan states
  versus Western Ghats). No random splits. Nepal 2025–2026 stays sealed and is not used.
- **Metrics:** PR-AUC (primary), ROC-AUC, Brier score and skill versus climatology, expected calibration
  error, hit rate and false-alarm ratio at the operating threshold, alert-days per cell per season.
  Block-bootstrap 95% intervals by cell-month.
- **Baselines:** climatology; rainfall-threshold rule; local-only LightGBM; pooled model without
  recalibration; LHASA output as an external comparison if its archive is accessible [U].
- **Label-count sweep:** train the local model on 10, 30, 100, 300 events to draw the data-efficiency curve.
  This is the figure the paper needs.
- **Failure analysis:** per-state skill, reporting-bias check (road and population density), and
  non-rainfall events (earthquake, ice) excluded and named.
- **Presence-only caveat:** negatives are days without a report in monitored cells, so absolute scores are
  not comparable to studies with complete inventories.

## 8. Feasibility, cost, risk

| Item | Estimate | Basis |
|---|---|---|
| Compute for the core study | CPU only; no GPU needed | Existing pipeline is LightGBM [L, HANDOVER.md] |
| GPU use | Optional: Prithvi label mapping, sequence challenger | Colab T4 runs the official Prithvi notebook [V] |
| Storage | Under 10 GB more for IMD rainfall and India static layers | [A]; local raw data is about 4.5 GB now |
| Time | Roughly 6 to 8 weeks part-time to a first pre-registered result | [A] |
| Money | Near zero for the core study | Free data; IMD terms are non-commercial |

**Top risks.**

1. **India labels end in 2018** (section 4): a credible India validation needs a new recent source. GSI's
   2020–2023 Darjeeling record (521 landslides) exists but is available only on request.
2. **Licences:** UGLC and IMD are non-commercial. That is fine for research and GSoC-style open source, but it
   blocks a commercial product built on the trained weights [A: confirm each licence's wording].
3. **Novelty:** unconfirmed until the systematic search and a full read of Doerksen 2026.
4. **Result may be null.** A pooled model may not beat local-only. The sealed-test discipline makes a null
   result publishable as a negative result, but be ready for it.

## 9. Open Stage A items (not done)

1. Systematic search for transfer in dynamic landslide forecasting (Scopus/Web of Science, arXiv, EarthArXiv).
   Partly done: Doerksen 2026 abstract and the LHASA v2 paper's results text are read. Still to do: Doerksen
   full text (needs the PDF) and Springer s10064-026-05231-4. The GSI Darjeeling evaluation is now read in full.
2. Confirm Hugging Face weights licences for Prithvi and any model we would ship.
3. Indian label sources after 2018: state disaster authority records, GSI bulletins, NDEM, news mining. Check
   download terms for the NRSC atlas and BHUKOSH.
4. Planetary Computer, Earth Engine and Sentinel access terms; SMAP and IMERG access.
5. Flood datasets (for the deferred flood stage).
6. Competitions, below.

## 10. Opportunities

**GSoC 2027 [V, developers.google.com/open-source/gsoc/timeline]:** organisation applications 18 Jan to 2 Feb
2027; organisations announced about 18 Feb; contributor applications open 15 Mar 2027 at 18:00 UTC (the close
date was not in what I read, and the 2026 window closed 31 March). Eligibility rules for a student were **not
verified**; read the official FAQ before planning. Candidate organisations active in 2026 [V, gsocorganizations.dev and
summerofcode.withgoogle.com]: OSGeo, 52°North, PEcAn Project. The 2027 list appears only in February 2027, so
nothing here is a promise of participation. To be a credible applicant: merge small, useful pull requests
into a chosen project first, and package our components (for example the leakage-safe validation harness or the
CAP alert writer) as standalone libraries.

**Smart India Hackathon:** the 2026 cycle had a Disaster Management theme on sih.gov.in, with a submission
deadline of 20 September 2026 [V from search snippets of sih.gov.in and a listing]; that cycle is over and
2027 dates are unknown. A landslide-related problem statement for the Northeast was mentioned in a social
media post [U]. Do not assume eligibility; check the 2027 rules when published.

**Collaboration targets with real work on this problem [V]:** GSI (national landslide forecasting plan),
NRSC/ISRO (atlas), IMD (rainfall), British Geological Survey (LANDSLIP partner). The GSI Darjeeling–Kalimpong evaluation (Scientific Reports 2026) is the one confirmed public Indian
validation study; its authors' data is available on request. Names of IIT/IISc groups were not researched;
do that in Stage E.

## 11. Decision requested

Approve **direction A**: write Stage B, a pre-registered proposal with H1 to H3, the leave-country-out
protocol, and a data-acquisition plan for post-2018 Indian labels. No new model code until it is approved.

## Sources actually retrieved this session

- Prithvi-EO-2.0: github.com/NASA-IMPACT/Prithvi-EO-2.0; huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M; arXiv 2412.02732; NTRS 20240015391
- Doerksen et al. 2026: nature.com/articles/s44304-026-00282-9
- NRSC Landslide Atlas: nrsc.gov.in/nrscnew/resources_atlas_landslide.php
- GSI NLSM: PMC12847720; mdpi.com/2220-9964/10/3/114
- IMD gridded rainfall: imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html; Earth Engine IMD/RAINFALL catalogue page
- LANDSLIP / GSI: pib.gov.in PRID 1777174
- LHASA: github.com/nasa/lhasa; NTRS 20220008839
- Flood Hub / GloFAS: research.google blog; sites.research.google/gr/floodforecasting; PMC10954541
- GSoC: developers.google.com/open-source/gsoc/timeline; gsocorganizations.dev
- SIH: sih.gov.in/sih2026PS (snippet only)
- Doerksen abstract (read), GSI Darjeeling validation: nature.com/articles/s41598-026-72605-9 (abstract and caveat from search excerpt), zenodo.org/records/21848646; LHASA v2: frontiersin.org/journals/earth-science/articles/10.3389/feart.2021.640043/full; arXiv 2605.17419 and two other papers (titles only)
- Transfer-learning susceptibility titles: Springer s12517-026-12653-7, ScienceDirect S1674987125002178, S1342937X2400306X, S1674987125000581, Springer s44268-026-00109-6 (titles and snippets only; not read)
- Repository measurements: `data/interim/world/events.parquet`, `cells.parquet`, `outputs/world/label_counts.json`, `outputs/world/leave_continent_out.csv`
