# Seven Hills, Stage B: research proposal (draft for approval)

*Written 15 December 2026. Follows `docs/STAGE_A.md`. **Nothing here has been run.** No model code is written
until this is approved, and the test below is to be committed as a docstring before any result exists, as with
`holdout.py`, `era5_study.py` and `world/forecast_skill.py`.*

## 1. Problem

Daily landslide-hazard forecasting needs labelled landslides, and the places that need it most often have few.
India has the demand and the data are thin: our catalogue holds 1,489 usable India cell-days (212 cells) and
almost none after 2018 (`STAGE_A.md` section 4). A pooled model trained elsewhere is the obvious fallback, but
published evidence says global models transfer unevenly: NASA LHASA v2 gave probabilities of 0.12 or less for
the majority of landslides in several inventories (Stanley et al. 2021). It is not known how much of a pooled
model's skill survives in an unseen country, how much a small local record recovers, or whether the
probabilities stay calibrated.

## 2. Research question and claim we are allowed to make

**RQ.** For a country excluded from training, how does forecast skill and calibration change as the number of
its own labelled events grows from 0 to a few hundred, for a model pooled from other countries?

**Contribution if it works:** a measured data-efficiency curve and a recalibration recipe, with a leakage-safe
protocol others can rerun. **If it does not work:** a documented negative result. Neither is an operational
warning claim.

**What we will not say:** that the method is new in general. Stage A found no paper doing this for daily
rainfall-triggered forecasting, but that rests on two web passes, not a systematic review, and the Doerksen 2026
full text is unread. The paper's novelty sentence is written only after item 1 of `STAGE_A.md` section 9 closes.

## 3. Pre-registered design

**Unit and label.** As in the world layer: 0.5° cell × issue day, horizon H = 3, label = at least one catalogued
rainfall-triggered landslide in the cell during days t … t+2. Negatives only in monitored cell-years (a landslide
in that cell in the previous 3 years). Rain: NOAA CPC, observed rain to t−1. No rain forecast (variant "none"),
so the result is not entangled with the GEFS test. All of this is the existing pipeline (`world/pipeline.py`).

**Targets (each excluded entirely from the pooled training set for its own test):** India (headline), then
every other country with at least 300 label cell-days, to show the result is not India-specific. From the
current 2006–2023 counts that list includes the USA, Italy, UK, Colombia, Philippines, Nepal, Canada and China; the exact list is
fixed by a script before any model is fitted.

**Time protocol (strictly forward).**
- Pooled training: other countries, years ≤ 2012, 30-day purge.
- Local adaptation set for the target: target-country events with year ≤ 2012 only, drawn at random in
  several repeats of N events.
- Test: target country, 2013–2018. Rows identical for every method. Nothing after 2012 reaches any model.
- This is stricter than `leave_continent_out` (train to 2015, test 2016–2018): it also keeps the *other
  countries'* concurrent weather out of the training set.
- Because the catalogue is nearly empty after 2018, test years end at 2018 and are stated as such.

**Methods compared (same features, same LightGBM config `CFG`, same seeds).**
1. `climatology`: target cell × month rate from the adaptation set.
2. `threshold`: antecedent-rain percentile rule fitted on the adaptation set.
3. `local`: LightGBM trained only on the N adaptation events.
4. `pooled0`: pooled model, zero local data (N = 0).
5. `pooled+recal`: pooled model, then isotonic recalibration fitted on the adaptation set.
6. `pooled+tune`: pooled model continued with N local events (boosting on top, small learning rate).
7. `pooled+local mix`: weighted pooling, local events up-weighted by a factor chosen on a validation block
   *inside* the adaptation years, never on the test years.

**Label-count sweep.** N ∈ {0, 10, 30, 100, 300} events, 20 random repeats per N where the target has enough.
Cells at N above the target's available count are skipped, not padded.

**Metrics (identical to existing validation).** PR-AUC (primary), ROC-AUC, Brier skill versus the
climatology, expected calibration error, and hit rate and false-alarm ratio at the alert threshold chosen on the
adaptation years. Paired block bootstrap by cell × month, 95% intervals, differences on identical rows.

**Hypotheses and decision rules (fixed now).**
- **H1 (skill).** At N = 30 and N = 100 in India, `pooled+recal` or `pooled+tune` has PR-AUC above `local`,
  with the 95% interval of the paired difference above zero. Supported only if H1 holds at both N values.
- **H2 (calibration).** At N = 0 versus N = 100, recalibration lowers expected calibration error in India, 95%
  interval of the paired difference below zero.
- **H3 (breadth).** H1 holds, on the same rule, in at least half of the other target countries. If India
  passes and the others do not, the result is reported as India-specific, not general.
- **Null outcome.** If H1 fails, the report says that pooling does not beat local-only at these N, and gives the
  curve anyway. This is a publishable negative result and is not tuned away.

**Sealed and untouched.** Nepal 2025–2026 stays sealed. No test-year tuning. Model hyper-parameters are the
published `CFG`; only the mixing weight in method 7 is tuned, on a validation block inside the adaptation years.

**Known weaknesses stated in advance.**
- Presence-only labels and uneven reporting: absolute scores are not comparable with complete-inventory studies.
- Test labels for India fall in 2013–2018 (857 cell-days, summing the Stage A yearly counts for 2013–2018; the script confirms): enough to compare methods, small for narrow intervals. A short interval is not guaranteed.
- CPC 0.5° rain smooths mountain storms. IMD 0.25° would help but is non-commercial and covers India only, so
  it is a follow-up, not part of this test.
- India events 2006–2012 number 614 cell-days (same yearly counts), so N = 300 may be near the ceiling for India alone.
- A catalogue is not the same as the GSI operational record (Darjeeling 2020–2023). Comparing to GSI's skill needs
  their data and a different unit (block-day), and is outside this test.

## 4. Deliverables and order of work

1. Write `sevenhills/world/transfer_test.py` with this section as its docstring; commit **before running**.
2. Script that fixes the target-country list and available N per country; commit its output.
3. Unit tests: no row after 2012 in any training or adaptation frame; target country absent from pooled
   training; identical test rows across methods (extend `tests/test_leakage.py`).
4. Run once; write `outputs/world/transfer_*.csv` and a short result section in `docs/WORLD.md`.
5. If H1 and H2 hold in India: a second, separate pre-registration for adding IMD rainfall and, if GSI data is
   obtained, a post-2018 India test.

## 5. Cost and time

CPU only; the existing LightGBM ensemble trains in minutes per fold [L, HANDOVER.md says all steps are CPU].
Estimated 2–3 weeks part-time to a first result, mostly the sweep and the bootstrap. No cloud cost.

## 6. What stays out of scope here

Floods, foundation-model fine-tuning, neural challengers, imagery, and any alert wording. They can enter
later as separate, separately registered tests. The sequence-model challenger (HANDOVER step 4) fits as a
method 8 in a second paper only if this one is positive.

## 7. Decisions needed from you

1. Approve the design in section 3, or change the target list, the N values or the 2012 cut-off.
2. Whether to ask GSI for the 2020–2023 Darjeeling record (via a faculty or a mentor), since it would give India
   a post-2018 test; this needs a person, not code.
3. Code licence for the repository (still open from the handover); it matters before the GSoC pitch.
