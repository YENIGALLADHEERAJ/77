"""Write docs/VALIDATION.md from the saved validation outputs (numbers are never typed by hand)."""
from __future__ import annotations

import json

import pandas as pd

from . import config

VAL = config.OUTPUTS / "validation"
REP = config.OUTPUTS / "replay"
NAMES = {"climatology": "Climatology", "rain_threshold": "Rain threshold", "logistic": "Logistic",
         "sevenhills": "**Seven Hills**"}
FUT = {"none": "no rain forecast", "perfect": "observed future rain (upper bound)", "gfs": "GFS as issued"}


def _f(x, d=3):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def _p(x):
    return "–" if pd.isna(x) else f"{100 * x:.0f}%"


def _score_table(df, h):
    g = df[df["h"] == h]
    lines = ["| Model | Rain input | PR-AUC [95% CI] | ROC-AUC | Brier skill vs climatology [95% CI] | ECE |",
             "|---|---|---|---|---|---|"]
    order = {"climatology": 0, "rain_threshold": 1, "logistic": 2, "sevenhills": 3}
    for _, r in g.sort_values(["fut", "model"], key=lambda s: s.map(order) if s.name == "model" else s).iterrows():
        lines.append(f"| {NAMES[r.model]} | {FUT[r.fut]} | {_f(r.PR_AUC)} [{_f(r.PR_AUC_lo)}–{_f(r.PR_AUC_hi)}] | "
                     f"{_f(r.ROC_AUC)} | {_f(r.BSS_vs_clim)} [{_f(r.BSS_lo)}–{_f(r.BSS_hi)}] | {_f(r.ECE, 4)} |")
    return "\n".join(lines)


def _get(df, h, m, f):
    r = df[(df["h"] == h) & (df["model"] == m) & (df["fut"] == f)]
    return None if r.empty else r.iloc[0]


def _findings(sm, sa, gs) -> list[str]:
    out = []
    for h in config.HORIZONS:
        s, c, ub = _get(sm, h, "sevenhills", "none"), _get(sm, h, "climatology", "none"), _get(sm, h, "sevenhills", "perfect")
        if s is None or c is None:
            continue
        sep = "intervals do not overlap" if s.PR_AUC_lo > c.PR_AUC_hi else "intervals overlap, so the gain is not established"
        out.append(f"- **Next {h} day(s), monsoon, no rain forecast:** Seven Hills PR-AUC {_f(s.PR_AUC)} vs climatology {_f(c.PR_AUC)} "
                   f"({(s.PR_AUC / c.PR_AUC - 1):+.0%}; {sep}). Brier skill vs climatology {_f(s.BSS_vs_clim)} "
                   f"[{_f(s.BSS_lo)}–{_f(s.BSS_hi)}]. With observed future rain (upper bound) PR-AUC rises to {_f(ub.PR_AUC)}, "
                   f"which shows what a better rain forecast is worth.")
    t, c = _get(sm, 3, "rain_threshold", "none"), _get(sm, 3, "climatology", "none")
    if t is not None and c is not None:
        out.append(f"- **The classic rainfall-threshold baseline is weaker than climatology** at district scale "
                   f"(next 3 days PR-AUC {_f(t.PR_AUC)} vs {_f(c.PR_AUC)}): one regional rain threshold ignores where and when "
                   "landslides are usually reported.")
    if gs is not None and len(gs):
        for h in (1, 3):
            g, n, c = _get(gs, h, "sevenhills", "gfs"), _get(gs, h, "sevenhills", "none"), _get(gs, h, "climatology", "none")
            if g is None or n is None or c is None:
                continue
            out.append(f"- **As-issued GFS, 2024 monsoon, next {h} day(s)** (same rows for all three): climatology {_f(c.PR_AUC)}, "
                       f"Seven Hills without forecast {_f(n.PR_AUC)}, with GFS {_f(g.PR_AUC)} [{_f(g.PR_AUC_lo)}–{_f(g.PR_AUC_hi)}]. "
                       "One season only: indicative.")
    w = _get(sm, 3, "sevenhills", "none")
    if w is not None:
        out.append(f"- **Alert trade-off (next 3 days, no forecast, monsoon):** the Warning level catches {_p(w.warning_POD)} of "
                   f"landslide windows, but {_p(w.warning_FAR)} of Warnings are not followed by a reported landslide, and "
                   f"{_p(w.warning_alert_rate)} of monsoon district-days are at Warning. "
                   f"{_p(w.fatal_POD_warning)} of windows with deaths or missing people were under a Warning. "
                   "Some false alarms are unreported landslides: BIPAD records impacts, not every slope failure.")
    return out


def _label_section(sm, gs, s24, lt) -> list[str]:
    a_path, b_path = VAL / "bipad_date_audit.json", VAL / "before_label_fix.json"
    if not a_path.exists():
        return []
    a = json.loads(a_path.read_text())
    off = a["offset_days_csv_minus_api"]
    md = ["## Label dates: a one-day shift, found and corrected (14 December 2026)", "",
          f"The 2016–2024 BIPAD CSV export used for the first version of this report is the same set of records as the public "
          f"BIPAD API, but its dates were converted from Nepal local midnight (00:00 +05:45) to UTC (18:15 the previous day) and "
          f"truncated, so **every incident sat one day before the day it happened**. Evidence "
          f"(`outputs/validation/bipad_date_audit.json`):", "",
          f"- All {a['matched']:,} of {a['csv_incidents']:,} CSV landslide incidents match an API record by title and district; "
          f"{a['share_one_day_early']:.1%} are exactly one day early ({off.get('-1', 0):,}). The other {a['csv_incidents'] - off.get('-1', 0)} "
          f"matched a same-titled incident on a neighbouring day, and {a['non_minus_one_matches_with_same_title_record_one_day_later']} "
          "of them also have a same-titled record exactly one day later.",
          f"- Shifting the CSV by one day reproduces the API's district-day event flags exactly "
          f"({a['district_day_event_flags_csv_plus_one_day_vs_api']['csv']:,} of "
          f"{a['district_day_event_flags_csv_plus_one_day_vs_api']['api']:,}).",
          f"- Example: the {a['example']['event']}, {a['example']['deaths']} deaths, is dated {a['example']['api_date']} by the API "
          f"and {a['example']['csv_date']} by the CSV.", "",
          "**Effect.** The shift put labels *earlier* than the real events. Features never saw rain after the true event, so it "
          "was not leakage, but the models were scored against the wrong day: each 'next H days' window really covered days "
          "t+1 to t+H. Labels now come from the API (local dates); every result in this report was re-run with the "
          "configuration unchanged."]
    if b_path.exists():
        b = json.loads(b_path.read_text())
        def now(df, h, m, f, col="PR_AUC"):
            r = _get(df, h, m, f)
            return None if r is None else r[col]
        rows = [("Monsoon, next 3 days: climatology PR-AUC", b["monsoon_h3_pr_auc"]["climatology"], now(sm, 3, "climatology", "none")),
                ("Monsoon, next 3 days: Seven Hills, no forecast", b["monsoon_h3_pr_auc"]["sevenhills_none"], now(sm, 3, "sevenhills", "none")),
                ("Monsoon, next 3 days: observed future rain (upper bound)", b["monsoon_h3_pr_auc"]["sevenhills_perfect"], now(sm, 3, "sevenhills", "perfect"))]
        if gs is not None:
            rows += [("2024 monsoon, as-issued GFS, next 3 days: climatology", b["gfs_2024_h3_pr_auc"]["climatology"], now(gs, 3, "climatology", "none")),
                     ("2024 monsoon, as-issued GFS, next 3 days: Seven Hills with GFS", b["gfs_2024_h3_pr_auc"]["sevenhills_gfs"], now(gs, 3, "sevenhills", "gfs")),
                     ("2024 monsoon, GFS: Brier skill vs climatology", b["gfs_2024_h3_bss"], now(gs, 3, "sevenhills", "gfs", "BSS_vs_clim"))]
        if s24 is not None:
            r = s24[(s24.h == 3) & (s24.fut == "gfs")]
            rows.append(("24–28 Sept 2024 replay: windows warned (GFS, next 3 days)", b["sept2024_h3_gfs_warned"],
                         float(r["warned(level>=2)"].iloc[0]) if len(r) else None))
        if lt is not None:
            g = lt[lt.fut == "gfs"]["lead_days"]
            rows.append(("24–28 Sept 2024 replay: mean lead time of warnings (days)", b["sept2024_h3_gfs_mean_lead_days"],
                         float(g.mean()) if len(g) else None))
        md += ["", "| Headline number | With one-day-early dates | With corrected dates |", "|---|---|---|"]
        md += [f"| {k} | {_f(x)} | {_f(y)} |" for k, x, y in rows]
    return md + [""]


def _holdout_section() -> list[str]:
    need = ["holdout_scores.csv", "holdout_paired.csv", "holdout_alerts.csv", "holdout_calibration.csv", "holdout_decision.json"]
    if not all((VAL / n).exists() for n in need):
        return []
    sc, pr = pd.read_csv(VAL / "holdout_scores.csv"), pd.read_csv(VAL / "holdout_paired.csv")
    al, ca = pd.read_csv(VAL / "holdout_alerts.csv"), pd.read_csv(VAL / "holdout_calibration.csv")
    dec = json.loads((VAL / "holdout_decision.json").read_text())
    name = {("climatology", "none"): "Climatology", ("sevenhills", "none"): "Seven Hills, no rain forecast",
            ("sevenhills", "gfs"): "Seven Hills, **GFS as issued**", ("sevenhills", "perfect"): "Seven Hills, observed future rain (upper bound)"}
    md = ["## Sealed hold-out: 2025–2026, never used before", "",
          "Every year to 2024 was used in development. **2025 and 2026 were not used for anything** until this test, whose design "
          "was committed to git before any prediction was scored (`sevenhills/holdout.py`). The models are the frozen operational "
          f"models exactly as the daily job loads them (trained on 2016–2024). Labels: BIPAD API, {dec['labels']['start']} to "
          f"{dec['labels']['end']}. Late entries in BIPAD can make the final weeks under-reported, which lowers scores.", ""]
    for subset, title in (("all", "All days"), ("gfs_window", "Monsoon windows with as-issued GFS (15 May – 15 Oct 2025 and 2026)")):
        g = sc[(sc.h == 3) & (sc.subset == subset) & (~sc.season_cal)]
        if g.empty:
            continue
        md += [f"### {title}, next 3 days", "",
               "| Model | Event windows | PR-AUC [95% CI] | ROC-AUC | Brier skill vs climatology | ECE |", "|---|---|---|---|---|---|"]
        for (m, f), lab in name.items():
            r = g[(g.model == m) & (g.fut == f)]
            if r.empty:
                continue
            r = r.iloc[0]
            md.append(f"| {lab} | {int(r.event_windows):,} | {_f(r.PR_AUC)} [{_f(r.PR_AUC_lo)}–{_f(r.PR_AUC_hi)}] | {_f(r.ROC_AUC)} | "
                      f"{_f(r.BSS_vs_clim)} | {_f(r.ECE, 4)} |")
        md.append("")
    md += ["Paired differences on identical rows (block bootstrap over district-months, 95% intervals):", "",
           "| H | Rows | Metric | Comparison | Difference [95% CI] |", "|---|---|---|---|---|"]
    for _, r in pr.iterrows():
        md.append(f"| {r.h} | {r.subset.replace('_', ' ')} | {r.metric} | {r.comparison} | {r['diff']:+.4f} [{r.diff_lo:+.4f} to {r.diff_hi:+.4f}] |")
    a = al[(al.h == 3) & (~al.season_cal)]
    if len(a):
        md += ["", "### Alerts at the frozen thresholds, next 3 days", "",
               "| Rows | Rain input | Year | Event windows | Warned (≥ Warning) | False-alarm ratio | Windows with deaths or missing | Of those warned |",
               "|---|---|---|---|---|---|---|---|"]
        for _, r in a.sort_values(["subset", "fut", "year"]).iterrows():
            md.append(f"| {r.subset.replace('_', ' ')} | {FUT.get(r.fut, r.fut)} | {r.year} | {int(r.event_windows):,} | {_p(r.hit_rate_warning)} | "
                      f"{_p(r.false_alarm_ratio)} | {int(r.fatal_windows)} | {_p(r.fatal_hit_rate_warning)} |")
    c = ca[ca.h == 3]
    if len(c):
        md += ["", "### Calibration by season, next 3 days, no rain forecast", "",
               "| Calibration | Season | Observed rate | Mean probability | Ratio | ECE | Brier |", "|---|---|---|---|---|---|---|"]
        for _, r in c.sort_values(["season_cal", "season"]).iterrows():
            md.append(f"| {'season-aware (pre-specified fix)' if r.season_cal else 'global (current)'} | {r.season} | {r.observed_rate:.2%} | "
                      f"{r.mean_p:.2%} | {r.ratio_p_to_observed:.2f} | {_f(r.ECE, 4)} | {_f(r.Brier, 5)} |")
        d = dec["season_calibration"]
        verdict = ("**Adopted:** the pre-registered rule passed, so the daily job now applies the season-aware layer (with its own "
                   "thresholds, chosen on the 2024 hold-out)." if d["adopt"] else
                   "**Not adopted:** the pre-registered rule (Brier improvement with a 95% interval below zero) did not pass, so "
                   "the daily job keeps the global calibration.")
        md += ["", f"Brier difference, season-aware minus global: {d['brier_diff']:+.6f} [{d['lo']:+.6f} to {d['hi']:+.6f}]. {verdict}"]
    return md + [""]


def _era5_section() -> list[str]:
    f = VAL / "era5_study.csv"
    if not f.exists():
        return []
    e = pd.read_csv(f)
    lab = {"PE - P": "ERA5 through t−1 (not available operationally)", "PE5 - P": "ERA5 through t−6 (operationally available)"}
    md = ["## Does ERA5 add anything beyond NASA POWER? (pre-registered, research only)", "",
          "ERA5 rain and soil moisture (Open-Meteo archive) added to the POWER features, forward-chaining 2019–2024, next 3 days, "
          "paired PR-AUC differences on identical rows (`sevenhills/era5_study.py`). ERA5 is published about five days late, so "
          "only the lagged variant could run in a daily job.", "",
          "| Rain forecast in model | Months | Variant | Event windows | PR-AUC POWER only | PR-AUC with ERA5 | Difference [95% CI] | Years better |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in e.iterrows():
        md.append(f"| {FUT.get(r.fut, r.fut)} | {r.subset} | {lab.get(r.comparison, r.comparison)} | {int(r.events):,} | {_f(r.PR_AUC_P)} | "
                  f"{_f(r.PR_AUC_variant)} | {r['diff']:+.4f} [{r.diff_lo:+.4f} to {r.diff_hi:+.4f}] | {int(r.years_better)} of {int(r.years)} |")
    prov = VAL / "era5_study_csv_dates_provisional.csv"
    if prov.exists():
        q = pd.read_csv(prov)
        r = q[(q.fut == "none") & (q.subset == "all") & (q.comparison == "PE5 - P")]
        if len(r):
            r = r.iloc[0]
            md += ["", f"*Disclosure:* the first run of this study used the one-day-early label dates. Its primary operational comparison "
                       f"(no forecast, all months, ERA5 through t−6) gave {r['diff']:+.4f} [{r.diff_lo:+.4f} to {r.diff_hi:+.4f}]; "
                       "the table above is the re-run on corrected dates."]
    return md + [""]


def write():
    sa = pd.read_csv(VAL / "scores_all.csv")
    sm = pd.read_csv(VAL / "scores_monsoon.csv")
    py = pd.read_csv(VAL / "scores_per_year.csv")
    gs = pd.read_csv(VAL / "scores_gfs_subset.csv") if (VAL / "scores_gfs_subset.csv").exists() else None
    leak = json.loads((VAL / "leakage_demo.json").read_text())
    lpo = pd.read_csv(VAL / "leave_province_out.csv")
    imp = pd.read_csv(VAL / "importance.csv")
    s24 = pd.read_csv(REP / "sept2024_summary.csv") if (REP / "sept2024_summary.csv").exists() else None
    lt = pd.read_csv(REP / "sept2024_lead_times.csv") if (REP / "sept2024_lead_times.csv").exists() else None

    md = ["# Seven Hills: validation report", "",
          "*Generated by `sevenhills/report.py` from `outputs/validation` and `outputs/replay`. Do not edit numbers by hand.*", "",
          "## Protocol", "",
          f"- Forward-chaining test years {', '.join(map(str, config.TEST_YEARS))}: each year is forecast by models trained only on "
          f"earlier years. Training rows within {config.PURGE_DAYS} days of the test start are purged.",
          "- Unit: district × issue day. Target: ≥1 BIPAD landslide incident in the district during the next H days (H = 1, 3, 7). "
          "Incident dates are Nepal local dates from the BIPAD API (see *Label dates* below).",
          "- Observed inputs end the day before issue (enforced and unit-tested in `tests/test_leakage.py`).",
          "- The rain-forecast model is trained with observed future rain (perfect prog). It is scored (a) with GFS forecasts as issued "
          "(2024 monsoon only; the archive starts in 2024) and (b) with observed future rain, an **upper bound that is not forecast skill**.",
          "- 95% confidence intervals: block bootstrap over district-months (200 resamples).",
          "- Alert thresholds come from the calibration hold-out (last training year) and are never tuned on the test year.",
          "- **Disclosure:** during development the 2022 and 2024 test folds were inspected once to decide whether to add a district-history "
          "feature (not added, since the result was mixed). No other choice was tuned on test data.", ""]
    md += ["## Key findings (generated from the tables below)", ""] + _findings(sm, sa, gs) + [""]
    md += _label_section(sm, gs, s24, lt)
    md += _holdout_section()
    for subset, df in (("Monsoon months (June–September)", sm), ("All months", sa)):
        md += [f"## Skill: {subset}", ""]
        for h in config.HORIZONS:
            md += [f"### Next {h} day{'s' if h > 1 else ''}", "", _score_table(df, h), ""]
    if gs is not None and len(gs):
        md += ["## As-issued GFS forecasts (2024 monsoon subset, like-for-like rows)", ""]
        for h in config.HORIZONS:
            if (gs["h"] == h).any():
                md += [f"### Next {h} day{'s' if h > 1 else ''}", "", _score_table(gs, h), ""]
    md += ["## Alerts (Seven Hills, monsoon months, all test years)", "",
           "| H | Rain input | Watch POD | Warning POD | Warning FAR | Warning CSI | Share of district-days at Warning | Deadly windows warned |",
           "|---|---|---|---|---|---|---|---|"]
    for _, r in sm[sm["model"] == "sevenhills"].sort_values(["h", "fut"]).iterrows():
        md.append(f"| {r.h} | {FUT[r.fut]} | {_p(r.watch_POD)} | {_p(r.warning_POD)} | {_p(r.warning_FAR)} | "
                  f"{_f(r.warning_CSI, 2)} | {_p(r.warning_alert_rate)} | {_p(r.fatal_POD_warning)} |")
    md += ["", "## Year by year (next 3 days, all months)", "",
           "| Year | Base rate | Climatology PR-AUC | Seven Hills (no forecast) PR-AUC | Seven Hills BSS vs clim | Seven Hills ECE |",
           "|---|---|---|---|---|---|"]
    for Y, g in py[py["h"] == 3].groupby("year"):
        c = g[(g.model == "climatology")].iloc[0]
        s = g[(g.model == "sevenhills") & (g.fut == "none")].iloc[0]
        md.append(f"| {Y} | {_p(c.base_rate)} | {_f(c.PR_AUC)} | {_f(s.PR_AUC)} | {_f(s.BSS_vs_clim)} | {_f(s.ECE, 4)} |")
    md += ["", "## Leakage demonstration (next 3 days)", "",
           f"Both models are scored on the same {leak['test_rows']:,} held-out 2024 rows (base rate {_p(leak['test_base_rate'])}).", "",
           f"- Leaky: trained on a random 80% of all 2016–2024 rows: PR-AUC **{_f(leak['random_split_PR_AUC'])}**, ROC-AUC {_f(leak['random_split_ROC_AUC'])}",
           f"- Honest: trained only on years before 2024: PR-AUC **{_f(leak['forward_PR_AUC'])}**, ROC-AUC {_f(leak['forward_ROC_AUC'])}",
           "", "The random split lets the model see neighbouring days of the test year, with overlapping rain and label windows. "
           "The gap between the two numbers is what a careless evaluation would overstate.", "",
           "## Spatial generalisation: leave one province out (next 3 days)", "",
           "Trained on 2016–2022 in the other provinces, tested on 2023–2024 in the held-out province. Unseen districts have no "
           "history, so the baseline is seasonal climatology (monthly rate) learned from the other provinces.", "",
           "| Province | Event windows | Seven Hills PR-AUC | Seasonal climatology PR-AUC | Seven Hills ROC-AUC | Climatology ROC-AUC |",
           "|---|---|---|---|---|---|"]
    for _, r in lpo.iterrows():
        md.append(f"| {r.province} | {r.n_events} | {_f(r.PR_AUC)} | {_f(r.PR_AUC_clim)} | {_f(r.ROC_AUC)} | {_f(r.ROC_AUC_clim)} |")
    pp = VAL / "predictions.parquet"
    if pp.exists():
        P = pd.read_parquet(pp, columns=["h", "model", "fut", "date", "p", "y"])
        g = P[(P["h"] == 3) & (P["fut"] == "none") & P["model"].isin(["sevenhills", "climatology"])]
        t = g.groupby(["model", g["date"].dt.month]).agg(p=("p", "mean"), obs=("y", "mean")).unstack(0)
        md += ["", "## Calibration by month (next 3 days, no rain forecast, all test years)", "",
               "| Month | Observed rate | Seven Hills mean probability | Climatology mean probability |", "|---|---|---|---|"]
        for mth, r in t.iterrows():
            md.append(f"| {mth} | {r[('obs', 'sevenhills')]:.2%} | {r[('p', 'sevenhills')]:.2%} | {r[('p', 'climatology')]:.2%} |")
        hd = VAL / "holdout_decision.json"
        fix = ("A season-aware layer was tested on the sealed 2025–2026 hold-out (see above) and "
               + ("adopted." if json.loads(hd.read_text())["season_calibration"]["adopt"] else "did not pass, so the limitation stands.")
               if hd.exists() else "Season-aware calibration is the planned fix, testable only on 2025–2026.")
        later = ""
        hc = VAL / "holdout_calibration.csv"
        if hc.exists():
            c = pd.read_csv(hc)
            c = c[(c["h"] == 3) & (~c["season_cal"])].set_index("season")["ratio_p_to_observed"]
            later = (f" On the 2025–2026 hold-out the mean probability was {c['dry']:.2f} times the observed rate in the dry season "
                     f"and {c['monsoon']:.2f} times in the monsoon, so the size and direction of the bias change between years.")
        md += ["", "**Known limitation.** The Platt recalibration is one global adjustment, fitted on the last training year. "
               "Reported landslides keep rising, so it is pulled up by the monsoon, and in the development years above dry-season "
               "probabilities come out above the observed rate." + later +
               " Dry-season values sit far below Watch. " + fix]
    top = imp[imp["h"] == 3].groupby("feature")["gain"].mean().sort_values(ascending=False).head(12)
    md += ["", "## What the model relies on (next 3 days, mean gain share across folds)", "",
           "| Feature | Gain share |", "|---|---|"] + [f"| `{k}` | {v:.1%} |" for k, v in top.items()]
    if s24 is not None:
        md += ["", "## Case study: 24–28 September 2024 (trained on data up to December 2023)", "",
               "| H | Rain input | Windows with reported landslides | Warned (≥ Warning) | Watch or above | False-alarm ratio at Warning |",
               "|---|---|---|---|---|---|"]
        for _, r in s24.iterrows():
            md.append(f"| {r.h} | {FUT[r.fut]} | {r.positive_windows} | {_p(r['warned(level>=2)'])} | {_p(r.watch_or_above)} | "
                      f"{_p(r['false_alarm_ratio(level>=2)'])} |")
    if lt is not None:
        md += ["", "Lead time for district-days with reported landslides, 24–28 Sept 2024 (3-day forecast, ≥ Warning):", ""]
        for fut, g in lt.groupby("fut"):
            n = len(g); w = g["lead_days"].notna().mean(); a = (g["lead_days"] >= 1).mean()
            fat = g[g["fatal"]]
            md.append(f"- {FUT[fut]}: {n} district-days. Warned {_p(w)}, at least 1 day ahead {_p(a)}, 2 days ahead "
                      f"{_p((g['lead_days'] >= 2).mean())}. Fatal ones: {len(fat)}, warned {_p(fat['lead_days'].notna().mean()) if len(fat) else '–'}.")
    pc = config.OUTPUTS / "precursor_coverage.csv"
    if pc.exists():
        c = pd.read_csv(pc)
        md += ["", "## Precursor track: is the failure window honest? (synthetic slopes)", "",
               f"600 held-out synthetic tertiary-creep slopes (6-day revisit, 1–4 mm noise). The raw bootstrap window under-covers. "
               f"A widening factor k = {c['k'].iloc[0]} was fitted on separate calibration slopes.", "",
               "| Share of accelerating phase elapsed | Window issued | Raw 80% coverage | Calibrated coverage | Median width (d) | Median lead (d) | Median abs. error (d) |",
               "|---|---|---|---|---|---|---|"]
        for _, r in c.iterrows():
            md.append(f"| {r.iloc[0]} | {r['window issued']} | {r['raw coverage']} | {r['calibrated coverage']} | "
                      f"{r['calibrated median width (days)']:.0f} | {r['median lead (days)']:.0f} | {r['median |error| (days)']:.0f} |")
        md += ["", "Early windows (half-way through acceleration) remain over-confident. Synthetic physics is cleaner than real slopes, "
               "so k must be re-fitted on real monitored failures before operational use."]
    md += _era5_section()
    md += ["", "## Out of scope: 26 August 2026 Langtang rock-ice avalanche", "",
           "No rain triggered the event, so the rainfall model has no basis to forecast it. BIPAD's API lists no landslide in "
           "Rasuwa on 25–28 August 2026 (one 'High Altitude' incident on 28 August, without casualties), so the event cannot "
           "be scored with BIPAD labels either. See `docs/RESEARCH.md` §2.1 and the precursor track (`sevenhills/precursor.py`).", ""]
    out = config.ROOT / "docs" / "VALIDATION.md"
    out.write_text("\n".join(md), encoding="utf8")
    return out


if __name__ == "__main__":
    print(write())
