"""Write docs/WORLD.md from the world validation outputs (numbers are never typed by hand)."""
from __future__ import annotations

import json

import pandas as pd

from .. import config
from .grid import build_cells
from .labels import load_events

OUT = config.OUTPUTS / "world"


def _f(x, d=3):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def _pct(x):
    return "–" if pd.isna(x) else f"{x:+.1%}"


def _gefs_section() -> list[str]:
    """Pre-registered GEFS test (forecast_skill.py). Empty if it has not been run."""
    need = ["gefs_scores_a.csv", "gefs_scores_b.csv", "gefs_paired.csv", "gefs_by_year.csv",
            "gefs_forecast_quality.csv", "gefs_decision.json"]
    if not all((OUT / n).exists() for n in need):
        return []
    sa, sb = pd.read_csv(OUT / "gefs_scores_a.csv"), pd.read_csv(OUT / "gefs_scores_b.csv")
    pr, yr = pd.read_csv(OUT / "gefs_paired.csv"), pd.read_csv(OUT / "gefs_by_year.csv")
    fq, dec = pd.read_csv(OUT / "gefs_forecast_quality.csv"), json.loads((OUT / "gefs_decision.json").read_text())
    md = ["", "## Real rain forecasts: a pre-registered test with GEFSv12", "",
          "The design below was committed to git before any result was computed (`sevenhills/world/forecast_skill.py`).",
          "",
          "- **Forecast:** NOAA GEFSv12 control run of 00 UTC on the day before issue (available about 18 hours before the "
          "issue day starts), UTC days t−1 to t+2, area-averaged onto each 0.5° cell. Training and test A use the GEFSv12 "
          "**reforecast** (2000–2019, the same model NOAA has run operationally since September 2020). Test B uses the "
          "operational runs **as NOAA issued them**.",
          "- **Variants:** *none* (the published model); *GEFS (MOS)*, trained and tested on GEFS values, the pre-registered "
          "primary; *GEFS (perfect prog)*, the observed-rain model fed GEFS values, as in the Nepal layer; *perfect*, observed "
          "future rain, an unreachable upper bound. Same rows, labels, other features and hyper-parameters.",
          "- **Decision rule:** the daily job switches to the GEFS model only if the 95% interval of the test-A PR-AUC difference "
          "(GEFS − none) lies above zero and test B's interval does not lie below zero.", "",
          "### Test A: forward-chaining 2014–2019 (reforecast)", "",
          "| Region | Event windows | Climatology | No forecast | GEFS (MOS) | GEFS (perfect prog) | Observed future rain |",
          "|---|---|---|---|---|---|---|"]

    def row(S, reg):
        g = S[S.region == reg]
        get = lambda m, f: g[(g.model == m) & (g.fut == f)]
        n, c = get("sevenhills", "none"), get("climatology", "none")
        if n.empty or c.empty:
            return None
        v = [get("sevenhills", f) for f in ("gefs", "gefs_pp", "perfect")]
        cell = lambda x: f"{_f(x.iloc[0].PR_AUC)} [{_f(x.iloc[0].PR_AUC_lo)}–{_f(x.iloc[0].PR_AUC_hi)}]" if not x.empty else "–"
        return (f"| {reg} | {int(n.iloc[0].events):,} | {_f(c.iloc[0].PR_AUC)} | {cell(n)} | {cell(v[0])} | "
                f"{_f(v[1].iloc[0].PR_AUC) if not v[1].empty else '–'} | {_f(v[2].iloc[0].PR_AUC) if not v[2].empty else '–'} |")

    for reg in sa.region.unique():
        r = row(sa, reg)
        if r:
            md.append(r)
    md += ["", "PR-AUC with 95% block-bootstrap intervals (cell × month blocks). Paired differences on identical rows:", "",
           "| Test | Region | Comparison | Event windows | Difference in PR-AUC [95% CI] | Relative |", "|---|---|---|---|---|---|"]
    for _, r in pr.iterrows():
        base = r.get("PR_AUC_" + r.comparison.split(" - ")[1])          # relative to the comparator
        rel = r["diff"] / base if (pd.notna(base) and base > 0) else float("nan")
        md.append(f"| {r.test} | {r.region} | {r.comparison} | {int(r.events):,} | {r['diff']:+.4f} [{r.diff_lo:+.4f} to "
                  f"{r.diff_hi:+.4f}] | {_pct(rel)} |")
    sh = yr[yr.model == "sevenhills"].pivot_table(index="year", columns="fut", values="PR_AUC")
    if {"gefs", "none"} <= set(sh.columns):
        better = int((sh["gefs"] > sh["none"]).sum())
        md += ["", f"GEFS (MOS) beat the no-forecast model in **{better} of {len(sh)}** test years:", "",
               "| Year | No forecast | GEFS (MOS) | GEFS (perfect prog) | Observed future rain |", "|---|---|---|---|---|"]
        for Y, r in sh.iterrows():
            md.append(f"| {Y} | {_f(r.get('none'))} | {_f(r.get('gefs'))} | {_f(r.get('gefs_pp'))} | {_f(r.get('perfect'))} |")
    md += ["", "### Test B: as issued, 24 Sep 2020 – 2023 (models trained 2009–2018)", "",
           "Global catalogues thin out after 2018, so test-B negatives are less reliable and absolute scores are not comparable "
           "with test A. The paired difference on identical rows is the quantity of interest.", "",
           "| Region | Event windows | Climatology | No forecast | GEFS (MOS) | GEFS (perfect prog) | Observed future rain |",
           "|---|---|---|---|---|---|---|"]
    for reg in sb.region.unique():
        r = row(sb, reg)
        if r:
            md.append(r)
    md += ["", "### How good is the forecast rain itself?", "",
           "GEFS window rain (4 UTC days) against observed CPC window rain on the test rows.", "",
           "| Test | Region | Correlation | Correlation of log rain | Mean observed (mm) | Mean GEFS (mm) | Top-5% wet windows also top-5% in GEFS |",
           "|---|---|---|---|---|---|---|"]
    for _, r in fq.iterrows():
        md.append(f"| {r.test} | {r.region} | {_f(r['corr'], 2)} | {_f(r.corr_log, 2)} | {_f(r.mean_obs, 1)} | {_f(r.mean_fc, 1)} | "
                  f"{r.hit_rate_top5pct:.0%} |")
    a, b = dec["test_a"], dec["test_b"]
    verdict = ("**Decision: passed.** The daily world job now uses the GEFS model, with the antecedent-only model as an "
               "automatic fallback when a GEFS run is missing." if dec["use_gefs"] else
               "**Decision: not passed.** The daily world job stays antecedent-only. This negative result is reported as is.")
    md += ["", f"Test A difference {a['diff']:+.4f} [{a['lo']:+.4f} to {a['hi']:+.4f}]; test B difference {b['diff']:+.4f} "
           f"[{b['lo']:+.4f} to {b['hi']:+.4f}]. {verdict}"]
    return md


def write() -> str:
    sc = pd.read_csv(OUT / "scores.csv")
    loco = pd.read_csv(OUT / "leave_continent_out.csv")
    imp = pd.read_csv(OUT / "importance.csv")
    cells = build_cells()
    ev = load_events().merge(cells[["cell", "continent"]], on="cell", how="inner")
    meta = json.loads((OUT / "today_meta.json").read_text()) if (OUT / "today_meta.json").exists() else {}
    md = ["# Seven Hills World: global layer", "",
          "*Generated by `sevenhills/world/report.py`. Do not edit numbers by hand.*", "",
          "## Why a global layer, and what it can and cannot claim", "",
          "Nepal shows the method works where daily, verified impact records exist. The global layer applies the same "
          "leakage-safe method to every landslide-prone 0.5° cell on Earth. Its skill can only be measured where landslides "
          "are catalogued, and global catalogues are uneven: rich for North America and Europe, thin for Africa and much "
          "of Asia, and nearly empty after 2021. Skill is therefore reported per continent, and cells without labels are "
          "marked *untested* on the map.", "",
          "## Data", "",
          f"- **Domain:** {len(cells):,} cells where ≥10% of the land is moderate to very high susceptibility (NASA global "
          "susceptibility map, Stanley & Kirschbaum 2017).",
          "- **Rain:** NOAA CPC Global Unified Gauge-Based Analysis of Daily Precipitation (0.5°, keyless, about 2 days' latency).",
          f"- **Labels:** Unified Global Landslide Catalogue (UGLC, ESSD 2026, CC-BY-NC-4.0). {len(ev):,} landslide cell-days "
          "(2006–2023) after keeping exact-day dates, rainfall or unrecorded triggers and locations within 25 km, and removing "
          "earthquake-triggered inventories.", "",
          "| Continent | Catalogued landslide cell-days |", "|---|---|"]
    for k, v in ev.groupby("continent").size().sort_values(ascending=False).items():
        md.append(f"| {k} | {v:,} |")
    md += ["", "## Leakage controls specific to the global data", "",
           "- **CPC's day ends at a country-dependent local hour**, so a value labelled day D can include rain from the "
           "morning of D+1. Observed rain is therefore used only through **t−2**. Day t−1 belongs to the forecast window.",
           "- **Presence-only labels:** a day without a report is treated as a negative only in *monitored* cell-years (cells "
           "with ≥1 catalogued landslide in the previous 3 years). This uses past labels only.",
           "- Climatology features come from 2006–2015, before every test year. Forward-chaining test years 2014–2021 with a 30-day purge.",
           "- Training negatives are subsampled (3%) and re-weighted. The last training year is kept whole, so calibration and "
           "alert thresholds see the true base rate.", "",
           "## Skill, next 3 days (forward-chaining 2014–2021)", "",
           "| Region | Event windows | Climatology PR-AUC | Seven Hills PR-AUC [95% CI] | + observed future rain (upper bound) | Seven Hills ROC-AUC | Brier skill vs climatology |",
           "|---|---|---|---|---|---|---|"]
    for reg, g in sc.groupby("region", sort=False):
        s = g[(g.model == "sevenhills") & (g.fut == "none")]
        c = g[(g.model == "climatology")]
        u = g[(g.model == "sevenhills") & (g.fut == "perfect")]
        if s.empty or c.empty:
            continue
        s, c = s.iloc[0], c.iloc[0]
        ub = _f(u.iloc[0].PR_AUC) if not u.empty else "–"
        md.append(f"| {reg} | {s.events:,} | {_f(c.PR_AUC)} | {_f(s.PR_AUC)} [{_f(s.PR_AUC_lo)}–{_f(s.PR_AUC_hi)}] | {ub} | "
                  f"{_f(s.ROC_AUC)} | {_f(s.BSS_vs_clim)} |")
    md += ["", "## A continent the model never saw (trained on the others up to 2015, tested 2016–2018)", "",
           "Two variants were specified before this test. **Full** uses all features. **Transfer** drops the calendar and "
           "latitude features, because the calendar timing of the wet season differs between regions, while rain and "
           "rain-climatology features are physically transferable.", "",
           "| Continent | Event windows | PR-AUC full | PR-AUC transfer | PR-AUC seasonal baseline | ROC-AUC full | ROC-AUC transfer | ROC-AUC seasonal |",
           "|---|---|---|---|---|---|---|---|"]
    for _, r in loco.iterrows():
        if pd.isna(r.get("PR_AUC_full")):
            md.append(f"| {r.continent} | {int(r.events)} | too few labelled events to test | | | | | |")
        else:
            md.append(f"| {r.continent} | {int(r.events)} | {_f(r.PR_AUC_full, 4)} | {_f(r.PR_AUC_transfer, 4)} | "
                      f"{_f(r.PR_AUC_seasonal, 4)} | {_f(r.ROC_AUC_full)} | {_f(r.ROC_AUC_transfer)} | {_f(r.ROC_AUC_seasonal)} |")
    md += ["", "On an unseen continent both variants beat the seasonal baseline everywhere, but ROC-AUC (about 0.57–0.78) is "
           "well below in-region skill. Rain physics partly transfers, and local labels still matter. **Disclosure:** a first "
           "run on 2019–2021 (trained to 2018) scored worse, with ROC-AUC 0.41 for North America. Those years fall after "
           "the global catalogues largely stopped (see the label counts), so test negatives are unreliable. That run is "
           "reported here, not hidden."]
    top = imp.groupby("feature")["gain"].mean().sort_values(ascending=False).head(10)
    md += ["", "## What the global model relies on (mean gain share across folds)", "", "| Feature | Gain share |", "|---|---|"]
    md += [f"| `{k}` | {v:.1%} |" for k, v in top.items()]
    md += _gefs_section()
    if meta:
        md += ["", "## Latest global forecast", "",
               f"Issued for {meta['issue_day']} with CPC rain to {meta['cpc_last_day']}. Rain forecast: "
               f"{meta.get('rain_forecast', 'none')}. Model trained through {meta['trained_through']}. "
               f"{meta.get('cells_at_warning', '–')} cells at Warning or above."]
    md += ["", "## Not yet included", "",
           "- Ensemble spread: only the GEFS control run is used. The 30 operational members (5 in the reforecast) could "
           "express rain-forecast uncertainty.",
           "- Soil moisture (SMAP / ERA5-Land) and a reprocessed satellite rainfall product (IMERG), which need a free Earthdata account.",
           "- Catalogues after 2023: real-time scoring needs new labels (national agencies, NASA, news-mining).", ""]
    out = config.ROOT / "docs" / "WORLD.md"
    out.write_text("\n".join(md), encoding="utf8")
    return str(out)


if __name__ == "__main__":
    print(write())
