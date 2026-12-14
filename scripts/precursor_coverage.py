"""Empirical coverage of the precursor failure window on synthetic accelerating slopes.

An 80% window should contain the true failure time ~80% of the time. The raw bootstrap window
under-covers, so a widening factor k is fitted on CALIBRATION seeds (1000-1599) and coverage is
then reported on separate TEST seeds (0-599). Synthetic slopes follow tertiary-creep physics, but real
slopes are messier, so k should be re-fitted on a catalogue of real monitored failures before
operational use.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sevenhills import precursor  # noqa: E402

FRACS = (0.5, 0.7, 0.9)


def simulate(seed, as_of_frac):
    rng = np.random.default_rng(seed)
    tf = rng.uniform(180, 320)
    onset = tf - rng.uniform(80, 140)
    a = rng.uniform(150, 500)
    noise = rng.uniform(1, 4)
    t = np.arange(0, tf - 2, 6.0)
    acc = np.where(t > onset, -a * np.log((tf - np.minimum(t, tf - 1)) / (tf - onset)), 0)
    d = 0.03 * t + acc + rng.normal(0, noise, len(t))
    m = t <= onset + as_of_frac * (tf - onset)
    dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(t[m], unit="D")
    return dates, d[m], noise, pd.Timestamp("2026-01-01") + pd.Timedelta(days=tf)


def raw_windows(seeds, frac):
    out = []
    precursor.WINDOW_INFLATION = 1.0
    for s in seeds:
        dates, d, noise, truth = simulate(s, frac)
        r = precursor.analyse(dates, d, noise_mm=noise, source="offset")
        if r.failure_window is None:
            out.append(None)
            continue
        lo, hi = r.failure_window
        out.append({"lo": lo, "med": r.failure_time_median, "hi": hi, "truth": truth, "now": dates[-1]})
    return out


def coverage(ws, k):
    cov, width = [], []
    for w in ws:
        if w is None:
            continue
        lo = w["med"] - k * (w["med"] - w["lo"])
        hi = w["med"] + k * (w["hi"] - w["med"])
        cov.append(lo <= w["truth"] <= hi)
        width.append((hi - lo).days)
    return np.mean(cov), np.median(width)


cal = [w for f in FRACS for w in raw_windows(range(1000, 1600), f)]
ks = np.arange(1.0, 6.01, 0.1)
k = next((kk for kk in ks if coverage(cal, kk)[0] >= 0.80), ks[-1])
print(f"calibrated widening factor k = {k:.1f}  (calibration coverage {coverage(cal, k)[0]:.0%})")

rows = []
for f in FRACS:
    ws = raw_windows(range(0, 600), f)
    iss = [w for w in ws if w is not None]
    c1, w1 = coverage(ws, 1.0)
    ck, wk = coverage(ws, k)
    rows.append({"as of (share of accelerating phase elapsed)": f, "window issued": f"{len(iss) / len(ws):.0%}",
                 "raw coverage": f"{c1:.0%}", "calibrated coverage": f"{ck:.0%}", "calibrated median width (days)": wk,
                 "median lead (days)": float(np.median([(w["truth"] - w["now"]).days for w in iss])),
                 "median |error| (days)": float(np.median([abs((w["med"] - w["truth"]).days) for w in iss]))})
out = pd.DataFrame(rows)
print(out.to_string(index=False))
root = Path(__file__).resolve().parents[1]
(root / "outputs" / "precursor_coverage.csv").write_text(out.assign(k=round(k, 1)).to_csv(index=False))
