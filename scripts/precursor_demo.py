"""Demonstrate the precursor track on synthetic displacement series (real InSAR / offset-tracking
series plug into the same `analyse` call). Prints what the system would report at successive dates,
showing how the failure window narrows only as acceleration becomes clear."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sevenhills.precursor import analyse, max_measurable_velocity, scheidegger_runout_m  # noqa: E402

rng = np.random.default_rng(42)
revisit, tf = 6, 240.0                      # Sentinel-1 6-day revisit; true failure on day 240
t = np.arange(0, 236, revisit)
creep = 0.05 * t                            # slow background creep (mm/day)
accel = np.where(t > 120, -300 * np.log((tf - np.minimum(t, tf - 1)) / (tf - 120)), 0)  # tertiary creep after day 120
d = creep + accel + rng.normal(0, 2.0, len(t))
dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(t, unit="D")
truth = pd.Timestamp("2026-01-01") + pd.Timedelta(days=tf)

print(f"true failure: {truth.date()}  |  Sentinel-1 max measurable LOS velocity at 6-day revisit: "
      f"{max_measurable_velocity(6):.1f} mm/day")
for upto in (60, 120, 160, 190, 210, 225, 235):
    m = t <= upto
    r = analyse(dates[m], d[m], noise_mm=2.0)
    win = f"{r.failure_window[0].date()} … {r.failure_window[1].date()}" if r.failure_window else "—"
    print(f"as of {dates[m][-1].date()}: {r.status:28s} v={r.velocity_mm_day:6.2f} mm/d  window: {win}  {'; '.join(r.notes)}")

print(f"\nScheidegger runout lower bound, 1e7 m3 falling 1,200 m: {scheidegger_runout_m(1e7, 1200) / 1000:.1f} km "
      "(ice-rich flows can run tens of km further, so use a hydrodynamic model for planning)")
