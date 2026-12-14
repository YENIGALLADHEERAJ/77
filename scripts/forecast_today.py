"""Daily operational run: issue today's Seven Hills forecast for all 77 districts.

    python scripts/forecast_today.py               # today (Nepal time)
    python scripts/forecast_today.py 2026-12-14    # a specific issue date
    python scripts/forecast_today.py --retrain     # refit the frozen models from data/processed/panel.parquet

Writes outputs/forecast/latest.parquet, latest_meta.json, input_gaps.csv and cap/*.xml (Warning and above).
"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from sevenhills import config  # noqa: E402
from sevenhills.alerts import LEVELS  # noqa: E402
from sevenhills.operational import MODELS, forecast, train_frozen  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if "--retrain" in sys.argv or not list(MODELS.glob("sevenhills_h*_gfs.json")):
    train_frozen(pd.read_parquet(config.PROCESSED / "panel.parquet"))
issue = date.fromisoformat(args[0]) if args else None
out = forecast(issue)
g = out[(out["fut"] == "gfs") & (out["h"] == 3)].sort_values("p", ascending=False)
print(f"\nSeven Hills forecast issued {out['date'].iloc[0].date()} (next 3 days, GFS rain):")
lv = g["level"].map(lambda x: "NO DATA" if x < 0 else LEVELS[int(x)])
print(g.assign(level=lv)[["district", "province", "p", "lo", "hi", "level"]].head(12).round(3).to_string(index=False))
print(f"\nDistricts at Warning or above: {int((g['level'] >= 2).sum())}; NO DATA: {int((g['level'] < 0).sum())}")
