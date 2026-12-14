"""Alert levels, hysteresis and CAP 1.2 output.

Thresholds are chosen on the calibration hold-out year (the last *training* year), never on the
test year, so the reported alert skill is honest.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

LEVELS = {0: "None", 1: "Watch", 2: "Warning", 3: "Emergency"}
NPT = timezone(timedelta(hours=5, minutes=45))


@dataclass
class Thresholds:
    watch: float
    warning: float
    emergency: float

    def level(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p)
        return (p >= self.watch).astype(int) + (p >= self.warning) + (p >= self.emergency)


def choose_thresholds(y: np.ndarray, p: np.ndarray, watch_pod: float = 0.75,
                      emergency_precision: float = 0.5) -> Thresholds:
    y, p = np.asarray(y, bool), np.asarray(p, float)
    cand = np.unique(np.quantile(p, np.linspace(0.5, 0.9995, 400)))
    pos = y.sum()
    pods, csis, precs = [], [], []
    for t in cand:
        a = p >= t
        h = (a & y).sum(); fa = (a & ~y).sum(); m = pos - h
        pods.append(h / pos if pos else 0); csis.append(h / (h + m + fa) if h + m + fa else 0)
        precs.append(h / (h + fa) if h + fa else 0)
    pods, csis, precs = map(np.array, (pods, csis, precs))
    ok = np.nonzero(pods >= watch_pod)[0]
    watch = cand[ok[-1]] if len(ok) else cand[0]
    iw = int(np.argmax(csis))
    warning = max(cand[iw], watch)
    # Emergency must be a distinct, higher-confidence level: strictly above Warning, with precision of at
    # least `emergency_precision` AND clearly above the precision already achieved at Warning.
    target = min(0.9, max(emergency_precision, precs[iw] + 0.2))
    ok = np.nonzero((cand > warning) & (precs >= target))[0]
    if len(ok):
        emergency = cand[ok[0]]
    else:  # target unreachable on the hold-out: use the top 0.5% of forecasts, never below Warning
        emergency = max(float(np.quantile(p, 0.995)), warning * 1.5)
    return Thresholds(float(watch), float(warning), float(emergency))


def apply_hysteresis(levels: pd.Series, hold_days: int = 2) -> pd.Series:
    """Raise immediately; lower only after `hold_days` consecutive days at the lower level."""
    out, cur, below = [], 0, 0
    for lv in levels.values:
        if lv >= cur:
            cur, below = lv, 0
        else:
            below += 1
            if below >= hold_days:
                cur, below = lv, 0
        out.append(cur)
    return pd.Series(out, index=levels.index)


def fail_safe(p: float | None, inputs_ok: bool) -> tuple[float | None, str]:
    """Missing inputs must never look like 'low risk'."""
    if not inputs_ok or p is None or not np.isfinite(p):
        return None, "NO DATA: treat as elevated and use local observations"
    return p, "ok"


def cap_message(district: str, level: int, p: float, lo: float, hi: float, horizon: int,
                issued: datetime, drivers: list[str]) -> str:
    sev = {1: "Moderate", 2: "Severe", 3: "Extreme"}.get(level, "Minor")
    urg = {1: "Future", 2: "Expected", 3: "Immediate"}.get(level, "Future")
    onset = issued.astimezone(NPT)
    expires = onset + timedelta(days=horizon)
    desc = (f"Seven Hills research forecast: probability {p:.0%} (80% interval {lo:.0%}-{hi:.0%}) that one or more "
            f"damaging landslides are reported in {district} district within {horizon} day(s). "
            f"Main drivers: {', '.join(drivers)}. Experimental: not an official warning.")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<alert xmlns="urn:oasis:names:tc:emergency:cap:1.2">
  <identifier>sevenhills-{escape(district)}-{onset:%Y%m%d}-h{horizon}</identifier>
  <sender>sevenhills.research</sender>
  <sent>{onset.isoformat(timespec='seconds')}</sent>
  <status>Exercise</status>
  <msgType>Alert</msgType>
  <scope>Public</scope>
  <info>
    <language>en</language>
    <category>Geo</category>
    <event>Landslide {LEVELS[level]}</event>
    <urgency>{urg}</urgency>
    <severity>{sev}</severity>
    <certainty>{'Likely' if p >= 0.5 else 'Possible'}</certainty>
    <onset>{onset.isoformat(timespec='seconds')}</onset>
    <expires>{expires.isoformat(timespec='seconds')}</expires>
    <headline>Landslide {LEVELS[level]} - {escape(district)}</headline>
    <description>{escape(desc)}</description>
    <instruction>Avoid steep slopes, gullies and river banks below them; follow DHM / NDRRMA and local authority advice.</instruction>
    <area><areaDesc>{escape(district)} district, Nepal</areaDesc></area>
  </info>
</alert>
"""
