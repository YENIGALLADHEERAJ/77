"""Landslide incidents from the public BIPAD portal API (NDRRMA, Government of Nepal).

The API gives each incident's date as Nepal local midnight (incidentOn = YYYY-MM-DDT00:00:00+05:45),
its ward, municipality and district, point coordinates and losses. It is used to (1) audit the dates of
the 2016-2024 CSV export used for training and (2) label 2025-2026, which no Seven Hills model has seen.

    python -m sevenhills.bipad_api            # fetch every landslide incident (raw JSON, data/raw/bipad/)
    python -m sevenhills.bipad_api audit      # CSV-export dates vs API local dates -> outputs/validation/
"""
from __future__ import annotations

import json
import time

import pandas as pd
import requests

from . import config
from .labels import canonical_district

API = "https://bipadportal.gov.np/api/v1/incident/"
RAW = config.RAW / "bipad" / "api_landslides.json"
LANDSLIDE = 17


def fetch(start_year: int = 2016, end_year: int = 2026, page: int = 500) -> list[dict]:
    """All landslide incidents, one year at a time (the API's `count` is not usable for paging)."""
    s = requests.Session()
    s.headers["User-Agent"] = "sevenhills-research"
    out = []
    for y in range(start_year, end_year + 1):
        params = {"format": "json", "hazard": LANDSLIDE, "limit": page, "ordering": "incident_on",
                  # the API ignores __gte (it returned every earlier year); __gt with the last second of the
                  # previous year is the inclusive start
                  "incident_on__gt": f"{y - 1}-12-31T23:59:59+05:45", "incident_on__lt": f"{y + 1}-01-01T00:00:00+05:45",
                  "expand": "loss,wards.municipality.district"}
        url, n = API, 0
        while url:
            for k in range(5):
                try:
                    r = s.get(url, params=params if url == API else None, timeout=120)
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    if k == 4:
                        raise
                    time.sleep(5 * (k + 1))
            js = r.json()
            out += js["results"]
            n += len(js["results"])
            url = js.get("next") if js["results"] else None
            time.sleep(1)
        print(f"bipad api {y}: {n} landslide incidents", flush=True)
    out = list({r["id"]: r for r in out}.values())          # defensive: one row per incident id
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(json.dumps(out), encoding="utf8")
    return out


def incidents(raw: list[dict] | None = None) -> pd.DataFrame:
    """One row per incident: local date, district (canonical name), losses, flags, location."""
    raw = raw if raw is not None else json.loads(RAW.read_text(encoding="utf8"))
    rows = []
    for r in raw:
        w = (r.get("wards") or [{}])[0] or {}
        mun = w.get("municipality") or {}
        dist = (mun.get("district") or {}).get("title")
        loss = r.get("loss") if isinstance(r.get("loss"), dict) else {}
        pt = (r.get("point") or {}).get("coordinates") or [None, None]
        rows.append({"id": r["id"], "title": r.get("title"), "date": pd.Timestamp(r["incidentOn"][:10]),
                     "reported": pd.Timestamp(r["reportedOn"][:10]) if r.get("reportedOn") else pd.NaT,
                     "district": canonical_district(dist) if dist else None, "municipality": mun.get("title"),
                     "ward": w.get("title"), "verified": r.get("verified"), "approved": r.get("approved"),
                     "deaths": int(loss.get("peopleDeathCount") or 0), "missing": int(loss.get("peopleMissingCount") or 0),
                     "injured": int(loss.get("peopleInjuredCount") or 0), "lon": pt[0], "lat": pt[1]})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def date_audit(api: pd.DataFrame, csv: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """Match CSV incidents to API incidents by title (same district) and report CSV date - API date.

    Titles repeat across years, so each CSV row is matched to the API row with the same title and
    district whose date is nearest, within +-`window` days. Unmatched rows are reported separately."""
    a = api[["title", "district", "date", "id"]].rename(columns={"date": "date_api"})
    c = csv[["Title", "district", "date"]].rename(columns={"Title": "title", "date": "date_csv"}).reset_index()
    m = c.merge(a, on=["title", "district"], how="left")
    m["offset"] = (m["date_csv"] - m["date_api"]).dt.days
    m = m[m["offset"].abs() <= window]
    best = m.loc[m.groupby("index")["offset"].apply(lambda s: s.abs().idxmin())]
    return best


AUDIT = config.OUTPUTS / "validation" / "bipad_date_audit.json"


def audit() -> dict:
    """Compare the CSV export's dates with the API's local dates; write the evidence to AUDIT."""
    from .labels import load_incidents
    api = incidents()
    csv = load_incidents("csv")
    best = date_audit(api, csv)
    off = best["offset"].value_counts().sort_index()
    by_year = best.assign(y=best["date_csv"].dt.year).groupby("y")["offset"].apply(lambda s: float((s == -1).mean()))
    # nearest-date matching is ambiguous when the same title recurs on neighbouring days: check whether
    # every non -1 match also has a same-title API record exactly one day after the CSV date
    odd = csv.loc[best.loc[best["offset"] != -1, "index"]]
    key = set(zip(api["title"], api["district"], api["date"]))
    odd_alt = sum((t, d, dt + pd.Timedelta(days=1)) in key for t, d, dt in zip(odd["Title"], odd["district"], odd["date"]))
    # district-day event flags: CSV shifted by +1 day vs API, over the CSV period
    cc = csv.assign(date=csv["date"] + pd.Timedelta(days=1)).groupby(["district", "date"]).size()
    aa = api[api["date"] <= csv["date"].max() + pd.Timedelta(days=1)].groupby(["district", "date"]).size()
    j = pd.concat([cc.rename("csv"), aa.rename("api")], axis=1).fillna(0)
    jh = api[(api["district"] == "Dhading") & api["title"].str.contains("Jhyaplekhola", na=False) & (api["deaths"] >= 30)]
    jc = csv[(csv["district"] == "Dhading") & csv["Title"].str.contains("Jhyaplekhola", na=False) & (csv["deaths"] >= 30)]
    out = {"csv_incidents": int(len(csv)), "matched": int(len(best)),
           "offset_days_csv_minus_api": {str(k): int(v) for k, v in off.items()},
           "share_one_day_early": float((best["offset"] == -1).mean()),
           "share_one_day_early_by_year": {str(k): round(v, 3) for k, v in by_year.items()},
           "non_minus_one_matches_with_same_title_record_one_day_later": f"{odd_alt} of {len(odd)}",
           "district_day_event_flags_csv_plus_one_day_vs_api": {
               "csv": int((j["csv"] > 0).sum()), "api": int((j["api"] > 0).sum()),
               "identical_share": float(((j["csv"] > 0) == (j["api"] > 0)).mean())},
           "example": {"event": "Jhyaple Khola landslide, Dhading (bus buried, early hours of 28 Sep 2024 local time)",
                       "api_date": str(jh["date"].min().date()) if len(jh) else None,
                       "csv_date": str(jc["date"].min().date()) if len(jc) else None, "deaths": int(jh["deaths"].max()) if len(jh) else None},
           "api_snapshot": {"incidents": int(len(api)), "first": str(api["date"].min().date()), "last": str(api["date"].max().date())}}
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import sys
    if "audit" in sys.argv[1:]:
        print(json.dumps(audit(), indent=2))
    else:
        fetch()
