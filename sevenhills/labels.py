"""Landslide labels from the BIPAD portal (NDRRMA, Government of Nepal).

BIPAD records are *impact* landslides (reported by Nepal Police and local bodies). They carry a
date and a district/municipality but no coordinates, so the forecast unit is the district-day.
"""
from __future__ import annotations

import re

import pandas as pd

from . import config

# BIPAD district name -> canonical name used throughout Seven Hills.
_ALIASES = {
    "kavrepalanchok": "Kavrepalanchok", "kabhrepalanchok": "Kavrepalanchok", "kabherepalanchok": "Kavrepalanchok",
    "makwanpur": "Makwanpur", "makawanpur": "Makwanpur",
    "chitwan": "Chitwan", "chitawan": "Chitwan",
    "dadeldhura": "Dadeldhura", "dadeidhura": "Dadeldhura",
    "bajura": "Bajura", "baijura": "Bajura",
    "syangja": "Syangja", "synagja": "Syangja",
    "tanahu": "Tanahun", "tanahun": "Tanahun",
    "sindhupalchok": "Sindhupalchok", "sindhupalchowk": "Sindhupalchok",
    "terhathum": "Terhathum", "tehrathum": "Terhathum",
    "nawalparasieast": "Nawalparasi East", "nawalpur": "Nawalparasi East", "nawalparasibardaghatsustaeast": "Nawalparasi East",
    "nawalparasiwest": "Nawalparasi West", "parasi": "Nawalparasi West", "nawalparasibardaghatsustawest": "Nawalparasi West",
    "rukumeast": "Rukum East", "eastrukum": "Rukum East", "rukume": "Rukum East", "rukumpurba": "Rukum East",
    "rukumwest": "Rukum West", "westrukum": "Rukum West", "rukumw": "Rukum West", "rukumpaschim": "Rukum West",
    "dhanusha": "Dhanusha", "dhanusa": "Dhanusha",
    "sankhuwasabha": "Sankhuwasabha",
    "kapilbastu": "Kapilbastu", "kapilvastu": "Kapilbastu",
}


def canonical_district(name: str) -> str:
    key = re.sub(r"[^a-z]", "", str(name).lower())
    if key in _ALIASES:
        return _ALIASES[key]
    return str(name).strip().title()


def load_incidents(path=config.BIPAD_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["Hazard"].str.lower() == "landslide"].copy()
    df["date"] = pd.to_datetime(df["Incident on"]).dt.normalize()
    df["district"] = df["District"].map(canonical_district)
    df["deaths"] = pd.to_numeric(df["Total - People Death"], errors="coerce").fillna(0).astype(int)
    df["missing"] = pd.to_numeric(df["Total - People Missing"], errors="coerce").fillna(0).astype(int)
    df["injured"] = pd.to_numeric(df["Total - People Injured"], errors="coerce").fillna(0).astype(int)
    keep = ["date", "district", "Province", "Municipality", "Ward", "deaths", "missing", "injured", "Title", "Source"]
    return df[keep].rename(columns={"Province": "province"}).sort_values("date").reset_index(drop=True)


def daily_district_events(incidents: pd.DataFrame) -> pd.DataFrame:
    """Aggregate incidents to one row per (district, date)."""
    g = incidents.groupby(["district", "date"])
    out = g.agg(n_incidents=("deaths", "size"), deaths=("deaths", "sum"),
                missing=("missing", "sum"), injured=("injured", "sum")).reset_index()
    out["fatal"] = (out["deaths"] + out["missing"]) > 0
    return out
