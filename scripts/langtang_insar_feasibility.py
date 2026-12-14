"""Could free InSAR products have seen the Langtang source move before 26 August 2026? A feasibility check.

COMET LiCSAR publishes processed Sentinel-1 interferograms (no login). This script
  1. lists the LiCSAR frames whose footprint covers the Langtang Lirung source area,
  2. lists their processed acquisitions and interferograms (how far they reach towards August 2026),
  3. samples each frame's mean coherence at 12, 24 and 48 days over the source area by elevation band.
Coherence below about 0.3-0.4 means the phase is mostly noise, so motion cannot be measured there.

    python -I scripts/langtang_insar_feasibility.py
Writes outputs/precursor/langtang_insar_feasibility.csv and langtang_insar_archive.csv.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "licsar"
OUT = ROOT / "outputs" / "precursor"
B = "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products"
# frames found by footprint (metadata/<frame>-poly.txt contains 85.55E 28.22N); track 158 was not reachable
FRAMES = {"019D_06217_131313": 19, "085A_06253_131313": 85, "121D_06267_131313": 121}
BOX = (85.48, 28.22, 85.58, 28.27)     # lon/lat box: Langtang Lirung south face and upper Langtang valley
BANDS = [("below 4000 m", 0, 4000), ("4000-5500 m", 4000, 5500), ("above 5500 m (ice and rock faces)", 5500, 9000)]

s = requests.Session()
s.headers["User-Agent"] = "sevenhills-research"


def get(url, dest=None, tries=4):
    for k in range(tries):
        try:
            r = s.get(url, timeout=300)
            r.raise_for_status()
            if dest is None:
                return r.text
            dest.write_bytes(r.content)
            return dest
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def archive_rows():
    rows = []
    for fr, t in FRAMES.items():
        ep = sorted(set(re.findall(r'href="(20\d{6})"', get(f"{B}/{t}/{fr}/epochs/"))))
        ifg = sorted(set(re.findall(r'href="(20\d{6}_20\d{6})"', get(f"{B}/{t}/{fr}/interferograms/"))))
        rows.append({"frame": fr, "geometry": "ascending" if fr[3] == "A" else "descending", "epochs": len(ep),
                     "first_epoch": ep[0] if ep else None, "last_epoch": ep[-1] if ep else None,
                     "interferograms": len(ifg), "last_interferogram": ifg[-1] if ifg else None,
                     "epochs_2026": sum(e.startswith("2026") for e in ep)})
    return pd.DataFrame(rows)


def coherence_rows():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for fr, t in FRAMES.items():
        files = {k: RAW / f"{fr}.geo.{k}.tif" for k in ("hgt", "meancoh.12", "meancoh.24", "meancoh.48")}
        for k, f in files.items():
            if not f.exists():
                get(f"{B}/{t}/{fr}/metadata/{fr}.geo.{k}.tif", f)
        with rasterio.open(files["hgt"]) as h:
            w = from_bounds(*BOX, h.transform)
            hgt, tr, crs = h.read(1, window=w).astype(float), h.window_transform(w), h.crs
        for bl in (12, 24, 48):
            with rasterio.open(files[f"meancoh.{bl}"]) as c:
                a = np.zeros_like(hgt)
                reproject(c.read(1).astype(float), a, src_transform=c.transform, src_crs=c.crs, dst_transform=tr,
                          dst_crs=crs, resampling=Resampling.average)
                a /= 255.0 if c.dtypes[0] == "uint8" else 1.0
            for name, lo, hi in BANDS:
                m = (hgt >= lo) & (hgt < hi) & (hgt > 0) & (a > 0)
                if m.sum():
                    rows.append({"frame": fr, "baseline_days": bl, "elevation": name, "pixels": int(m.sum()),
                                 "median_coherence": round(float(np.median(a[m])), 3),
                                 "share_above_0.4": round(float(np.mean(a[m] > 0.4)), 3)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    arc = archive_rows()
    arc.to_csv(OUT / "langtang_insar_archive.csv", index=False)
    coh = coherence_rows()
    coh.to_csv(OUT / "langtang_insar_feasibility.csv", index=False)
    print(arc.to_string(index=False))
    print(coh.pivot_table(index=["elevation", "baseline_days"], columns="frame", values="median_coherence").to_string())
    sys.exit(0)
