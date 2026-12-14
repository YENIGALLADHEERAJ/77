"""Download global inputs for Seven Hills World. Run with `python -I`.

  * UGLC - Unified Global Landslide Catalogue (ESSD 2026), point records, CC-BY-NC-4.0 (Zenodo 18643456)
  * NASA global landslide susceptibility map, ~1 km (Stanley & Kirschbaum 2017)
  * NOAA CPC Global Unified Gauge-Based Analysis of Daily Precipitation, 0.5 deg, via NOAA PSL (keyless, near real time)
  * Natural Earth 1:110m country outlines (public domain), for the world map

    python -I scripts/download_global.py                 # everything (several GB)
    python -I scripts/download_global.py --operational   # only the map outlines, for the daily job
"""
import sys
from pathlib import Path

import requests

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = Path(ARGS[0]) if ARGS else Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "global"
YEARS = range(2006, 2027)


def fetch(url: str, dest: Path, min_bytes: int = 1000, refresh: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes and not refresh:
        print("cached", dest.name, flush=True)
        return
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    print("got", dest.name, dest.stat().st_size, flush=True)


def main() -> None:
    fetch("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson",
          RAW / "naturalearth" / "ne_110m_admin_0_countries.geojson")
    if "--operational" in sys.argv:  # the daily job reads CPC itself and uses the frozen artifacts
        return
    fetch("https://gpm.nasa.gov/sites/default/files/downloads/global-landslide-susceptibility-map-2-27-23.tif",
          RAW / "susceptibility" / "global-landslide-susceptibility.tif", 1_000_000)
    for y in YEARS:  # the current year's file grows daily, so always refresh it
        fetch(f"https://downloads.psl.noaa.gov/Datasets/cpc_global_precip/precip.{y}.nc",
              RAW / "cpc" / f"precip.{y}.nc", 10_000_000, refresh=(y == max(YEARS)))
    fetch("https://zenodo.org/records/18643456/files/UGLC_point.csv?download=1",
          RAW / "uglc" / "UGLC_point.csv", 300_000_000)


if __name__ == "__main__":
    main()
