"""Download static (time-invariant) inputs for Seven Hills.

Each source lands in its own folder under data/raw/. Run with `python -I`.
Sources:
  * BIPAD landslide incident labels 2016-2024 (NDRRMA), via the landslide-forecast-nepal repository
  * 77-district boundaries (OCHA COD via github.com/mesaugat/geoJSON-Nepal)
  * BGS METEOR rainfall-triggered landslide susceptibility, 90 m (Zenodo 18891753, ODbL)
  * Copernicus GLO-90 DEM tiles (public AWS bucket, no key)
  * Sentinel-1-timed monsoon landslide inventory (Burrows et al. 2023, Zenodo 7970874)
"""
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def fetch(url: str, dest: Path, min_bytes: int = 1000) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print("cached", dest.name)
        return dest
    with requests.get(url, stream=True, timeout=300) as r:
        if r.status_code == 404:
            print("missing", url)
            return dest
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    print("got", dest.name, dest.stat().st_size)
    return dest


def main() -> None:
    # BIPAD (NDRRMA) verified landslide incidents 2016-2024, as published with the MIT-licensed
    # landslide-forecast-nepal repository (downloaded from bipadportal.gov.np on 17 July 2025)
    fetch("https://raw.githubusercontent.com/kelsdoerksen/landslide-forecast-nepal/main/Sample/"
          "bipad_records_2016-2024_july172025download.csv", RAW / "bipad" / "bipad_records_2016-2024.csv")
    fetch("https://raw.githubusercontent.com/mesaugat/geoJSON-Nepal/master/nepal-districts-new.geojson",
          RAW / "boundaries" / "nepal-districts-77.geojson")

    z = fetch("https://zenodo.org/records/18891753/files/METEOR_Landslide_RainfallSusceptibility_Nepal.zip?download=1",
              RAW / "meteor" / "meteor.zip", 10_000_000)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(RAW / "meteor")

    for name in ["landslide-timing-info-15_17_18_19.zip",
                 "Nepal_monsoon-polygons-west-extensions_15_17_18_19.zip"]:
        z = fetch(f"https://zenodo.org/records/7970874/files/{name}?download=1", RAW / "zenodo" / name)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(RAW / "zenodo" / name.replace(".zip", ""))

    for lat in range(26, 31):
        for lon in range(80, 89):
            tile = f"Copernicus_DSM_COG_30_N{lat:02d}_00_E{lon:03d}_00_DEM"
            fetch(f"https://copernicus-dem-90m.s3.amazonaws.com/{tile}/{tile}.tif",
                  RAW / "dem" / f"{tile}.tif")


if __name__ == "__main__":
    main()
