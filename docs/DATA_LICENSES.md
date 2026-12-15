# Data sources, licences and required attribution

*Checked against each provider's own licence statement on 14 December 2026. This is a practical summary,
not legal advice. The repository's own code has no licence yet, so by default all rights are reserved by its
owner; choosing one is the owner's decision.*

Raw data are never committed (`data/` is git-ignored). Scripts download them from the original providers.

| Dataset | Used for | Licence / terms | Commercial use | Attribution to show |
|---|---|---|---|---|
| **Unified Global Landslide Catalogue (UGLC)**, Zenodo [18643456](https://zenodo.org/records/18643456) | World labels | CC-BY-NC-4.0 | **No** | Cite UGLC (ESSD 2026) and state the licence |
| **Open-Meteo API** (GFS previous runs, ERA5 archive) | Nepal forecast rain (GFS); ERA5 study | API data CC-BY 4.0; the free API is for **non-commercial use only** ([terms](https://open-meteo.com/en/terms)) | **No** on the free tier (paid plan or self-hosting otherwise) | "Weather data by Open-Meteo.com" with a link, plus the licence |
| ERA5 (via Open-Meteo) | ERA5 study (Nepal) | Copernicus Climate Change Service licence | Yes | "Contains modified Copernicus Climate Change Service information" |
| **BGS METEOR Nepal susceptibility map**, Zenodo [18891753](https://zenodo.org/records/18891753) | Nepal district susceptibility features | ODbL 1.0 | Yes, share-alike | Attribute BGS METEOR. A derived *database* made public must be offered under ODbL; maps and figures need attribution only |
| Monsoon landslides timed with Sentinel-1 (Burrows et al. 2023), Zenodo [7970874](https://zenodo.org/records/7970874) | Nepal label audit | CC-BY-4.0 | Yes | Cite Burrows et al. (2023) |
| BIPAD incident records (NDRRMA, Government of Nepal), public [BIPAD portal](https://bipadportal.gov.np) API | Nepal labels | No licence statement checked for the API | Check with NDRRMA for operational use | Credit BIPAD / NDRRMA |
| Earlier CSV export of the same records, via [landslide-forecast-nepal](https://github.com/kelsdoerksen/landslide-forecast-nepal) | Label date audit only | The redistributing repository is MIT-licensed; the records originate from the BIPAD portal | Check with NDRRMA for operational use | Credit BIPAD / NDRRMA and the repository |
| Nepal district boundaries, [geoJSON-Nepal](https://github.com/mesaugat/geoJSON-Nepal) (OCHA COD) | Nepal map | MIT (repository, archived) | Yes | Credit the repository and OCHA COD |
| **NASA POWER** (MERRA-2) | Nepal observed rain and soil wetness | Free; NASA asks for its reference in publications | Yes | "The data was obtained from NASA Langley Research Center's POWER project, funded through the NASA Earth Science Division." |
| **NOAA CPC Global Unified Gauge-Based Analysis of Daily Precipitation** (via NOAA PSL) | World observed rain | US government, public | Yes | PSL asks: "data provided by the NOAA PSL, Boulder, Colorado, USA, from their website at https://psl.noaa.gov" |
| **NOAA GEFSv12** reforecast and operational runs (NOAA Open Data Dissemination on AWS) | World forecast rain | "Open to the public and can be used as desired" | Yes | Courtesy credit to NOAA |
| NASA global landslide susceptibility map (Stanley & Kirschbaum 2017) | World domain and terrain features | NASA public data | Yes | Cite Stanley & Kirschbaum (2017) |
| Copernicus GLO-90 DEM (AWS open data) | Nepal relief and slope | Free for the general public under the Copernicus DEM licence | Yes | "Copernicus DEM GLO-90, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA" |
| Natural Earth 1:110m countries | World map outlines | Public domain | Yes | Not required |

## What this means in practice

1. **Non-commercial, as things stand.** The world layer is trained on UGLC (CC-BY-NC), and the Nepal layer's
   forecast rain comes through Open-Meteo's free, non-commercial API. Whether a model trained on CC-BY-NC labels
   counts as adapted material is legally unsettled, so the safe reading is that both layers are for
   non-commercial, research and humanitarian use. A commercial or paid service would need a commercial UGLC
   arrangement (or other labels) and a paid Open-Meteo plan, a self-hosted Open-Meteo, or direct NOAA downloads.
   The world layer's rain inputs (CPC and GEFS) are already NOAA-direct.
2. **Attribution on every page that shows the data.** Both map pages carry a data-credits line built from the
   table above.
3. **Choosing a code licence** is independent of the data terms. A permissive licence (MIT, Apache-2.0) suits
   research code. Whatever is chosen should say that the data keep their own licences (this file).
