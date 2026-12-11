# Data licence

The processed 1 km data in `data/` are released under the
**Creative Commons Attribution 4.0 International licence (CC BY 4.0)**, https://creativecommons.org/licenses/by/4.0/,
subject to the terms of the third-party sources they are derived from (below). Raw third-party data are not redistributed.

Derived values from OpenStreetMap (`cap_osm_share`, `cap_osm_dedup_share`, `cap_min_share`, `cap_main_share` and every
quantity computed from them) are **© OpenStreetMap contributors** and are available under the
Open Database License (ODbL) 1.0, https://opendatacommons.org/licenses/odbl/.

## Third-party sources

The licence column follows the official statement of each provider. Entries marked **待核实 (to be verified)** could not be
confirmed from the material available to the authors when this release was prepared; users should check the provider's
current terms.

| Source | Used for | Product / access | Licence |
|---|---|---|---|
| MODIS Terra Land Surface Temperature (NASA LP DAAC) | DayHeat, NightHeat, CmpFreq | MOD11A1 daily 1 km, native QC (HDF) | 待核实 (to be verified) |
| ESA WorldCover 2021 | blue-green and built shares; theoretical envelope | `ESA/WorldCover/v200` (Google Earth Engine) | CC BY 4.0 |
| GHSL – Global Human Settlement Layer (European Commission JRC) | built surface, building height, building volume | `JRC/GHSL/P2023A` GHS-BUILT-S, -H, -V | CC BY 4.0 |
| Local Climate Zones (global LCZ map) | LCZ predictors | `RUB/RUBCLIM/LCZ/global_lcz_map/latest` | 待核实 (to be verified) |
| VIIRS Day/Night Band annual composites | night-light predictors | `NOAA/VIIRS/DNB/ANNUAL_V21`, `ANNUAL_V22` | 待核实 (to be verified) |
| WorldPop | population in the demand term | `WorldPop/GP/100m/pop`, `pop_age_sex` | CC BY 4.0 |
| OpenStreetMap (Geofabrik extract) | mapped ground opportunity | Geofabrik Guangdong extract | ODbL 1.0; derived data: “© OpenStreetMap contributors” |
| ERA5-Land (Copernicus Climate Change Service) | background air temperature in the clear-sky bias check (not a predictor) | `ECMWF/ERA5_LAND/DAILY_AGGR` | Copernicus licence (Licence to use Copernicus Products) |
| SRTM 90 m digital elevation model v4 (CGIAR-CSI) | terrain predictors | `CGIAR/SRTM90_V4` | 待核实 (to be verified) |

## Not included

- Landsat land-surface temperature used for the independent validation comes from a separate study that is not yet published;
  these data (including the per-grid Landsat values) are not released. Only the scripts are included
  (`src/07_checks/s02_g_landsat_validation.py`, `src/08_figures_tables/s06l_5_landsat_grid_anomaly.py`).
- Original annotation exports with rater identifiers are not released; `data/annotation_S04R_anonymized.csv` is the public version.
