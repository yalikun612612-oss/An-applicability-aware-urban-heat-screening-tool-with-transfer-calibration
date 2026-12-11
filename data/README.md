# Data

All files are 1 km processed results for the 58,202 grid cells of the Guangdong–Hong Kong–Macao Greater Bay Area
(EPSG:6933 equal-area grid; key `grid_id`). No raw third-party data are included (see `../LICENSE-DATA.md`).
All four files are tracked in git (each is below 50 MB); no file needs to be downloaded separately.

| File | Rows | Produced by |
|---|---|---|
| `grid_1km_analysis_table.parquet` | 58,202 | `src/01_outcomes/s02_a_build_analysis_table_r2.py` (built on `src/02_predictors/s01_0_build_analysis_table.py`) |
| `grid_1km_reason_codes.csv` | 58,202 | `src/06_screening/s03_c_reason_codes.py` |
| `loco_oof_predictions.parquet` | 228,503 | `src/04_transfer/S07_c_loco_oof.py` (LOCO part regenerated with the code of `s03_a_transfer_protocols.py`; see below) |
| `annotation_S04R_anonymized.csv` | 826 | anonymised export of the S04R image annotation (2 raters × 413 cells) |

## `grid_1km_analysis_table.parquet`

| Column(s) | Unit | Meaning | Source |
|---|---|---|---|
| `grid_id`, `city_code`, `city_name` | – | grid identifier; city (11 cities; `city_name` in Chinese) | 1 km grid |
| `area_m2` | m² | cell area from the EPSG:6933 geometry | 1 km grid |
| `elevation_mean`, `elevation_min`, `elevation_max` | m | terrain group (5 predictors) | CGIAR SRTM 90 m v4 |
| `slope_mean`, `slope_sd` | as exported (see `src/02_predictors/07_prepare_dem.py`) | terrain group | CGIAR SRTM 90 m v4 |
| `tree_share`, `vegetation_share`, `water_share`, `blue_green_share` | fraction 0–1 | blue-green group (4 predictors) | ESA WorldCover 2021 |
| `built_cover_share`, `bare_share` | fraction 0–1 | built-morphology group | ESA WorldCover 2021 |
| `built_surface_share` | fraction 0–1 | built-morphology group | GHSL GHS-BUILT-S |
| `building_height_mean`, `building_height_sd`, `building_height_all_cells_mean` | m | built-morphology group | GHSL GHS-BUILT-H 2018 |
| `building_volume_density` | as exported from GHSL (see `src/02_predictors/02_prepare_ghsl.py`) | built-morphology group (7 predictors in total) | GHSL GHS-BUILT-V |
| `lcz_built_type`, `lcz_mode` | class code | local climate zone group (8 predictors) | global LCZ map |
| `lcz_large_lowrise_share`, `lcz_natural_share`, `lcz_compact_high_share`, `lcz_compact_mid_share`, `lcz_open_high_share`, `lcz_purity` | fraction 0–1 | LCZ group | global LCZ map |
| `nightlight_average_masked_mean_mean_2018_2022`, `nightlight_minimum_mean_mean_2018_2022`, `nightlight_median_mean_mean_2018_2022`, `nightlight_cvg_mean_mean_2018_2022` | as exported from VIIRS DNB (see `src/02_predictors/05_prepare_viirs.py`) | night-light group (4 predictors), mean of 2018–2022 annual composites | VIIRS DNB annual |
| `dayheat_q2_c`, `nightheat_q2_c` | °C | **DayHeat / NightHeat** (main outcomes): Q2-screened MODIS Terra LST anomaly against the city × date median of built cells (built share ≥ 0.10), grid-year May–Sep mean, equal-weight mean 2018–2022; NaN where valid days < 20 | MODIS MOD11A1 (native QC) |
| `n_days_day_q2`, `n_days_night_q2` | days | valid observation days (2018–2022, May–Sep) | MODIS |
| `day_support_flag`, `night_support_flag` | bool | valid days ≥ 20 | derived |
| `cmpfreq_q2_frac` | fraction 0–1 (×100 = %) | **CmpFreq**: Q2 compound (day and night) hot-event frequency among clear-sky paired days, 2018–2022; only where `p20_flag` is true | MODIS MOD11A1 (native QC) |
| `n_pairs_q2`, `p20_flag` | count; bool | valid day–night pairs; pairs ≥ 20 | derived |
| `dayheat_c`, `nightheat_c` | °C | DayHeat / NightHeat of the first submission (no native QC screening); comparison only | MODIS (GEE) |
| `fold_20km`, `fold_10km`, `block20_id`, `block10_id` | – | spatial block folds (20 km = main validation fold; 10 km blocks = calibration units) | derived |
| `cap_osm_share` | fraction 0–1 | OSM convertible share of the first submission (not de-duplicated) | OpenStreetMap |
| `cap_osm_dedup_share` | fraction 0–1 | geometry de-duplicated OSM convertible share (upper bound) | OpenStreetMap |
| `wc_nongreen_share` | fraction 0–1 | WorldCover built + bare share (theoretical envelope) | ESA WorldCover 2021 |
| `cap_min_share` | fraction 0–1 | min(`cap_osm_share`, built + bare); first-submission reference | derived |
| `cap_main_share` | fraction 0–1 | **mapped ground opportunity, main definition** = min(`cap_osm_dedup_share`, `wc_nongreen_share`) | derived |
| `population_total`, `pop_65plus`, `pop_0_5` | persons per cell | WorldPop 2020; used only in the demand term, never as predictors | WorldPop |

The 28 predictors are the five groups above (5 + 4 + 7 + 8 + 4). Six city-constant ERA5-Land variables of the first submission
are not included (they act as city labels).

## `grid_1km_reason_codes.csv`

Main setting: demand version D-main (equal-weight mean of within-city percentiles of DayHeat, NightHeat, CmpFreq and population),
demand threshold 0.75, blue-green index threshold 0.25.

| Column | Meaning |
|---|---|
| `code_main` | reason code (first match in the order N, G, O, X, U, A) |
| `stability` | share of the 27 settings (3 demand versions × demand thresholds 0.70/0.75/0.80 × index thresholds 0.20/0.25/0.30) in which the cell is A |
| `reasons`, `fail_demand`, `fail_bluegreen`, `fail_support`, `fail_capacity`, `fail_response` | all conditions that fail in the main setting |
| `demand_main`, `demand_nopop`, `demand_gba` | demand value (0–1) of the three demand versions (D-main, without population, GBA-wide percentiles) |
| `bluegreen_index` | blue-green composition index: within-city percentile of the mean robust z-score of the four blue-green shares |
| `cap_main_share` | mapped ground opportunity (fraction of the cell) |
| `cmp_imputed` | CmpFreq term of the demand taken from the 20 km out-of-fold prediction (cells with `p20_flag` false) |
| `response_class`, `base_domain` | applicability class (Core / Edge / Out) after and before the response perturbation |

## `loco_oof_predictions.parquet`

| Column | Meaning |
|---|---|
| `outcome` | DayHeat, NightHeat or CmpFreq |
| `scheme` | `LOCO` (leave-one-city-out, HGB with 28 predictors, model trained without the city) or `20km_mainfold_step1` (CmpFreq 20 km main-fold out-of-fold prediction used for demand imputation) |
| `grid_id`, `city_code`, `block10_id` | cell, city, 10 km block |
| `y`, `pred` | observed and predicted value (°C for DayHeat/NightHeat; fraction for CmpFreq) |

The LOCO predictions were regenerated with the unchanged LOCO code of `s03_a_transfer_protocols.py` (same data, settings and
seed 20260719) because the original run kept them only in a temporary folder. Before writing, the script checks that P0 and P3
per-city results equal the published per-city table within 1e-6 (largest difference 2e-15).

## `annotation_S04R_anonymized.csv`

Two raters (M1, M2) graded the same 413 cells (393 formal sample cells and 20 check cells) on paired high-resolution images.
The file keeps only an anonymous item number, the rater code, the four open-ground grades and quality indicators; grid
identifiers, rater names and initials, free-text notes and timestamps are removed. The annotation round did not pass the
pre-specified quality criteria and is reported as descriptive only.

| Column | Meaning |
|---|---|
| `item_id` | anonymous cell number; one shared numbering for both raters (I001–I413) |
| `rater` | M1 or M2 |
| `cell_code` | cell code shown on that rater's page |
| `sample_type` | `formal` or `check` |
| `is_check_cell` | True for the 20 check cells |
| `stratum` | sampling stratum of the cell in the annotation sampling frame (L0–L3, LC); empty for check cells |
| `stratum_weight` | stratum weight = stratum size in the sampling frame / frame total (L0 10,250; L1 395; L2 414; L3 465; LC 502) |
| `check_type`, `expected_rule`, `check_expected_answer` | type of check cell, expected-answer rule code and its text |
| `imagery_date_in_2020_2022` | 1 if the main image date is within 2020–2022 (`imagery_date_outside_2020_2022` is its complement) |
| `class_V`, `class_C`, `class_N`, `class_S` | grade 0–4 for idle land, construction clearing, natural bare ground, hard open ground |
| `construction`, `confidence` | construction flag; rater confidence |
| `n_edits`, `ops_*` | page operation records (zoom, drag, sub-grid toggle, divider drag, hidden time, blur count, effective and viewing time in ms) |

The annotation manual the raters used is `../docs/annotation_manual_v2.md` (version 2.2, in Chinese).
