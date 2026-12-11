# User guide: applying the screening tool to a new city

This guide describes the steps as implemented in `src/`. Script names refer to this repository; inputs and outputs are given for
each step. Paths are resolved through `config/paths.yaml` (template: `config/paths.example.yaml`). Random seed: 20260719.

The new city needs a 1 km grid in EPSG:6933 aligned with the study grid, and the same raw sources as listed in
`LICENSE-DATA.md`.

## Step 1 – Outcomes and support flags

| | |
|---|---|
| Scripts | `src/01_outcomes/01_inventory_and_qc_audit.py`, `02_build_area_weighted_native_daily.py`, `03_build_redefined_compfreq.py`, `s01_e0_q2_dayheat_nightheat.py`, `s02_a_build_analysis_table_r2.py` |
| Input | MODIS MOD11A1 daily LST with native QC (HDF), 1 km grid, WorldCover 2021 built share |
| Output | per cell: `dayheat_q2_c`, `nightheat_q2_c`, `n_days_day_q2`, `n_days_night_q2`, `day_support_flag`, `night_support_flag`, `cmpfreq_q2_frac`, `n_pairs_q2`, `p20_flag` (columns as in `data/grid_1km_analysis_table.parquet`) |

1. Keep LST values that pass the Q2 native QC screen and aggregate the native pixels to the 1 km cells by area weighting.
2. DayHeat / NightHeat: for each city and date, reference = median Q2 LST of cells with WorldCover built share ≥ 0.10;
   anomaly = cell LST − reference; mean over May–September of each year, then the equal-weight mean of 2018–2022.
   A city-date is dropped when its valid built cells < min(30, 50 % of the city's built cells).
3. CmpFreq: share of clear-sky day–night pairs in which both day and night LST exceed the city × day-of-year 90th percentile
   threshold, 2018–2022 (Q2 screening).
4. Support: `day_support_flag` / `night_support_flag` = valid days ≥ 20; `p20_flag` = valid pairs ≥ 20. Values with less support
   are set to missing.

## Step 2 – The 28 predictors

| | |
|---|---|
| Scripts | `src/02_predictors/export_*_grid.py` (Earth Engine), `01_prepare_worldcover.py` … `07_prepare_dem.py`, `08_merge_final_tables.py`, `s01_0_build_analysis_table.py` |
| Input | ESA WorldCover 2021, GHSL, global LCZ map, VIIRS DNB annual composites 2018–2022, SRTM 90 m |
| Output | the 28 predictor columns listed in `data/README.md` (terrain 5, blue-green 4, built morphology 7, LCZ 8, night light 4) |

The predictor list is `FEATURES28` in `src/00_common/data_access.py`. City-constant climate variables are not used.

## Step 3 – Model prediction

| | |
|---|---|
| Code | `make_hgb()` in `src/00_common/data_access.py` (as used by `src/04_transfer/s03_a_transfer_protocols.py`) |
| Input | `data/grid_1km_analysis_table.parquet` (training cells), the new city's 28 predictors |
| Output | predicted DayHeat, NightHeat for every cell of the new city |

Model: median imputation followed by `HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, l2_regularization=0.05,
random_state=20260719)`, one model per outcome, trained on the cells of the study area that have the outcome (support ≥ 20).
No fitted model file is distributed; the model is refitted from the data table with these settings.

## Step 4 – Transfer calibration of DayHeat and NightHeat (protocol P3)

| | |
|---|---|
| Code | `run_outcome()` in `src/04_transfer/s03_a_transfer_protocols.py`; reproduced in `tests/test_reproduce_key_numbers.py` |
| Input | Step 3 predictions, observed DayHeat / NightHeat on the calibration cells, 10 km block identifiers, LOCO residuals of the study cities (`data/loco_oof_predictions.parquet`) |
| Output | calibrated DayHeat and NightHeat |

1. Draw m = max(1, ⌈0.05 × B⌉) of the city's B 10 km blocks at random (at most B/2); their cells with observations are the
   calibration cells.
2. Residual r = prediction − observation. Offset d = mean of r over the calibration cells.
3. s² = variance (ddof = 1) of the block-mean residuals of the m calibration blocks
   (if m = 1: median, over the study cities, of the variance of their 10 km block-mean LOCO residuals).
4. τ² = variance (ddof = 1), across the study cities, of their city-mean LOCO residuals.
5. Shrinkage weight w = τ² / (τ² + s² / m); calibrated prediction = prediction − w × d.

## Step 5 – CmpFreq

CmpFreq is not transferred. Use the local observed CmpFreq (Step 1) on cells with `p20_flag` true. In the study area, cells
without P20 support took the CmpFreq term of the demand from the 20 km out-of-fold prediction and are flagged `cmp_imputed`;
these cells also fail the observation-support condition.

## Step 6 – Demand and reason codes

| | |
|---|---|
| Scripts | `src/06_screening/s01_e1_osm_overlap.py`, `s02_c_capacity_priority.py` (mapped ground opportunity), `src/05_applicability/a5_appdomain.py` (applicability), `src/06_screening/s03_c_reason_codes.py` (demand, index, codes, 27 settings) |
| Input | Steps 1–5, WorldPop population, OpenStreetMap, WorldCover |
| Output | per cell as in `data/grid_1km_reason_codes.csv` |

1. Demand (D-main) = equal-weight mean of the within-city percentile ranks of DayHeat, NightHeat, CmpFreq and population.
2. Blue-green composition index = within-city percentile of the mean robust z-score (median, interquartile range) of
   `tree_share`, `vegetation_share`, `water_share`, `blue_green_share`.
3. Mapped ground opportunity (`cap_main_share`) = min(de-duplicated OSM convertible share, WorldCover built + bare share).
4. Observation support = `day_support_flag` and `night_support_flag` and `p20_flag`.
5. Response support: the cell is converted at once up to its mapped ground opportunity under the main tree-type rule and scored
   with the applicability model (median imputation, standardisation, PCA retaining 95 % variance, nearest-neighbour distance;
   Core ≤ 95th percentile < Edge ≤ 99th percentile < Out of the reference distances); Core and Edge count as supported.
6. Codes, first match in this order: N if demand < 0.75; G if blue-green index > 0.25; O if observation support is false;
   X if mapped ground opportunity = 0; U if response support is Out; A otherwise.
7. Stability: repeat step 6 for the 27 settings (demand versions D-main, without population, GBA-wide percentiles ×
   demand thresholds 0.70, 0.75, 0.80 × index thresholds 0.20, 0.25, 0.30); `stability` = share of settings with code A.

## Step 7 – Next step for each reason code

The next step attached to each code is the one given in the reason-code table of the README (manuscript Table 5).

**Reason codes**（evaluated in order; each grid receives the first code whose condition applies）

| Code | Meaning                       | Condition                                                    | Suggested next step                                   |
| ---- | ----------------------------- | ------------------------------------------------------------ | ----------------------------------------------------- |
| N    | Demand not high               | Demand < 0.75                                                | No action from this screen                            |
| G    | Already relatively green      | Demand ≥ 0.75; blue–green index > 0.25                       | Manage existing green rather than add green           |
| O    | More observation needed       | Above passed; any observation-support flag false             | Obtain additional observations before deciding        |
| X    | No mapped ground opportunity  | Above passed; mapped capacity = 0                            | Consider building-integrated or street-level measures |
| U    | Response uncertain            | Above passed; capacity > 0; perturbed state outside predictor support | Treat model-based response estimates with caution     |
| A    | Candidate for site assessment | All conditions met                                           | Site assessment                                       |

Main setting: demand = equal-weight mean of within-city percentiles of observed DayHeat, NightHeat, CmpFreq and population; high demand ≥ 0.75; blue–green index ≤ 0.25.
