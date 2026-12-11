# An applicability-aware urban heat screening tool with transfer calibration

Code and 1 km data accompanying the manuscript *An applicability-aware urban heat screening tool with transfer calibration for
the Guangdong–Hong Kong–Macao Greater Bay Area* (BAE-D-26-08484, revision R1).

## Purpose

The tool is a **first-stage regional screening** step. For each 1 km grid cell it combines four layers and returns one
reason code that says whether the cell is a candidate for site assessment or, if not, which condition stops it.

| Layer | Content |
|---|---|
| Demand layer | observed DayHeat, NightHeat and CmpFreq (Q2-screened MODIS), plus population |
| Opportunity layer | mapped ground opportunity (map proxy; site verification needed); used only as zero / non-zero (code X) |
| Response layer | model response (histogram gradient boosting, 28 predictors) and its applicability domain (Core / Edge / Out) |
| Transfer layer | offset calibration for a new city (protocol P3, shrunken offset estimated from 5 % of the city's 10 km blocks) |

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

## Quick start

```bash
git clone https://github.com/yalikun612612-oss/An-applicability-aware-urban-heat-screening-tool-with-transfer-calibration.git
cd An-applicability-aware-urban-heat-screening-tool-with-transfer-calibration
python -m venv .venv            # Python 3.11
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q       # reproduces the key numbers from data/ in a few seconds
```

The test needs only the files in `data/`. To run the analysis scripts themselves, copy `config/paths.example.yaml` to
`config/paths.yaml` and fill in local paths; most scripts start from raw or intermediate data that are not distributed
(see `LICENSE-DATA.md`). `requirements.txt` lists only the packages imported by this repository, pinned to the versions used
for the analysis; `earthengine-api` and `pyhdf` are needed only for the data-export and MODIS-decoding scripts.

## Repository layout

| Path | Content |
|---|---|
| `src/00_common/` | shared modules: configuration and data access, model settings, helper modules of the first-submission code |
| `src/01_outcomes/` | Q2 screening of native MODIS LST, DayHeat / NightHeat, CmpFreq, P20 and support flags |
| `src/02_predictors/` | Earth Engine exports and assembly of the 28 predictors |
| `src/03_validation/` | spatial block folds, validation ladder, nested model selection, block-wise ΔR², LOCO |
| `src/04_transfer/` | transfer protocols P0–P4, nested evaluation, cross-city prediction intervals |
| `src/05_applicability/` | PCA nearest-neighbour distance, Core / Edge / Out |
| `src/06_screening/` | demand, blue-green composition index, three capacity tiers, response support, reason codes, 27 settings, workflows W1–W4, scenario boundary report |
| `src/07_checks/` | clear-sky bias and IPW, Landsat comparison (script only), backtest design and power, image-annotation quality and sensitivity |
| `src/08_figures_tables/` | scripts for the final tables, figures and the number registry |
| `config/paths.example.yaml` | template of the path configuration |
| `data/` | 1 km processed data; column descriptions in `data/README.md` |
| `docs/USER_GUIDE.md` | step-by-step use of the tool for a new city |
| `docs/decision_log_anonymized.md` | dated decision log (pre-specified decision rules and all changes); rater names replaced by codes |
| `docs/annotation_manual_v2.md` | annotation manual used by the raters (version 2.2, Chinese) |
| `tests/test_reproduce_key_numbers.py` | reproduction test of the key numbers |

Code changes made for this release (paths moved to the configuration file, import paths for this layout) are limited to those
needed to run from this repository; no algorithm or parameter was changed.

## Limitations

**What the tool supports**

| Output                                       | Evidence in this study                                       | Not supported                                                |
| -------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Observed demand ranking (all three outcomes) | Q2 screening; support flags; Landsat r = 0.889 for DayHeat; CmpFreq ranking robust to clear-sky weighting (ρ = 0.991) | Air temperature, comfort or health risk; unweighted CmpFreq as an absolute frequency |
| Transferred DayHeat and NightHeat            | LOCO R² 0.687 / 0.764; P3 selected in all cities under nested evaluation; median city R² 0.778 / 0.766 with 5% local blocks | Uncalibrated use in a new city; guaranteed interval coverage in every city |
| Transferred CmpFreq                          | None: no reliable calibration                                | Use in a city without CmpFreq observations                   |
| Reason codes                                 | Stable for 62% of A grids across 27 settings; differ from hotspot and mismatch workflows | A ranking among A grids; parcel-level suitability            |
| Mapped ground opportunity                    | Large reduction from envelope to proxy; zero vs. positive used as a constraint | Correspondence with visible open land (imagery check failed its quality criteria) |
| Response to greening                         | Support check only                                           | Cooling effect sizes; comparison of allocation strategies    |

## Data availability

The Landsat land-surface temperature data used for the independent validation come from a separate study that has not yet
been published and are not released at this time. Only the corresponding scripts are included.

## Citation

Please cite the article and this repository (see `CITATION.cff`). The archived release DOI will be added here after the
v1.0.0 release is deposited.

## Licence

Code: MIT (`LICENSE`). Data: CC BY 4.0 with third-party terms (`LICENSE-DATA.md`).
