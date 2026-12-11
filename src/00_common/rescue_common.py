from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyhdf.SD import SD, SDC

from repo_config import V1_PACKAGE_ROOT  # S07: V1 package root from config/paths.yaml
PACKAGE = V1_PACKAGE_ROOT  # S07
ROOT = PACKAGE.parent
CODE_ROOT = Path(__file__).resolve().parent
RESULT_ROOT = PACKAGE / "3_Anaylysis_Results" / "compfreq_final_rescue_redefinition"
RAW_HDF = PACKAGE / "0_Raw_Data" / "MODIS_Terra_Native_QC"
GRID_PATH = PACKAGE / "0_Raw_Data" / "Boundary_Grid" / "gba_grid_1km.gpkg"
PRIOR_QC_ROOT = PACKAGE / "3_Anaylysis_Results" / "final_modis_qc_robustness"
PRIOR_NATIVE_DAILY = PRIOR_QC_ROOT / "02_native_grid_daily"
DAILY_ROOT = RESULT_ROOT / "02_native_grid_daily"
MODEL_DATA = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "model_data_mechanism_2018_2022.parquet"
FOLDS = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "spatial_cv_folds.parquet"
FIG_DATA_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Figures_Data"
FIG_CODE_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Codes"
FIG_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Figures"
TABLE_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Optimized_Tables"
SINU = "+proj=sinu +R=6371007.181 +nadgrids=@null +wktext"
TILE_BOUNDS = (11119505.197665, 3335851.559300, 12231455.717432, 2223901.039533)
SEED = 20260907
SPECS = ("Q0", "Q1", "Q2", "Q3")
SUPPORTS = {"P10": 10, "P20": 20, "P30": 30}
REPRESENTATIVE_DATES = [
    "2003-05-15", "2006-07-15", "2010-09-01", "2014-06-15",
    "2018-07-01", "2022-08-15", "2024-09-15",
]


def ensure_dirs() -> None:
    for path in [RESULT_ROOT, DAILY_ROOT, FIG_DATA_ROOT, FIG_CODE_ROOT, TABLE_ROOT,
                 FIG_ROOT / "PDF", FIG_ROOT / "PNG", FIG_ROOT / "SVG"]:
        path.mkdir(parents=True, exist_ok=True)


def parse_date(path: Path) -> dt.date:
    return dt.datetime.strptime(path.name.split(".")[1][1:], "%Y%j").date()


def open_hdf(path: Path):
    relative = path.resolve().relative_to(ROOT.resolve())
    return SD(relative.as_posix(), SDC.READ)


def decode_qc(values):
    q = np.asarray(values, dtype=np.uint8)
    return {
        "mandatory": q & 3,
        "data_quality": (q >> 2) & 3,
        "emissivity_error": (q >> 4) & 3,
        "lst_error": (q >> 6) & 3,
    }


def qc_mask(lst, qc, spec: str):
    lst = np.asarray(lst)
    decoded = decode_qc(qc)
    produced = (lst >= 7500) & (lst <= 65535)
    if spec == "Q0":
        return produced
    if spec == "Q1":
        return produced & (decoded["mandatory"] == 0)
    if spec == "Q2":
        return produced & (decoded["mandatory"] <= 1) & (decoded["data_quality"] <= 1) & (decoded["emissivity_error"] <= 1) & (decoded["lst_error"] <= 1)
    if spec == "Q3":
        return produced & (decoded["mandatory"] == 0) & (decoded["data_quality"] == 0) & (decoded["emissivity_error"] <= 1) & (decoded["lst_error"] == 0)
    raise ValueError(spec)


def mapping_and_meta():
    mapping = pd.read_parquet(PRIOR_QC_ROOT / "01_native_qc_audit" / "native_pixel_to_project_grid.parquet")
    meta = json.loads((PRIOR_QC_ROOT / "01_native_qc_audit" / "native_pixel_mapping_metadata.json").read_text(encoding="utf-8"))
    return mapping, meta


def grid_lookup():
    return pd.read_parquet(PRIOR_QC_ROOT / "grid_lookup.parquet").sort_values("grid_index").reset_index(drop=True)


def hdf_for_date(value: str | dt.date) -> Path:
    date = pd.Timestamp(value).date()
    token = date.strftime("%Y%j")
    matches = list(RAW_HDF.glob(f"MOD11A1.A{token}.h28v06.061.*.hdf"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one granule for {date}, found {len(matches)}")
    return matches[0]


def model_helpers():
    path = Path(__file__).resolve().parent  # S07: round2_common.py is in src/00_common
    sys.path.insert(0, str(path))
    import round2_common
    return round2_common
