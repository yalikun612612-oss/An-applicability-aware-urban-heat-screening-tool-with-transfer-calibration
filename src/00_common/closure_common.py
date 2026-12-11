from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


from repo_config import V1_PACKAGE_ROOT  # S07: V1 package root from config/paths.yaml
PACKAGE = V1_PACKAGE_ROOT  # S07
ROOT = PACKAGE.parent
CODE_ROOT = Path(__file__).resolve().parent
RESULT_ROOT = PACKAGE / "3_Anaylysis_Results" / "compfreq_final_closure"
RESCUE_ROOT = PACKAGE / "3_Anaylysis_Results" / "compfreq_final_rescue_redefinition"
RESCUE_CODE = Path(__file__).resolve().parent  # S07: rescue_common.py is in src/00_common
MODEL_DATA = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "model_data_mechanism_2018_2022.parquet"
FOLDS = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "spatial_cv_folds.parquet"
DOMAIN_GRID = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "transferability_appdomain_reanalysis" / "05_AppDomain_Grid.parquet"
OLD_LOCO = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "transferability_appdomain_reanalysis" / "02_LOCO_City_Summary.parquet"
OSM_GRID = PACKAGE / "0_Raw_Data" / "OSM_Land_Constraints" / "osm_grid_constraints.parquet"
GRID_GPKG = PACKAGE / "0_Raw_Data" / "Boundary_Grid" / "gba_grid_1km.gpkg"
TABLE_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Optimized_Tables"
FIG_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Figures"
FIG_DATA_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Figures_Data"
FIG_CODE_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Codes"
SEED = 20260719
TARGET = "compound_hot_frequency_2018_2022"


def ensure_dirs() -> None:
    for path in [RESULT_ROOT, TABLE_ROOT, FIG_DATA_ROOT, FIG_CODE_ROOT,
                 FIG_ROOT / "PDF", FIG_ROOT / "PNG", FIG_ROOT / "SVG"]:
        path.mkdir(parents=True, exist_ok=True)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def rescue_common():
    sys.path.insert(0, str(RESCUE_CODE))
    import rescue_common as module
    return module


def model_frame() -> tuple[pd.DataFrame, list[str]]:
    rescue = rescue_common()
    common = rescue.model_helpers()
    base = common.load_model_frame()
    features = common.frozen_features(base)
    if len(features) != 34:
        raise RuntimeError(f"Expected 34 predictors, found {len(features)}")
    pooled = pd.read_parquet(RESCUE_ROOT / "03_spatial_pooled_2018_2022_compfreq.parquet")
    target = pooled[(pooled.specification == "Q2") & (pooled.valid_paired_observations >= 20)][
        ["grid_id", "compound_frequency", "valid_paired_observations"]
    ].rename(columns={"compound_frequency": TARGET})
    data = base.drop(columns=[TARGET], errors="ignore").merge(target, on="grid_id", how="left", validate="one_to_one")
    return data, features

