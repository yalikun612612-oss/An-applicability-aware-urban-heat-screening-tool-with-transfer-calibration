from __future__ import annotations

import sys
import os
from pathlib import Path


from repo_config import V1_PACKAGE_ROOT  # S07: V1 package root from config/paths.yaml
PROJECT_ROOT = V1_PACKAGE_ROOT  # S07
CODE_ROOT = PROJECT_ROOT / "1_Analysis_Codes"
WORK_ROOT = Path(os.environ.get("SUBMISSION_PACKAGE_WORK_ROOT", PROJECT_ROOT)).resolve()


def project_path(*parts: str) -> Path:
    if parts and parts[0] == "code":
        return CODE_ROOT.joinpath(*parts[1:])
    return WORK_ROOT.joinpath(*parts)


def add_utils_to_path() -> None:
    utils = CODE_ROOT / "00_utils"
    if str(utils) not in sys.path:
        sys.path.insert(0, str(utils))


def ensure_project_dirs() -> None:
    dirs = [
        "data/raw/gee_exports",
        "data/external_manual/boundary",
        "data/enhancement/landsat_lst_validation",
        "data/enhancement/modis_ndvi_evi",
        "data/intermediate/heat_panel/daily_city_year",
        "data/intermediate/compound_heat/grid_day_events",
        "data/intermediate/static_prepared",
        "data/final",
        "outputs/figures/main",
        "outputs/figures/appendix",
        "outputs/maps",
        "outputs/tables",
        "outputs/model_objects",
        "outputs/logs",
        "outputs/reports",
    ]
    for d in dirs:
        project_path(d).mkdir(parents=True, exist_ok=True)
