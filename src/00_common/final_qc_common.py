from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyhdf.SD import SD, SDC
from shapely import points

from repo_config import V1_PACKAGE_ROOT  # S07: V1 package root from config/paths.yaml
PACKAGE = V1_PACKAGE_ROOT  # S07
ROOT = PACKAGE.parent
CODE_ROOT = Path(__file__).resolve().parent
RAW_ROOT = PACKAGE / "0_Raw_Data" / "MODIS_Terra_Native_QC"
GRID_PATH = PACKAGE / "0_Raw_Data" / "Boundary_Grid" / "gba_grid_1km.gpkg"
RESULT_ROOT = PACKAGE / "3_Anaylysis_Results" / "final_modis_qc_robustness"
NATIVE_DAILY = RESULT_ROOT / "02_native_grid_daily"
FIG_DATA = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Figures_Data" / "Supp_Figure_S14_MODIS_QC_CompFreq_Robustness"
FIG_CODE = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Codes"
FIG_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Figures"
TABLE_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Optimized_Tables"
MODEL_DATA = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "model_data_mechanism_2018_2022.parquet"
FOLDS = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "spatial_cv_folds.parquet"
FORMAL_GRID_YEAR = PACKAGE / "3_Anaylysis_Results" / "heat_exposure" / "grid_year_heat_2013_2024.parquet"
FORMAL_THRESHOLDS = PACKAGE / "3_Anaylysis_Results" / "heat_exposure" / "heat_thresholds_city_doy.parquet"
ROUND2_ROOT = PACKAGE / "3_Anaylysis_Results" / "reviewer_risk_round2"
MISSING_PRODUCT_DATES = [
    "2006-06-21", "2006-08-23",
    "2022-10-11", "2022-10-12", "2022-10-13", "2022-10-14", "2022-10-15",
]
SINU = "+proj=sinu +R=6371007.181 +nadgrids=@null +wktext"
TILE_BOUNDS = (11119505.197665, 3335851.559300, 12231455.717432, 2223901.039533)
RANDOM_SEED = 20260906

def ensure_dirs() -> None:
    for p in [RESULT_ROOT, NATIVE_DAILY, FIG_DATA, FIG_CODE, TABLE_ROOT, FIG_ROOT/"PDF", FIG_ROOT/"PNG", FIG_ROOT/"SVG"]:
        p.mkdir(parents=True, exist_ok=True)

def parse_hdf_date(path: Path) -> dt.date:
    token = re.search(r"\.A(\d{7})\.", path.name)
    if not token:
        raise ValueError(path.name)
    return dt.datetime.strptime(token.group(1), "%Y%j").date()

def parse_tile(path: Path) -> str:
    token = re.search(r"\.(h\d{2}v\d{2})\.", path.name)
    if not token:
        raise ValueError(path.name)
    return token.group(1)

def decode_qc(values):
    q = np.asarray(values, dtype=np.uint8)
    return {
        "mandatory_qa": q & 3,
        "data_quality": (q >> 2) & 3,
        "emissivity_error": (q >> 4) & 3,
        "lst_error": (q >> 6) & 3,
    }

def qc_mask(lst, qc, spec: str):
    lst = np.asarray(lst)
    q = np.asarray(qc, dtype=np.uint8)
    d = decode_qc(q)
    valid_lst = (lst >= 7500) & (lst <= 65535)
    if spec == "C2":
        return valid_lst & (d["mandatory_qa"] == 0)
    if spec == "C3":
        return valid_lst & (d["mandatory_qa"] == 0) & (d["data_quality"] == 0) & (d["emissivity_error"] <= 1) & (d["lst_error"] == 0)
    if spec == "C4":
        return valid_lst & (d["mandatory_qa"] <= 1) & (d["data_quality"] <= 1) & (d["emissivity_error"] <= 1) & (d["lst_error"] <= 1)
    raise ValueError(spec)

def build_pixel_mapping(force: bool = False) -> tuple[pd.DataFrame, dict]:
    ensure_dirs()
    out = RESULT_ROOT / "01_native_qc_audit" / "native_pixel_to_project_grid.parquet"
    meta_path = RESULT_ROOT / "01_native_qc_audit" / "native_pixel_mapping_metadata.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and meta_path.exists() and not force:
        return pd.read_parquet(out), json.loads(meta_path.read_text(encoding="utf-8"))
    grid = gpd.read_file(GRID_PATH)[["grid_id", "geometry"]]
    grid = grid.to_crs(SINU).reset_index(drop=True)
    ulx, uly, lrx, lry = TILE_BOUNDS
    px = (lrx - ulx) / 1200
    py = (uly - lry) / 1200
    b = grid.total_bounds
    c0 = max(0, int(np.floor((b[0]-ulx)/px))-2)
    c1 = min(1199, int(np.ceil((b[2]-ulx)/px))+2)
    r0 = max(0, int(np.floor((uly-b[3])/py))-2)
    r1 = min(1199, int(np.ceil((uly-b[1])/py))+2)
    rr, cc = np.meshgrid(np.arange(r0,r1+1), np.arange(c0,c1+1), indexing="ij")
    xx = ulx + (cc.ravel()+0.5)*px
    yy = uly - (rr.ravel()+0.5)*py
    pts = gpd.GeoDataFrame({"native_row":rr.ravel(),"native_col":cc.ravel()}, geometry=points(xx,yy), crs=SINU)
    joined = gpd.sjoin(pts, grid, predicate="within", how="inner")
    mapping = joined[["native_row","native_col","grid_id"]].copy()
    order = pd.read_parquet(MODEL_DATA, columns=["grid_id","city_code"]).drop_duplicates("grid_id").sort_values("grid_id").reset_index(drop=True)
    order["grid_index"] = np.arange(len(order), dtype=np.int32)
    mapping = mapping.merge(order, on="grid_id", validate="many_to_one").sort_values(["grid_index","native_row","native_col"]).reset_index(drop=True)
    mapping.to_parquet(out, index=False)
    counts = mapping.groupby("grid_id").size()
    meta = {
        "method": "native MOD11A1 pixel centers within EPSG:6933 project grid polygons; arithmetic mean after native-pixel QC mask",
        "tile": "h28v06", "native_shape": [1200,1200],
        "subset_rows": [r0,r1], "subset_cols": [c0,c1],
        "native_pixel_size_m": [px,py], "mapping_rows": len(mapping),
        "mapped_project_grids": int(mapping.grid_id.nunique()),
        "project_grids": int(len(order)), "min_pixels_per_grid": int(counts.min()),
        "median_pixels_per_grid": float(counts.median()), "max_pixels_per_grid": int(counts.max()),
    }
    meta_path.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    return mapping, meta

def open_hdf(path: Path):
    relative = path.resolve().relative_to(ROOT.resolve())
    return SD(relative.as_posix(), SDC.READ)

def hdf_subset(path: Path, band: str, mapping_meta: dict):
    r0,r1 = mapping_meta["subset_rows"]; c0,c1 = mapping_meta["subset_cols"]
    h = open_hdf(path)
    return h.select(band).get(start=(r0,c0), count=(r1-r0+1,c1-c0+1))

def sha256(path: Path, chunk: int = 8*1024*1024) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        while data:=f.read(chunk):
            h.update(data)
    return h.hexdigest()

def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str)+"\n", encoding="utf-8")
