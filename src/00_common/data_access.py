"""Unified, misuse-proof data access for BAE_R1_Rebuild (Decision D-10).

* Every input is resolved through config/paths.yaml.
* Requesting a forbidden column raises ForbiddenColumnError with the reason.
* With columns=None, forbidden columns are dropped from the returned frame (they are never handed out).
* read_unrestricted() is the single, explicit escape hatch; it requires a written reason (e.g. ERA5 as city-day
  background temperature in S01-E4, which is not a predictor and therefore does not violate D-04).
"""
from __future__ import annotations

import csv
import hashlib
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE_ROOT = Path(__file__).resolve().parents[1]
PATHS = yaml.safe_load((CODE_ROOT.parent / "config" / "paths.yaml").read_text(encoding="utf-8"))  # S07
REBUILD = Path(PATHS["rebuild_root"])
SEED = int(PATHS["seed"])

ERA5_COLUMNS = ["air_temp_mean_mean_2018_2022", "dewpoint_temp_mean_mean_2018_2022", "relative_humidity_mean_mean_2018_2022",
                "wind_speed_mean_mean_2018_2022", "solar_radiation_mean_mean_2018_2022", "precipitation_sum_mm_mean_2018_2022"]
_ERA5_REASON = "ERA5 城市常数变量（每城一个值），作为预测变量相当于城市标签（D-04、Step0 D1/D2）"
_OLD_CMP = "旧 CmpFreq（固定 153 天分母、GEE 端 QC），与终稿 Q2-P20 不同；CmpFreq 请用 cmpfreq_q2_frac（Phase0 C1，D-10）"
# global: forbidden in every table
FORBIDDEN_GLOBAL = {"compound_hot_frequency_2018_2022": _OLD_CMP,
                    "precipitation_mean_hourly_mm_mean_2018_2022": _ERA5_REASON,
                    **{c: _ERA5_REASON for c in ERA5_COLUMNS}}
# table-specific
FORBIDDEN_BY_TABLE = {
    "gba_grid_year_panel": {"DayHeat": "gba_grid_year_panel 中的 DayHeat 实为白天热事件频率，不是地表热异常（Phase0 C6）",
                            "NgtHeat": "gba_grid_year_panel 中的 NgtHeat 实为夜间热事件频率，不是地表热异常（Phase0 C6）",
                            "CmpFreq": "gba_grid_year_panel 中的 CmpFreq 为旧 153 天定义（Phase0 C6）"},
    "grid_year_heat": {"compound_hot_frequency": "grid_year_heat_2013_2024 中的 compound_hot_frequency 为旧定义（153 天分母，Phase0 C6）"},
    "heat_mechanism": {},
    # D-18 / CHECKLIST S02: the observed post-period DiD must not be read before the back-test design is frozen
}


class ForbiddenColumnError(KeyError):
    pass


# ----------------------------------------------------------------------------- quarantine (D-36, D-37)
QUARANTINE_DIRNAME = PATHS.get("blocked_dirname", "__blocked__")  # S07
QUARANTINED_ASSETS = {"ANN-RETURN-MAIN-A1", "ANN-RETURN-SECOND-A2"}
_BLOCKED_REASON = "D-36、D-37：作废数据，不得用于任何分析（见 docs/decision_log_anonymized.md）"  # S07


class QuarantinedError(PermissionError):
    pass


def guard_path(path) -> Path:
    """Raise QuarantinedError for any path inside the blocked folder (D-36, D-37); otherwise return the path."""
    p = Path(path)
    if QUARANTINE_DIRNAME.lower() in str(p).replace("\\", "/").lower():
        raise QuarantinedError(f"禁止访问 {p}：{_BLOCKED_REASON}")
    return p


def check_asset(asset_id: str) -> None:
    """Raise QuarantinedError for quarantined / invalid assets (D-36)."""
    if asset_id in QUARANTINED_ASSETS:
        raise QuarantinedError(f"禁止访问资产 {asset_id}：{_BLOCKED_REASON}")
    reg = pd.read_csv(path_of("shared.asset_registry"), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    row = reg[reg.asset_id == asset_id]
    if len(row) and row.status.iloc[0].upper().startswith("INVALID"):
        raise QuarantinedError(f"禁止访问资产 {asset_id}（状态 {row.status.iloc[0]}）：{_BLOCKED_REASON}")


def asset_path(asset_id: str) -> Path:
    """Path of a registered asset; quarantined / invalid assets raise QuarantinedError."""
    check_asset(asset_id)
    reg = pd.read_csv(path_of("shared.asset_registry"), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    row = reg[reg.asset_id == asset_id]
    if not len(row):
        raise KeyError(f"未登记的资产 {asset_id}")
    return guard_path(row.path.iloc[0])


def path_of(key: str) -> Path:
    """key like 'shared.analysis_table' or 'registry.modis_aqua' or 'external.eb_landsat_raw_dir'."""
    sec, name = key.split(".", 1)
    if sec == "quarantine":
        raise QuarantinedError(f"禁止访问 {key}：{_BLOCKED_REASON}")
    raw = PATHS[sec][name]
    p = Path(raw)
    return guard_path(p if p.is_absolute() else REBUILD / p)


def forbidden_for(table: str) -> dict[str, str]:
    return {**FORBIDDEN_GLOBAL, **FORBIDDEN_BY_TABLE.get(table, {})}


def _check(table: str, columns) -> None:
    bad = forbidden_for(table)
    for c in columns or []:
        if c in bad:
            raise ForbiddenColumnError(f"列 '{c}' 禁止读取（表 {table}）：{bad[c]}")


def read_table(key: str, columns: list[str] | None = None, table: str | None = None, **kw) -> pd.DataFrame:
    """Read a parquet through the registry; forbidden columns raise when requested and are dropped otherwise."""
    table = table or key.split(".", 1)[1]
    _check(table, columns)
    p = path_of(key)
    if p.suffix.lower() == ".csv":
        bad = forbidden_for(table)
        return pd.read_csv(p, usecols=(lambda c: c not in bad) if columns is None else columns, **kw)
    if columns is None:
        import pyarrow.parquet as pq
        names = pq.read_schema(p).names
        columns = [c for c in names if c not in forbidden_for(table)]
    return pd.read_parquet(p, columns=columns, **kw)


def read_unrestricted(key: str, columns: list[str] | None, reason: str, **kw) -> pd.DataFrame:
    """Explicit bypass of the forbidden list. `reason` is mandatory and is written to the run log by the caller."""
    if not reason or len(reason.strip()) < 10:
        raise ValueError("read_unrestricted 需要写明理由")
    return pd.read_parquet(path_of(key), columns=columns, **kw)  # path_of() refuses quarantined keys and paths (no bypass, D-37)


# ----------------------------------------------------------------------------- analysis table
ANALYSIS_TABLE_ROWS = 58202
FEATURES28 = ["elevation_mean", "elevation_min", "elevation_max", "slope_mean", "slope_sd",
              "tree_share", "vegetation_share", "water_share", "blue_green_share",
              "built_cover_share", "built_surface_share", "bare_share", "building_height_mean", "building_height_sd",
              "building_volume_density", "building_height_all_cells_mean",
              "lcz_built_type", "lcz_mode", "lcz_large_lowrise_share", "lcz_natural_share", "lcz_compact_high_share",
              "lcz_compact_mid_share", "lcz_open_high_share", "lcz_purity",
              "nightlight_average_masked_mean_mean_2018_2022", "nightlight_minimum_mean_mean_2018_2022",
              "nightlight_median_mean_mean_2018_2022", "nightlight_cvg_mean_mean_2018_2022"]  # order = Step1 features28
NOT_PREDICTORS = ["population_total", "pop_65plus", "pop_0_5"]  # downstream demand / weighting only


ANALYSIS_TABLE_KEYS = {"r1": "shared.analysis_table", "r2": "shared.analysis_table_r2"}


def load_analysis_table(columns: list[str] | None = None, version: str = "r2") -> pd.DataFrame:
    """The only entry point for grid-level analysis data (D-10). From S02 on the main table is r2 (D-16, D-17);
    r1 is kept unchanged and can be read with version="r1" (S01 reproduction)."""
    df = read_table(ANALYSIS_TABLE_KEYS[version], columns, table=f"analysis_table_{version}")
    assert len(df) == ANALYSIS_TABLE_ROWS, f"analysis table rows {len(df)} != {ANALYSIS_TABLE_ROWS}"
    return df


# Target variables (S02-A, D-16): from S02 on, every analysis takes its target column through target().
TARGETS = {
    "day": "dayheat_q2_c",            # main result: Q2 DayHeat, NaN where < 20 valid days (D-16)
    "night": "nightheat_q2_c",        # main result: Q2 NightHeat, NaN where < 20 valid days (D-16)
    "cmp": "cmpfreq_q2_frac",         # Q2-P20 CmpFreq (fraction), NaN where n_pairs_q2 < 20
    "day_current": "dayheat_c",       # sensitivity: current version (no native QA-bit screen)
    "night_current": "nightheat_c",   # sensitivity: current version (no native QA-bit screen)
}
SUPPORT_FLAGS = {"day": "day_support_flag", "night": "night_support_flag", "cmp": "p20_flag"}


def target(name: str) -> str:
    """Column name of a target in the analysis table r2: target("day"), target("night"), target("cmp"),
    target("day_current"), target("night_current")."""
    if name not in TARGETS:
        raise KeyError(f"未知目标 '{name}'，可选：{sorted(TARGETS)}")
    return TARGETS[name]


def load_target(name: str, version: str = "r2") -> pd.DataFrame:
    """grid_id + the target column (convenience wrapper around target())."""
    return load_analysis_table(["grid_id", target(name)], version=version)


def load_dw_probabilities(columns: list[str] | None = None) -> pd.DataFrame:
    """Dynamic World grid-year class probabilities with the 41,522 missing rows restored to NaN (in memory only).

    Dw* are grid means of per-pixel May–Sep median class probabilities, NOT area fractions (Phase0 C6).
    DwGreen / DwGreenBroad were set to 0 by the GEE `safe_number` fallback when the classes were missing.
    """
    df = read_table("registry.dw_landcover", columns, table="dw_landcover")
    if "DwTrees" in df.columns:
        miss = df["DwTrees"].isna()
        for c in ["DwGreen", "DwGreenBroad", "D_DwGreen"]:
            if c in df.columns:
                df.loc[miss, c] = np.nan
        if "D_DwGreen" in df.columns:  # recompute the year-on-year change after restoring NaN
            df = df.sort_values(["grid_id", "year"])
            df["D_DwGreen"] = df.groupby("grid_id")["DwGreen"].diff()
    return df


# ----------------------------------------------------------------------------- logging / hashing
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


_STAGE = {"name": "s01"}


def set_stage(stage: str) -> None:
    """Select which step's results folder and run log are used (default s01, so S01 scripts stay reproducible)."""
    assert f"{stage}_results" in PATHS["outputs"], stage
    _STAGE["name"] = stage


def log_run(step: str, script: str, start: float, end: float, note: str = "", inputs: list[str] | None = None) -> None:
    log = REBUILD / PATHS["outputs"][f"{_STAGE['name']}_log"]
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["step", "script", "start", "end", "seconds", "seed", "inputs", "note"])
        w.writerow([step, script, datetime.fromtimestamp(start).strftime("%Y-%m-%d %H:%M:%S"),
                    datetime.fromtimestamp(end).strftime("%Y-%m-%d %H:%M:%S"), round(end - start, 1), SEED,
                    "; ".join(inputs or []), note])


def results_dir() -> Path:
    return REBUILD / PATHS["outputs"][f"{_STAGE['name']}_results"]


# ----------------------------------------------------------------------------- model (copied from Step1 / 06.make_model)
def make_hgb(features: list[str]):
    """Copy of 12_reviewer_defense/06.make_model('hist_gradient_boosting'): median impute + HGB(400, 0.04, l2 0.05)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), features)], remainder="drop")
    return Pipeline([("preprocess", pre), ("model", HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04,
                                                                                 l2_regularization=0.05, random_state=SEED))])


def make_rf(features: list[str]):
    """Copy of 06.make_model('random_forest'): median impute + RF(400 trees, min_samples_leaf 10, n_jobs -1)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), features)], remainder="drop")
    return Pipeline([("preprocess", pre), ("model", RandomForestRegressor(n_estimators=400, min_samples_leaf=10,
                                                                         random_state=SEED, n_jobs=-1))])


def block_cv(df: pd.DataFrame, target: str, features: list[str], fold_col: str = "fold_20km") -> pd.DataFrame:
    """Block CV with the Step1 convention: train on labelled rows outside the fold, predict the fold. Returns OOF."""
    lab = df.dropna(subset=[target])
    out = []
    for k in sorted(df[fold_col].dropna().unique()):
        tr = lab[lab[fold_col] != k]
        te = df[(df[fold_col] == k)]
        m = make_hgb(features).fit(tr[features], tr[target])
        out.append(pd.DataFrame({"grid_id": te.grid_id.values, "fold": k, "y": te[target].values, "pred": m.predict(te[features])}))
    return pd.concat(out, ignore_index=True)


def metrics(y, p) -> dict:
    y = np.asarray(y, float); p = np.asarray(p, float)
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    r = y - p
    return {"R2": float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()), "MAE": float(np.abs(r).mean()),
            "RMSE": float(np.sqrt((r ** 2).mean())), "N": int(len(y))}
