"""R1 Step 1 formal reanalysis: shared paths, data, model factory, CV engine, checkpoints, run log.

Rules (task book R1_Step1 + 补充答复):
* never write into frozen folders; outputs go to 3_Anaylysis_Results/revision_r1/01_reanalysis/
* seed 20260719 everywhere
* HGB / RF factory = 12_reviewer_defense/06.make_model (HGB max_iter=400, lr=0.04, l2=0.05; RF 400 trees, leaf 10)
* main predictor set = 34 frozen predictors minus the 6 city-constant ERA5 variables (28)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
from repo_config import V1_PACKAGE_ROOT  # S07: V1 package root from config/paths.yaml
PACKAGE = V1_PACKAGE_ROOT  # S07
ROOT = PACKAGE.parent
CODES = PACKAGE / "1_Analysis_Codes"
RESULTS = PACKAGE / "3_Anaylysis_Results"
OUT = RESULTS / "revision_r1" / "01_reanalysis"
CKPT = OUT / "checkpoints"
FIG = OUT / "figures"
TABLES = OUT / "tables_for_manuscript"
DIAG = RESULTS / "revision_r1" / "00_diagnostics"

MODEL_DATA = RESULTS / "models_and_domain" / "model_data_mechanism_2018_2022.parquet"
FROZEN_FOLDS = RESULTS / "models_and_domain" / "spatial_cv_folds.parquet"
CMP_POOLED = RESULTS / "compfreq_final_rescue_redefinition" / "03_spatial_pooled_2018_2022_compfreq.parquet"
OSM_GRID = PACKAGE / "0_Raw_Data" / "OSM_Land_Constraints" / "osm_grid_constraints.parquet"
GRID_GPKG = PACKAGE / "0_Raw_Data" / "Boundary_Grid" / "gba_grid_1km.gpkg"
INPUT_FILES = [MODEL_DATA, FROZEN_FOLDS, CMP_POOLED, OSM_GRID, GRID_GPKG]

SEED = 20260719
OUTCOMES = ["DayHeat", "NightHeat", "CmpFreq"]
TARGETS = {
    "DayHeat": "day_surface_heat_anomaly_2018_2022",
    "NightHeat": "night_surface_heat_anomaly_2018_2022",
    "CmpFreq": "compound_hot_frequency_2018_2022",
}
ALGOS = ["hist_gradient_boosting", "random_forest"]
ALGO_SHORT = {"hist_gradient_boosting": "HGB", "random_forest": "RF"}
# Final-manuscript algorithms (used only where the task book says so: correlogram residuals)
MANUSCRIPT_ALGORITHM = {"DayHeat": "hist_gradient_boosting", "NightHeat": "random_forest", "CmpFreq": "hist_gradient_boosting"}

CLIMATE = ["air_temp_mean_mean_2018_2022", "relative_humidity_mean_mean_2018_2022", "wind_speed_mean_mean_2018_2022",
           "solar_radiation_mean_mean_2018_2022", "precipitation_sum_mm_mean_2018_2022", "dewpoint_temp_mean_mean_2018_2022"]
GROUPS = {
    "terrain": ["elevation_mean", "elevation_min", "elevation_max", "slope_mean", "slope_sd"],
    "blue_green": ["tree_share", "vegetation_share", "water_share", "blue_green_share"],
    "built_morphology": ["built_cover_share", "built_surface_share", "bare_share", "building_height_mean",
                         "building_height_sd", "building_volume_density", "building_height_all_cells_mean"],
    "lcz": ["lcz_built_type", "lcz_mode", "lcz_large_lowrise_share", "lcz_natural_share", "lcz_compact_high_share",
            "lcz_compact_mid_share", "lcz_open_high_share", "lcz_purity"],
    "nightlight": ["nightlight_average_masked_mean_mean_2018_2022", "nightlight_minimum_mean_mean_2018_2022",
                   "nightlight_median_mean_mean_2018_2022", "nightlight_cvg_mean_mean_2018_2022"],
}
WORLDCOVER = ["tree_share", "shrub_share", "grass_share", "cropland_share", "built_cover_share", "bare_share",
              "water_share", "herbaceous_wetland_share", "mangrove_share", "moss_lichen_share"]

for p in [Path(__file__).resolve().parent]:  # S07: all V1 helper modules are in src/00_common
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def ensure_dirs() -> None:
    for p in [OUT, CKPT, FIG, TABLES]:
        p.mkdir(parents=True, exist_ok=True)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_DEPLOY = None


def deploy_module():
    """12_reviewer_defense/06 (model factory). Output paths redirected so nothing can be written to frozen folders."""
    global _DEPLOY
    if _DEPLOY is None:
        mod = load_module("r1s1_deploy06", Path(__file__).resolve().parent / "06_recalculate_cityhold_appdomain_deploy.py")
        for attr in ["ANALYSIS_OUT", "REPORT_FIG", "REPORT_TAB"]:
            setattr(mod, attr, CKPT / "deploy06_redirect")
        _DEPLOY = mod
    return _DEPLOY


def make_model(algo: str, features: list[str]):
    return deploy_module().make_model(algo, features)


def scenario_module():
    mod = load_module("r1s1_scenario04", Path(__file__).resolve().parent / "04_exact_matched_crossfitted_scenarios.py")
    mod.OUT = CKPT / "scenario04_redirect"
    mod.REPORT_TABLES = CKPT / "scenario04_redirect"
    mod.MANUAL_DATA = CKPT / "scenario04_redirect"
    return mod


# ----------------------------------------------------------------------------- data
def features34(data: pd.DataFrame) -> list[str]:
    from reviewer_defense_utils import parsimonious_features
    f = parsimonious_features(data)
    assert len(f) == 34
    return f


def features28(data: pd.DataFrame) -> list[str]:
    f = [c for c in features34(data) if c not in CLIMATE]
    assert len(f) == 28 and sorted(f) == sorted(sum(GROUPS.values(), []))
    return f


_FRAME = None


def load_frame() -> pd.DataFrame:
    """Model table (58,202 rows, frozen row order), Q2-P20 CmpFreq target, EPSG:6933 centres, OSM share."""
    global _FRAME
    if _FRAME is None:
        import closure_common
        data, _ = closure_common.model_frame()  # same row order as Step0 D5
        centres = scenario_module().projected_grid_centres(GRID_GPKG)
        data = data.merge(centres, on="grid_id", how="left", validate="one_to_one")
        osm = pd.read_parquet(OSM_GRID).drop_duplicates("grid_id")[["grid_id", "osm_realistic_convertible_share"]]
        data = data.merge(osm, on="grid_id", how="left", validate="one_to_one")
        assert len(data) == 58202 and data.grid_id.is_unique and data[["x_6933", "y_6933"]].notna().all().all()
        data["P20Supported"] = data["valid_paired_observations"].ge(20).fillna(False)
        _FRAME = data
    return _FRAME.copy()


# ----------------------------------------------------------------------------- metrics / io
def metrics(y, p) -> dict:
    y = np.asarray(y, float); p = np.asarray(p, float)
    res = y - p
    sst = float(np.sum((y - y.mean()) ** 2))
    return {"R2": float(1 - np.sum(res ** 2) / sst) if sst > 0 else np.nan, "MAE": float(np.mean(np.abs(res))),
            "RMSE": float(np.sqrt(np.mean(res ** 2))), "N": int(len(y))}


def unit_scale(outcome: str) -> float:
    """CmpFreq errors reported in percentage points (fraction x 100)."""
    return 100.0 if outcome == "CmpFreq" else 1.0


def save(frame: pd.DataFrame, name: str, folder: Path | None = None) -> Path:
    folder = folder or OUT
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    return path


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as s:
        for chunk in iter(lambda: s.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_HASHES = None


def input_hashes() -> str:
    global _HASHES
    if _HASHES is None:
        cache = CKPT / "input_hashes.json"
        if cache.exists():
            _HASHES = json.loads(cache.read_text(encoding="utf-8"))
        else:
            _HASHES = {p.relative_to(PACKAGE).as_posix(): sha256(p) for p in INPUT_FILES}
            write_json(_HASHES, cache)
    return "; ".join(f"{k}={v[:16]}" for k, v in _HASHES.items())


def log_run(script: str, start: float, end: float, note: str = "", extra_inputs: list[Path] | None = None) -> None:
    path = OUT / "run_log.csv"
    hashes = input_hashes()
    if extra_inputs:
        hashes += "; " + "; ".join(f"{Path(p).relative_to(PACKAGE).as_posix()}={sha256(p)[:16]}" for p in extra_inputs)
    row = pd.DataFrame([{"script": script, "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start)),
                         "end": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end)),
                         "seconds": round(end - start, 1), "seed": SEED, "input_sha256_prefix16": hashes, "note": note}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")


def log_timing(step: str, seconds: float, note: str = "") -> None:
    path = OUT / "timing_log.csv"
    row = pd.DataFrame([{"step": step, "seconds": round(seconds, 1), "note": note,
                         "logged_at": time.strftime("%Y-%m-%d %H:%M:%S")}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")


# ----------------------------------------------------------------------------- folds
def block_ids(data: pd.DataFrame, km: int) -> pd.Series:
    size = km * 1000.0
    return (np.floor(data["x_6933"] / size).astype(int).astype(str) + "_" +
            np.floor(data["y_6933"] / size).astype(int).astype(str))


def assign_block_folds(grid_block: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """grid_block: columns grid_id, city_code, block_id. Each block owned by the majority city of its grids;
    within each owner city, blocks are shuffled and dealt round-robin to folds (stratified by city).
    Cities with < n_folds blocks get their blocks in distinct folds (random start)."""
    owner = (grid_block.groupby(["block_id", "city_code"]).size().rename("n").reset_index()
             .sort_values(["block_id", "n", "city_code"], ascending=[True, False, True])
             .drop_duplicates("block_id").set_index("block_id")["city_code"])
    rng = np.random.default_rng(seed)
    fold_of = {}
    for city in sorted(owner.unique()):
        blocks = np.array(sorted(owner.index[owner == city]))
        rng.shuffle(blocks)
        start = int(rng.integers(0, n_folds))
        for i, b in enumerate(blocks):
            fold_of[b] = (start + i) % n_folds
    return grid_block["block_id"].map(fold_of).astype(int), owner


# ----------------------------------------------------------------------------- CV engine
def cv_oof(data: pd.DataFrame, outcome: str, features: list[str], algo: str, scheme: str, fold_col: str | None,
           tag: str, predict_all: bool = True) -> pd.DataFrame:
    """OOF predictions with fold-level checkpoints at CKPT/cv/<tag>/<outcome>_<algo>/fold_<k>.parquet.

    scheme 'random': KFold(5, shuffle, SEED) on rows with non-missing target (identical to Step0 D5).
    scheme 'fold'  : folds from data[fold_col]; training rows = non-missing target outside fold; prediction on
                     every row in the fold (also rows without target when predict_all) so a full surface exists.
    scheme 'loco'  : leave one city out (fold = city_code).
    Returns columns grid_id, city_code, fold, y, pred.
    """
    target = TARGETS[outcome]
    folder = CKPT / "cv" / tag / f"{outcome}_{ALGO_SHORT[algo]}"
    folder.mkdir(parents=True, exist_ok=True)
    labelled = data.dropna(subset=[target]).reset_index(drop=True)
    if scheme == "random":
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
        splits = [(i, labelled.index[tr], labelled.index[te]) for i, (tr, te) in enumerate(kf.split(np.arange(len(labelled))))]
        frame = labelled
    else:
        key = "city_code" if scheme == "loco" else fold_col
        frame = data.reset_index(drop=True) if predict_all else labelled
        splits = []
        for k in sorted(frame[key].dropna().unique()):
            splits.append((k, None, frame.index[frame[key] == k]))
    parts = []
    for k, tr_idx, te_idx in splits:
        path = folder / f"fold_{k}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path)); continue
        t = time.time()
        if scheme == "random":
            train = labelled.loc[tr_idx]
        else:
            key = "city_code" if scheme == "loco" else fold_col
            train = labelled[labelled[key] != k]
        test = frame.loc[te_idx]
        model = make_model(algo, features)
        model.fit(train[features], train[target])
        out = pd.DataFrame({"grid_id": test["grid_id"].to_numpy(), "city_code": test["city_code"].to_numpy(),
                            "fold": str(k), "y": test[target].to_numpy(), "pred": model.predict(test[features])})
        out.to_parquet(path, index=False)
        sec = time.time() - t
        log_timing(f"{tag} {outcome} {ALGO_SHORT[algo]} fold {k}", sec, f"{len(features)} predictors, ntrain={len(train)}")
        print(f"  [{tag}] {outcome} {ALGO_SHORT[algo]} fold {k}: {sec:.0f}s", flush=True)
        parts.append(out)
    oof = pd.concat(parts, ignore_index=True)
    assert oof.grid_id.is_unique
    return oof


def summarize_oof(oof: pd.DataFrame, outcome: str) -> dict:
    s = unit_scale(outcome)
    d = oof.dropna(subset=["y"])
    m = metrics(d.y, d.pred)
    fm = [metrics(g.y, g.pred) for _, g in d.groupby("fold") if len(g) > 1]
    return {"R2": m["R2"], "MAE": m["MAE"] * s, "RMSE": m["RMSE"] * s, "N": m["N"],
            "FoldR2_min": min(x["R2"] for x in fm), "FoldR2_max": max(x["R2"] for x in fm),
            "FoldMAE_min": min(x["MAE"] for x in fm) * s, "FoldMAE_max": max(x["MAE"] for x in fm) * s,
            "FoldRMSE_min": min(x["RMSE"] for x in fm) * s, "FoldRMSE_max": max(x["RMSE"] for x in fm) * s}


# ----------------------------------------------------------------------------- applicability domain model
class DomainModel:
    def __init__(self, imputer, scaler, pca, x_train, ref_sorted, p95, p99):
        self.imputer, self.scaler, self.pca = imputer, scaler, pca
        self.x_train, self.ref_sorted, self.p95, self.p99 = x_train, ref_sorted, p95, p99
        self._nn = None

    def transform(self, X):
        return self.pca.transform(self.scaler.transform(self.imputer.transform(X)))

    def score(self, X):
        from sklearn.neighbors import NearestNeighbors
        if self._nn is None:
            self._nn = NearestNeighbors(n_neighbors=1).fit(self.x_train)
        dist = self._nn.kneighbors(self.transform(X), return_distance=True)[0].ravel()
        pct = np.searchsorted(self.ref_sorted, dist, side="right") / len(self.ref_sorted) * 100.0
        cls = np.where(dist <= self.p95, "Core", np.where(dist <= self.p99, "Edge", "Out"))
        return dist, pct, cls
