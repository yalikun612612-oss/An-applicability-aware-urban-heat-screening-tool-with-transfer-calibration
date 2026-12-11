from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from repo_config import V1_PACKAGE_ROOT  # S07: V1 package root from config/paths.yaml
PACKAGE = V1_PACKAGE_ROOT  # S07
ROOT = PACKAGE.parent
CODE_DIR = Path(__file__).resolve().parent
RESULT_ROOT = PACKAGE / "3_Anaylysis_Results" / "reviewer_risk_round2"
COMP_ROOT = RESULT_ROOT / "01_compfreq_missingness_qc"
VALID_ROOT = RESULT_ROOT / "02_nested_external_validation"
OSM_ROOT = RESULT_ROOT / "03_osm_feasibility_sensitivity"
AUDIT_ROOT = RESULT_ROOT / "04_crossfit_provenance_audit"
REPORT_ROOT = RESULT_ROOT / "reports"
FIGURE_DATA_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Figures_Data"
FIGURE_CODE_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Codes"
FIGURE_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Manual_Optimized" / "Figures"
TABLE_ROOT = PACKAGE / "6_Orginazed_and_Optimized_Results" / "Optimized_Tables"

MODEL_DATA = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "model_data_mechanism_2018_2022.parquet"
FOLDS = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "spatial_cv_folds.parquet"
SELECTION = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "transferability_appdomain_reanalysis" / "01_DeployModel_Selection.parquet"
DOMAIN = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "transferability_appdomain_reanalysis" / "05_AppDomain_Grid.parquet"
PRIORITY = PACKAGE / "3_Anaylysis_Results" / "cooling_priority" / "cooling_priority_zones.parquet"
OSM_GRID = PACKAGE / "0_Raw_Data" / "OSM_Land_Constraints" / "osm_grid_constraints.parquet"
RAW_TERRA_GLOB = (PACKAGE / "0_Raw_Data" / "MODIS_Terra_LST" / "*.parquet").as_posix()
THRESHOLDS = PACKAGE / "3_Anaylysis_Results" / "heat_exposure" / "heat_thresholds_city_doy.parquet"
GRID_YEAR_BASELINE = PACKAGE / "3_Anaylysis_Results" / "heat_exposure" / "grid_year_heat_2013_2024.parquet"
SCENARIO_GRID = PACKAGE / "3_Anaylysis_Results" / "scenarios" / "Scenario_CrossFitted_Grid_Benefits.parquet"
SCENARIO_SUMMARY = PACKAGE / "3_Anaylysis_Results" / "scenarios" / "Scenario_ExactMatched_Summary.parquet"
SCENARIO_ALLOCATION = PACKAGE / "3_Anaylysis_Results" / "scenarios" / "Scenario_ExactMatched_Allocation.parquet"

TARGETS = {
    "DayHeat": "day_surface_heat_anomaly_2018_2022",
    "NightHeat": "night_surface_heat_anomaly_2018_2022",
    "CmpFreq": "compound_hot_frequency_2018_2022",
}
HEADLINE_R2 = {"DayHeat": 0.895123, "NightHeat": 0.923741, "CmpFreq": 0.837323}
VARIANT_LABELS = {
    "C0": "C0: Fixed 153-day denominator",
    "C1": "C1: Valid-observation denominator",
    "C2": "C2: Mandatory-QA good quality",
    "C3": "C3: Strict quality control",
    "C4": "C4: Strict QC and at least 31 paired days",
    "C5": "C5: Strict QC and at least 46 paired days",
}
OSM_LABELS = {
    "O0": "O0: Baseline",
    "O1": "O1: Conservative",
    "O2": "O2: Permissive",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def model_module():
    return load_module(
        "round2_deploy_model",
        Path(__file__).resolve().parent / "06_recalculate_cityhold_appdomain_deploy.py",
    )


def scenario_module():
    return load_module(
        "round2_exact_scenario",
        Path(__file__).resolve().parent / "04_exact_matched_crossfitted_scenarios.py",
    )


def downstream_module():
    return load_module(
        "round2_downstream",
        PACKAGE / "1_Analysis_Codes" / "12_reviewer_defense" / "07_recalculate_deploy_downstream_results.py",
    )


def load_model_frame() -> pd.DataFrame:
    data = pd.read_parquet(MODEL_DATA).loc[:, lambda d: ~d.columns.duplicated()].copy()
    folds = pd.read_parquet(FOLDS).drop_duplicates("grid_id")
    data = data.drop(columns=["spatial_fold"], errors="ignore").merge(
        folds[["grid_id", "spatial_fold"]], on="grid_id", validate="one_to_one"
    )
    assert len(data) == 58202 and data["grid_id"].is_unique
    assert data["spatial_fold"].notna().all()
    return data


def frozen_features(data: pd.DataFrame) -> list[str]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # S07: V1 helper modules in src/00_common
    from reviewer_defense_utils import parsimonious_features

    features = parsimonious_features(data)
    if len(features) != 34:
        raise ValueError(f"Expected 34 predictors, got {len(features)}")
    return features


def block_features(data: pd.DataFrame) -> list[tuple[str, list[str]]]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # S07: V1 helper modules in src/00_common
    from reviewer_defense_utils import block_feature_sets

    return block_feature_sets(data)


def selected_algorithms() -> dict[str, str]:
    selection = pd.read_parquet(SELECTION)
    selected = selection.loc[selection["Selected"]].set_index("Outcome")["Model"].to_dict()
    expected = {"DayHeat": "hist_gradient_boosting", "NightHeat": "random_forest", "CmpFreq": "random_forest"}
    if selected != expected:
        raise ValueError(f"Frozen DeployModel selection changed: {selected}")
    return selected


def metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "N": int(len(y_true)),
    }


def cv_predict(data: pd.DataFrame, target: str, features: list[str], algorithm: str, checkpoint: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_api = model_module()
    predictions = []
    done = set()
    if checkpoint is not None and checkpoint.exists():
        cached = pd.read_parquet(checkpoint)
        predictions = [cached]
        done = set(cached["spatial_fold"].astype(int).unique())
    for fold in sorted(data["spatial_fold"].astype(int).unique()):
        if fold in done:
            continue
        train = data[data["spatial_fold"].astype(int) != fold].dropna(subset=[target])
        test = data[data["spatial_fold"].astype(int) == fold].dropna(subset=[target])
        model = model_api.make_model(algorithm, features)
        model.fit(train[features], train[target])
        pred = model.predict(test[features])
        part = test[["grid_id", "city_code", "spatial_fold", target]].copy()
        part["prediction"] = pred
        predictions.append(part)
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(predictions, ignore_index=True).to_parquet(checkpoint, index=False)
    out = pd.concat(predictions, ignore_index=True).drop_duplicates(["grid_id"], keep="last")
    folds = []
    for fold, group in out.groupby("spatial_fold"):
        folds.append({"Fold": int(fold) + 1, **metrics(group[target], group["prediction"])})
    return out, pd.DataFrame(folds)


def ranked_jaccard(a: pd.Series, b: pd.Series, fraction: float) -> float:
    n = max(1, int(np.ceil(len(a) * fraction)))
    ia = set(a.nlargest(n).index)
    ib = set(b.nlargest(n).index)
    union = ia | ib
    return len(ia & ib) / len(union) if union else np.nan


def ensure_dirs() -> None:
    for path in [
        COMP_ROOT, VALID_ROOT, OSM_ROOT, AUDIT_ROOT, REPORT_ROOT,
        FIGURE_DATA_ROOT, FIGURE_CODE_ROOT, TABLE_ROOT,
        FIGURE_ROOT / "PDF", FIGURE_ROOT / "PNG", FIGURE_ROOT / "SVG",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def tex_escape(value: object) -> str:
    text = str(value)
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def write_booktabs_table(frame: pd.DataFrame, path: Path, alignments: list[str], notes: str) -> None:
    if len(alignments) != len(frame.columns):
        raise ValueError("Alignment count does not match table columns")
    lines = [
        r"\begin{tabular}{@{}" + "".join(alignments) + r"@{}}",
        r"\toprule",
        " & ".join(r"\textbf{" + tex_escape(c) + "}" for c in frame.columns) + r" \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(" & ".join(tex_escape(v) for v in row) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{0.35\baselineskip}\noindent\begin{minipage}{\textwidth}\raggedright\scriptsize\textit{Note.} " + notes + r"\end{minipage}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
