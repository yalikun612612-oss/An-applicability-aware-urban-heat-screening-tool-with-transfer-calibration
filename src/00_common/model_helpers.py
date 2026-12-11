from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from paths import project_path
from quality_rules import FORBIDDEN_HEAT_MODEL_FEATURES


TARGETS = [
    "day_surface_heat_anomaly_2018_2022",
    "night_surface_heat_anomaly_2018_2022",
    "compound_hot_frequency_2018_2022",
]


def feature_columns(df: pd.DataFrame) -> list[str]:
    blocked_prefixes = ("day_", "night_", "compound_", "max_consecutive_", "valid_")
    blocked_exact = set(TARGETS) | FORBIDDEN_HEAT_MODEL_FEATURES | {
        "grid_id",
        "city_name",
        "city_code",
        "geometry",
        "spatial_fold",
        "year",
        "worldpop_year",
        "grid_area_m2_worldpop",
        "age_total_population",
        "population_slope_2000_2020",
    }
    cols = []
    for c in df.columns:
        if c in blocked_exact or c.startswith(blocked_prefixes):
            continue
        c_lower = c.lower()
        if any(
            x in c_lower
            for x in [
                "population",
                "worldpop",
                "elderly",
                "children",
                "sensitive",
                "demand",
                "service",
                "mismatch",
                "age_total",
            ]
        ):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().mean() >= 0.70:
            cols.append(c)
    if not cols:
        raise ValueError("No eligible numeric model features found after applying red-line exclusions.")
    return cols


def regression_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import numpy as np

    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def assert_no_redline_features(features: list[str]) -> None:
    terms = ["population", "worldpop", "elderly", "children", "sensitive", "demand", "service", "mismatch", "age_total"]
    bad = [
        c for c in features
        if any(term in c.lower() for term in terms)
        or c in {"year", "worldpop_year", "grid_area_m2_worldpop"}
    ]
    if bad:
        raise SystemExit("Forbidden heat-model features detected: " + ", ".join(bad))


def save_feature_manifest(features: list[str], path: Path | None = None) -> Path:
    path = path or project_path("outputs", "tables", "model_feature_manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"features": features}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
