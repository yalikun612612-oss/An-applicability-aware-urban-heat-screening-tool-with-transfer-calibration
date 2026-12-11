from __future__ import annotations

import hashlib
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # S07: V1 00_utils modules in src/00_common

from data_helpers import read_table, write_table
from model_helpers import TARGETS, assert_no_redline_features, feature_columns, regression_metrics
from paths import project_path


RANDOM_STATE = 20260719


def load_model_data():
    df = read_table(project_path("3_Anaylysis_Results", "models_and_domain", "model_data_mechanism_2018_2022.parquet"))
    return df.loc[:, ~df.columns.duplicated()].copy()


def load_priority_data():
    df = read_table(project_path("3_Anaylysis_Results", "cooling_priority", "cooling_priority_zones.parquet"))
    return df.loc[:, ~df.columns.duplicated()].copy()


def stable_fold(value: str, n: int = 5) -> int:
    return int(hashlib.md5(str(value).encode("utf-8")).hexdigest(), 16) % n


def ensure_spatial_folds(df):
    if "spatial_fold" in df.columns:
        return df
    folds_path = project_path("3_Anaylysis_Results", "models_and_domain", "spatial_cv_folds.parquet")
    if folds_path.exists():
        folds = read_table(folds_path).loc[:, ~read_table(folds_path).columns.duplicated()]
        folds = folds.drop_duplicates(subset=["grid_id"])
        return df.merge(folds[["grid_id", "spatial_fold"]], on="grid_id", how="left", validate="many_to_one")
    out = df.copy()
    out["spatial_fold"] = out["grid_id"].map(stable_fold)
    return out


def available_features(df, candidates):
    return [c for c in candidates if c in df.columns]


def full_features(df):
    features = feature_columns(df)
    assert_no_redline_features(features)
    return features


def feature_groups(df):
    groups = {
        "climate": available_features(
            df,
            [
                "air_temp_mean_mean_2018_2022",
                "relative_humidity_mean_mean_2018_2022",
                "wind_speed_mean_mean_2018_2022",
                "solar_radiation_mean_mean_2018_2022",
                "precipitation_sum_mm_mean_2018_2022",
                "dewpoint_temp_mean_mean_2018_2022",
            ],
        ),
        "topography": available_features(df, ["elevation_mean", "elevation_min", "elevation_max", "slope_mean", "slope_sd"]),
        "green_blue": available_features(
            df,
            [
                "tree_share",
                "vegetation_share",
                "water_share",
                "blue_green_share",
                "ndvi_mean_2018_2022",
                "evi_mean_2018_2022",
            ],
        ),
        "built_morphology": available_features(
            df,
            [
                "built_cover_share",
                "built_surface_share",
                "bare_share",
                "building_height_mean",
                "building_height_sd",
                "building_volume_density",
                "building_height_all_cells_mean",
            ],
        ),
        "lcz": available_features(
            df,
            [
                "lcz_built_type",
                "lcz_mode",
                "lcz_large_lowrise_share",
                "lcz_natural_share",
                "lcz_compact_high_share",
                "lcz_compact_mid_share",
                "lcz_open_high_share",
                "lcz_purity",
            ],
        ),
        "nightlight": available_features(
            df,
            [
                "nightlight_average_masked_mean_mean_2018_2022",
                "nightlight_minimum_mean_mean_2018_2022",
                "nightlight_median_mean_mean_2018_2022",
                "nightlight_cvg_mean_mean_2018_2022",
            ],
        ),
    }
    return {k: v for k, v in groups.items() if v}


def parsimonious_features(df):
    groups = feature_groups(df)
    ordered = []
    for key in ["climate", "topography", "green_blue", "built_morphology", "lcz", "nightlight"]:
        ordered.extend(groups.get(key, []))
    features = list(dict.fromkeys(ordered))
    assert_no_redline_features(features)
    return features


def block_feature_sets(df):
    groups = feature_groups(df)
    specs = [
        ("B1_climate_topography", ["climate", "topography"]),
        ("B2_plus_green_blue", ["climate", "topography", "green_blue"]),
        ("B3_plus_built_morphology", ["climate", "topography", "green_blue", "built_morphology"]),
        ("B4_plus_lcz", ["climate", "topography", "green_blue", "built_morphology", "lcz"]),
        ("B5_plus_nightlight", ["climate", "topography", "green_blue", "built_morphology", "lcz", "nightlight"]),
    ]
    out = []
    for name, keys in specs:
        features = []
        for key in keys:
            features.extend(groups.get(key, []))
        features = list(dict.fromkeys(features))
        assert_no_redline_features(features)
        out.append((name, features))
    return out


def group_for_feature(feature: str) -> str:
    for group, features in feature_groups_from_names().items():
        if feature in features or any(token in feature.lower() for token in features):
            return group
    return "other"


def feature_groups_from_names():
    return {
        "climate": ["air_temp", "humidity", "wind", "solar", "precipitation", "dewpoint"],
        "topography": ["elevation", "slope"],
        "green_blue": ["tree", "vegetation", "water", "blue_green", "ndvi", "evi", "grass", "mangrove", "shrub"],
        "built_morphology": ["built", "building", "bare", "impervious"],
        "lcz": ["lcz"],
        "nightlight": ["nightlight"],
        "city_label": ["city_code"],
    }


def make_preprocessor(numeric_features, categorical_features=()):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    transformers = []
    if numeric_features:
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_features))
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", encoder),
                    ]
                ),
                list(categorical_features),
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_hgb_pipeline(numeric_features, categorical_features=(), max_iter: int = 260):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            ("preprocess", make_preprocessor(numeric_features, categorical_features)),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=max_iter,
                    learning_rate=0.045,
                    l2_regularization=0.05,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_deploy_pipeline(model_name: str, numeric_features, categorical_features=(), max_iter: int = 260):
    if model_name == "hist_gradient_boosting":
        return make_hgb_pipeline(numeric_features, categorical_features, max_iter=max_iter)
    if model_name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.pipeline import Pipeline

        return Pipeline(
            [
                ("preprocess", make_preprocessor(numeric_features, categorical_features)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=400,
                        min_samples_leaf=10,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    raise ValueError(model_name)


def cv_metrics(df, target, numeric_features, categorical_features=(), validation="spatial_5fold", max_iter: int = 260, model_name: str = "hist_gradient_boosting"):
    import numpy as np
    from sklearn.model_selection import KFold

    needed = list(dict.fromkeys(list(numeric_features) + list(categorical_features) + [target, "grid_id", "city_code", "spatial_fold"]))
    needed = [c for c in needed if c in df.columns]
    d = df[needed].dropna(subset=[target]).copy()
    preds, truth = [], []
    if validation == "spatial_5fold":
        if "spatial_fold" not in d.columns:
            d["spatial_fold"] = d["grid_id"].map(stable_fold)
        splits = [(d["spatial_fold"] != fold, d["spatial_fold"] == fold, fold) for fold in sorted(d["spatial_fold"].dropna().astype(int).unique())]
    elif validation == "random_5fold":
        kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        idx = np.arange(len(d))
        splits = []
        for i, (train_idx, test_idx) in enumerate(kf.split(idx)):
            train_mask = np.zeros(len(d), dtype=bool)
            test_mask = np.zeros(len(d), dtype=bool)
            train_mask[train_idx] = True
            test_mask[test_idx] = True
            splits.append((train_mask, test_mask, i))
    else:
        raise ValueError(validation)
    for train_mask, test_mask, _fold in splits:
        train, test = d.loc[train_mask], d.loc[test_mask]
        model = make_deploy_pipeline(model_name, numeric_features, categorical_features, max_iter=max_iter)
        model.fit(train[list(numeric_features) + list(categorical_features)], train[target])
        preds.extend(model.predict(test[list(numeric_features) + list(categorical_features)]))
        truth.extend(test[target].to_numpy())
    return {**regression_metrics(truth, preds), "n": len(d)}


def loco_metrics(df, target, numeric_features, categorical_features=(), max_iter: int = 220):
    rows = []
    needed = list(dict.fromkeys(list(numeric_features) + list(categorical_features) + [target, "city_code"]))
    d = df[[c for c in needed if c in df.columns]].dropna(subset=[target]).copy()
    for city in sorted(d["city_code"].dropna().unique()):
        train = d[d["city_code"] != city]
        test = d[d["city_code"] == city]
        model = make_hgb_pipeline(numeric_features, categorical_features, max_iter=max_iter)
        model.fit(train[list(numeric_features) + list(categorical_features)], train[target])
        pred = model.predict(test[list(numeric_features) + list(categorical_features)])
        rows.append({"target": target, "left_out_city": city, **regression_metrics(test[target], pred), "n_test": len(test)})
    return rows


def fit_final_model(df, target, numeric_features, categorical_features=(), max_iter: int = 320, model_name: str = "hist_gradient_boosting"):
    d = df[list(numeric_features) + list(categorical_features) + [target]].dropna(subset=[target]).copy()
    model = make_deploy_pipeline(model_name, numeric_features, categorical_features, max_iter=max_iter)
    model.fit(d[list(numeric_features) + list(categorical_features)], d[target])
    return model


def save_pickle(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f)
    return path


def load_best_model(target: str):
    raise RuntimeError(
        "Legacy pickle model loading is disabled. Use the canonical DeployModel "
        "recalculation scripts, which train from the organized parquet inputs."
    )


def write_png_pdf(fig, path_png: Path):
    path_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_png.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path_png.with_suffix(".svg"), bbox_inches="tight")


def table_or_csv(df, xlsx_path: Path):
    return write_table(df, xlsx_path)
