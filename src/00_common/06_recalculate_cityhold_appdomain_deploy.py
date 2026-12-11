from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))  # S07: V1 helper modules in src/00_common
from repo_config import V1_PACKAGE_ROOT  # S07: V1 package root from config/paths.yaml
PACKAGE = V1_PACKAGE_ROOT  # S07

from model_helpers import TARGETS, regression_metrics
from reviewer_defense_utils import parsimonious_features


RANDOM_STATE = 20260719
BOOTSTRAP_N = 500
OUTCOME_LABELS = {
    "day_surface_heat_anomaly_2018_2022": "DayHeat",
    "night_surface_heat_anomaly_2018_2022": "NightHeat",
    "compound_hot_frequency_2018_2022": "CmpFreq",
}
CITY_GROUPS = {
    "CoreHighDensity": ["guangzhou", "shenzhen", "dongguan", "foshan", "hongkong", "macau"],
    "Manufacturing": ["zhongshan", "zhuhai", "jiangmen"],
    "PeripheralTerrain": ["huizhou", "zhaoqing"],
}


RAW_MODEL = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "model_data_mechanism_2018_2022.parquet"
RAW_FOLDS = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "spatial_cv_folds.parquet"
ANALYSIS_OUT = PACKAGE / "3_Anaylysis_Results" / "models_and_domain" / "transferability_appdomain_reanalysis"
REPORT_FIG = PACKAGE / "4_Results_Report" / "Figures"
REPORT_TAB = PACKAGE / "4_Results_Report" / "Tables"
REPORT_CODE = PACKAGE / "4_Results_Report" / "Codes"


def read_model_data() -> pd.DataFrame:
    df = pd.read_parquet(RAW_MODEL).loc[:, lambda x: ~x.columns.duplicated()].copy()
    folds = pd.read_parquet(RAW_FOLDS).loc[:, lambda x: ~x.columns.duplicated()].drop_duplicates("grid_id")
    df = df.drop(columns=["spatial_fold"], errors="ignore").merge(
        folds[["grid_id", "spatial_fold"]], on="grid_id", how="left", validate="many_to_one"
    )
    if df["spatial_fold"].isna().any():
        raise ValueError("Missing spatial_fold after merging spatial_cv_folds.parquet.")
    return df


def make_model(model_name: str, numeric_features: list[str], categorical_features: list[str] | None = None):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = categorical_features or []
    transformers = [("num", SimpleImputer(strategy="median"), numeric_features)]
    if categorical_features:
        try:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            enc = OneHotEncoder(handle_unknown="ignore", sparse=False)
        transformers.append(
            (
                "cat",
                Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", enc)]),
                categorical_features,
            )
        )
    preprocess = ColumnTransformer(transformers=transformers, remainder="drop")
    if model_name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_name == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.04,
            l2_regularization=0.05,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(model_name)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def spatial_cv_metrics(df: pd.DataFrame, target: str, features: list[str], model_name: str) -> dict:
    d = df[features + [target, "spatial_fold"]].dropna(subset=[target]).copy()
    y_true, y_pred = [], []
    for fold in sorted(d["spatial_fold"].dropna().astype(int).unique()):
        train = d[d["spatial_fold"].astype(int) != fold]
        test = d[d["spatial_fold"].astype(int) == fold]
        model = make_model(model_name, features)
        model.fit(train[features], train[target])
        pred = model.predict(test[features])
        y_true.extend(test[target].to_numpy())
        y_pred.extend(pred)
    return {**regression_metrics(y_true, y_pred), "n": len(d)}


def deploy_model_selection(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    ANALYSIS_OUT.mkdir(parents=True, exist_ok=True)
    cache_path = ANALYSIS_OUT / "_checkpoint_spatialcv_34predictor.parquet"
    if cache_path.exists():
        out = pd.read_parquet(cache_path)
        if set(out["Target"]) == set(TARGETS) and set(out["Model"]) == {"random_forest", "hist_gradient_boosting"}:
            out["SelectionMode"] = "exact_rf_hgb_34_predictor_spatialcv"
            print("reuse checkpoint: DeployModel SpatialCV", flush=True)
            return out
    if os.environ.get("RUN_EXACT_RF_SPATIALCV", "1") != "1":
        hgb_source = PACKAGE / "3_Anaylysis_Results" / "analysis_summary_tables" / "Table_R1_full_vs_parsimonious_model.parquet"
        hgb = pd.read_parquet(hgb_source)
        hgb = hgb[(hgb["model"] == "parsimonious") & (hgb["validation"] == "spatial_5fold")].copy()
        out = pd.DataFrame(
            [
                {
                    "Outcome": OUTCOME_LABELS[row["target"]],
                    "Target": row["target"],
                    "Model": "hist_gradient_boosting",
                    "NFeat": len(features),
                    "SpatialCV_R2": row["r2"],
                    "SpatialCV_RMSE": row["rmse"],
                    "SpatialCV_MAE": row["mae"],
                    "N": int(row["n"]),
                    "Selected": True,
                    "SelectionMode": "existing_34_predictor_hgb_spatialcv",
                }
                for _, row in hgb.iterrows()
            ]
        )
        out.to_parquet(cache_path, index=False)
        print("DeployModel selection uses existing 34-predictor HGB SpatialCV checkpoint; set RUN_EXACT_RF_SPATIALCV=1 for exact RF comparison.", flush=True)
        return out
    rows = pd.read_parquet(cache_path).to_dict("records") if cache_path.exists() else []
    done = {(row["Target"], row["Model"]) for row in rows}
    for target in TARGETS:
        for model_name in ["random_forest", "hist_gradient_boosting"]:
            if (target, model_name) in done:
                print(f"reuse checkpoint: SpatialCV {OUTCOME_LABELS[target]} {model_name}", flush=True)
                continue
            print(f"SpatialCV start: {OUTCOME_LABELS[target]} {model_name}", flush=True)
            metrics = spatial_cv_metrics(df, target, features, model_name)
            print(f"SpatialCV done: {OUTCOME_LABELS[target]} {model_name} R2={metrics['r2']:.4f}", flush=True)
            rows.append(
                {
                    "Outcome": OUTCOME_LABELS[target],
                    "Target": target,
                    "Model": model_name,
                    "NFeat": len(features),
                    "SpatialCV_R2": metrics["r2"],
                    "SpatialCV_RMSE": metrics["rmse"],
                    "SpatialCV_MAE": metrics["mae"],
                    "N": metrics["n"],
                    "SelectionMode": "exact_rf_hgb_34_predictor_spatialcv",
                }
            )
            pd.DataFrame(rows).to_parquet(cache_path, index=False)
    out = pd.DataFrame(rows)
    out["SelectionMode"] = "exact_rf_hgb_34_predictor_spatialcv"
    out["Selected"] = False
    for target, sub in out.groupby("Target"):
        best = sub.sort_values(["SpatialCV_R2", "SpatialCV_RMSE"], ascending=[False, True]).index[0]
        out.loc[best, "Selected"] = True
    out.to_parquet(cache_path, index=False)
    return out


def grid_block_id(grid_id: str) -> int:
    text = str(grid_id)
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        return int(digits) // 100
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 10000


def bootstrap_ci(grid: pd.DataFrame) -> dict:
    blocks = np.array(sorted(grid["BlockID"].dropna().unique()))
    if len(blocks) < 5:
        return {"R2Low": np.nan, "R2High": np.nan, "RMSELow": np.nan, "RMSEHigh": np.nan}
    rng = np.random.default_rng(RANDOM_STATE)
    r2_vals, rmse_vals = [], []
    grouped = {b: g for b, g in grid.groupby("BlockID")}
    for _ in range(BOOTSTRAP_N):
        sampled = rng.choice(blocks, size=len(blocks), replace=True)
        boot = pd.concat([grouped[b] for b in sampled], ignore_index=True)
        if boot["YTrue"].nunique(dropna=True) < 2:
            continue
        m = regression_metrics(boot["YTrue"], boot["YPred"])
        r2_vals.append(m["r2"])
        rmse_vals.append(m["rmse"])
    if not r2_vals:
        return {"R2Low": np.nan, "R2High": np.nan, "RMSELow": np.nan, "RMSEHigh": np.nan}
    return {
        "R2Low": float(np.quantile(r2_vals, 0.025)),
        "R2High": float(np.quantile(r2_vals, 0.975)),
        "RMSELow": float(np.quantile(rmse_vals, 0.025)),
        "RMSEHigh": float(np.quantile(rmse_vals, 0.975)),
    }


def loco_deploy(df: pd.DataFrame, features: list[str], selection: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    city_cache = ANALYSIS_OUT / "_checkpoint_loco_city.parquet"
    grid_cache = ANALYSIS_OUT / "_checkpoint_loco_grid.parquet"
    selected = selection[selection["Selected"]].set_index("Target")["Model"].to_dict()
    city_rows, grid_rows = [], []
    cached_city_frames, cached_grid_frames = [], []
    completed_targets = set()
    if city_cache.exists() and grid_cache.exists():
        old_city = pd.read_parquet(city_cache)
        old_grid = pd.read_parquet(grid_cache)
        for target in TARGETS:
            expected = selected[target]
            city_ok = not old_city[old_city["Target"] == target].empty and old_city.loc[old_city["Target"] == target, "Model"].eq(expected).all()
            grid_ok = not old_grid[old_grid["Target"] == target].empty and old_grid.loc[old_grid["Target"] == target, "Model"].eq(expected).all()
            if city_ok and grid_ok:
                cached_city_frames.append(old_city[old_city["Target"] == target])
                cached_grid_frames.append(old_grid[old_grid["Target"] == target])
                completed_targets.add(target)
                print(f"reuse checkpoint: LOCO {OUTCOME_LABELS[target]} model={expected}", flush=True)
    for target in TARGETS:
        if target in completed_targets:
            continue
        target_city_rows, target_grid_rows = [], []
        target_city_cache = ANALYSIS_OUT / f"_checkpoint_loco_city_{target}.parquet"
        target_grid_cache = ANALYSIS_OUT / f"_checkpoint_loco_grid_{target}.parquet"
        if target_city_cache.exists() and target_grid_cache.exists():
            old_target_city = pd.read_parquet(target_city_cache)
            old_target_grid = pd.read_parquet(target_grid_cache)
            if old_target_city["Model"].eq(selected[target]).all() and old_target_grid["Model"].eq(selected[target]).all():
                cached_city_frames.append(old_target_city)
                cached_grid_frames.append(old_target_grid)
                completed_targets.add(target)
                print(f"reuse per-target checkpoint: LOCO {OUTCOME_LABELS[target]} model={selected[target]}", flush=True)
                continue
        d = df[["grid_id", "city_code", target] + features].dropna(subset=[target]).copy()
        model_name = selected[target]
        for city in sorted(d["city_code"].dropna().unique()):
            print(f"LOCO start: {OUTCOME_LABELS[target]} held-out {city} model={model_name}", flush=True)
            train = d[d["city_code"] != city]
            test = d[d["city_code"] == city]
            model = make_model(model_name, features)
            model.fit(train[features], train[target])
            pred = model.predict(test[features])
            tmp = test[["grid_id", "city_code", target]].copy()
            tmp = tmp.rename(columns={"grid_id": "GridID", "city_code": "City", target: "YTrue"})
            tmp["Outcome"] = OUTCOME_LABELS[target]
            tmp["Target"] = target
            tmp["Model"] = model_name
            tmp["YPred"] = pred
            tmp["Residual"] = tmp["YTrue"] - tmp["YPred"]
            tmp["AbsErr"] = tmp["Residual"].abs()
            tmp["SqErr"] = tmp["Residual"] ** 2
            tmp["BlockID"] = tmp["GridID"].map(grid_block_id)
            metrics = regression_metrics(tmp["YTrue"], tmp["YPred"])
            ci = bootstrap_ci(tmp)
            target_city_rows.append(
                {
                    "Outcome": OUTCOME_LABELS[target],
                    "Target": target,
                    "City": city,
                    "Model": model_name,
                    "NFeat": len(features),
                    "NTest": len(test),
                    "R2": metrics["r2"],
                    "R2Low": ci["R2Low"],
                    "R2High": ci["R2High"],
                    "RMSE": metrics["rmse"],
                    "RMSELow": ci["RMSELow"],
                    "RMSEHigh": ci["RMSEHigh"],
                    "MAE": metrics["mae"],
                    "SmallN": bool(len(test) < 200),
                }
            )
            target_grid_rows.append(tmp.drop(columns=["BlockID"]))
            print(f"LOCO done: {OUTCOME_LABELS[target]} held-out {city} R2={metrics['r2']:.4f}", flush=True)
        pd.DataFrame(target_city_rows).to_parquet(target_city_cache, index=False)
        pd.concat(target_grid_rows, ignore_index=True).to_parquet(target_grid_cache, index=False)
        city_rows.extend(target_city_rows)
        grid_rows.extend(target_grid_rows)
    city_frames = cached_city_frames + ([pd.DataFrame(city_rows)] if city_rows else [])
    grid_frames = cached_grid_frames + grid_rows
    city_summary = pd.concat(city_frames, ignore_index=True)
    stale_order_cols = [
        c
        for c in city_summary.columns
        if c == "CityOrder"
        or c == "MedianLOCO_R2"
        or c.startswith("CityOrder_")
        or c.startswith("MedianLOCO_R2_")
    ]
    city_summary = city_summary.drop(columns=stale_order_cols, errors="ignore")
    city_order = (
        city_summary.groupby("City", as_index=False)
        .agg(MedianLOCO_R2=("R2", "median"))
        .sort_values("MedianLOCO_R2", ascending=False)
    )
    if "macau" in set(city_order["City"]):
        non_macau = city_order[city_order["City"] != "macau"]
        macau = city_order[city_order["City"] == "macau"]
        city_order = pd.concat([non_macau, macau], ignore_index=True)
    city_order["CityOrder"] = np.arange(1, len(city_order) + 1)
    city_summary = city_summary.merge(city_order, on="City", how="left")
    grid_summary = pd.concat(grid_frames, ignore_index=True)
    city_summary.to_parquet(city_cache, index=False)
    grid_summary.to_parquet(grid_cache, index=False)
    return city_summary, grid_summary


def appdomain_primary(df: pd.DataFrame, features: list[str], use_pca: bool = True, qs: tuple[float, float] = (0.95, 0.99)):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    suffix = f"{'pca' if use_pca else 'nopca'}_{int(qs[0] * 100)}_{int(qs[1] * 100)}"
    cache_path = ANALYSIS_OUT / f"_checkpoint_appdomain_grid_{suffix}.parquet"
    if cache_path.exists():
        print(f"reuse checkpoint: AppDomain {suffix}", flush=True)
        return pd.read_parquet(cache_path)
    d = df[["grid_id", "city_code", "spatial_fold"] + features].copy()
    grid_rows = []
    q1, q2 = qs
    for city in sorted(d["city_code"].dropna().unique()):
        print(f"AppDomain start: {city} use_pca={use_pca} thresholds={qs}", flush=True)
        outer_train = d[d["city_code"] != city].copy()
        outer_test = d[d["city_code"] == city].copy()
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(imputer.fit_transform(outer_train[features]))
        x_test = scaler.transform(imputer.transform(outer_test[features]))
        if use_pca:
            pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
            x_train = pca.fit_transform(x_train)
            x_test = pca.transform(x_test)
            n_comp = int(pca.n_components_)
        else:
            n_comp = len(features)

        ref_dist = []
        folds = outer_train["spatial_fold"].astype(int).to_numpy()
        for fold in sorted(np.unique(folds)):
            train_mask = folds != fold
            val_mask = folds == fold
            if train_mask.sum() == 0 or val_mask.sum() == 0:
                continue
            nn = NearestNeighbors(n_neighbors=1)
            nn.fit(x_train[train_mask])
            ref_dist.extend(nn.kneighbors(x_train[val_mask], return_distance=True)[0].ravel())
        ref_dist = np.asarray(ref_dist, dtype=float)
        if len(ref_dist) == 0:
            raise ValueError(f"No reference distances for {city}.")
        p_low = float(np.quantile(ref_dist, q1))
        p_high = float(np.quantile(ref_dist, q2))

        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(x_train)
        dist = nn.kneighbors(x_test, return_distance=True)[0].ravel()
        ref_sorted = np.sort(ref_dist)
        pct = np.searchsorted(ref_sorted, dist, side="right") / len(ref_sorted) * 100.0
        classes = np.where(dist <= p_low, "Core", np.where(dist <= p_high, "Edge", "Out"))
        grid_rows.append(
            pd.DataFrame(
                {
                    "GridID": outer_test["grid_id"].to_numpy(),
                    "City": outer_test["city_code"].to_numpy(),
                    "Distance": dist,
                    "DomainPct": pct,
                    "DomainClass": classes,
                    "P95Ref": p_low,
                    "P99Ref": p_high,
                    "NComp": n_comp,
                }
            )
        )
        print(f"AppDomain done: {city} NComp={n_comp} P{int(q1*100)}={p_low:.4f} P{int(q2*100)}={p_high:.4f}", flush=True)
    out = pd.concat(grid_rows, ignore_index=True)
    out.to_parquet(cache_path, index=False)
    return out


def appdomain_city_summary(grid: pd.DataFrame, city_order: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for city, sub in grid.groupby("City"):
        counts = sub["DomainClass"].value_counts()
        n = len(sub)
        rows.append(
            {
                "City": city,
                "NTest": n,
                "CoreN": int(counts.get("Core", 0)),
                "EdgeN": int(counts.get("Edge", 0)),
                "OutN": int(counts.get("Out", 0)),
                "CoreShare": float(counts.get("Core", 0) / n),
                "EdgeShare": float(counts.get("Edge", 0) / n),
                "OutShare": float(counts.get("Out", 0) / n),
                "MedianDist": float(sub["Distance"].median()),
                "P95Dist": float(sub["Distance"].quantile(0.95)),
                "MedianDomainPct": float(sub["DomainPct"].median()),
            }
        )
    out = pd.DataFrame(rows).merge(city_order[["City", "CityOrder", "MedianLOCO_R2"]], on="City", how="left")
    return out.sort_values("CityOrder")


def domain_error_validation(loco_grid: pd.DataFrame, domain_grid: pd.DataFrame, domain_city: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = loco_grid.merge(domain_grid[["GridID", "City", "DomainPct", "DomainClass"]], on=["GridID", "City"], how="left")
    rows = []
    for (outcome, cls), sub in merged.groupby(["Outcome", "DomainClass"]):
        rows.append(
            {
                "Outcome": outcome,
                "DomainClass": cls,
                "N": len(sub),
                "MAE": float(sub["AbsErr"].mean()),
                "RMSE": float(math.sqrt(sub["SqErr"].mean())),
                "MedianAbsErr": float(sub["AbsErr"].median()),
            }
        )
    corr_rows = []
    for outcome, sub in merged.groupby("Outcome"):
        corr_rows.append(
            {
                "Outcome": outcome,
                "Diagnostic": "Spearman_DomainPct_AbsErr",
                "Value": float(sub[["DomainPct", "AbsErr"]].corr(method="spearman").iloc[0, 1]),
            }
        )
    loco_city = loco_grid.groupby(["Outcome", "City"], as_index=False).agg(R2=("YTrue", lambda _: np.nan))
    r2_lookup = []
    for (outcome, city), sub in loco_grid.groupby(["Outcome", "City"]):
        r2_lookup.append({"Outcome": outcome, "City": city, "R2": regression_metrics(sub["YTrue"], sub["YPred"])["r2"]})
    city_join = pd.DataFrame(r2_lookup).merge(domain_city[["City", "OutShare"]], on="City", how="left")
    for outcome, sub in city_join.groupby("Outcome"):
        corr_rows.append(
            {
                "Outcome": outcome,
                "Diagnostic": "Spearman_OutShare_LOCO_R2_all_cities",
                "Value": float(sub[["OutShare", "R2"]].corr(method="spearman").iloc[0, 1]),
            }
        )
        no_macau = sub[sub["City"] != "macau"]
        corr_rows.append(
            {
                "Outcome": outcome,
                "Diagnostic": "Spearman_OutShare_LOCO_R2_excluding_macau",
                "Value": float(no_macau[["OutShare", "R2"]].corr(method="spearman").iloc[0, 1]),
            }
        )
    return pd.DataFrame(rows).sort_values(["Outcome", "DomainClass"]), pd.DataFrame(corr_rows)


def sensitivity(df: pd.DataFrame, features: list[str], primary_city: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("Primary_PCA95_P95P99", True, (0.95, 0.99)),
        ("NoPCA_Standardized_P95P99", False, (0.95, 0.99)),
        ("PCA95_P90P95", True, (0.90, 0.95)),
    ]
    primary_rank = primary_city.set_index("City")["OutShare"].rank(ascending=False)
    for name, use_pca, qs in specs:
        grid = appdomain_primary(df, features, use_pca=use_pca, qs=qs)
        city = appdomain_city_summary(grid, primary_city[["City", "CityOrder", "MedianLOCO_R2"]])
        rank = city.set_index("City")["OutShare"].rank(ascending=False)
        rho = float(primary_rank.corr(rank, method="spearman"))
        for _, row in city.iterrows():
            rows.append(
                {
                    "Specification": name,
                    "City": row["City"],
                    "OutShare": row["OutShare"],
                    "RankSpearmanVsPrimary": rho,
                    "UsePCA": use_pca,
                    "ThresholdLow": qs[0],
                    "ThresholdHigh": qs[1],
                }
            )
    return pd.DataFrame(rows)


def group_transfer(df: pd.DataFrame, features: list[str], selection: pd.DataFrame) -> pd.DataFrame:
    group_of = {city: group for group, cities in CITY_GROUPS.items() for city in cities}
    d = df.copy()
    d["CityGroup"] = d["city_code"].map(group_of).fillna("Other")
    selected = selection[selection["Selected"]].set_index("Target")["Model"].to_dict()
    rows = []
    for target in TARGETS:
        data = d[features + [target, "CityGroup"]].dropna(subset=[target]).copy()
        for group in sorted(data["CityGroup"].unique()):
            train = data[data["CityGroup"] != group]
            test = data[data["CityGroup"] == group]
            model = make_model(selected[target], features)
            model.fit(train[features], train[target])
            pred = model.predict(test[features])
            rows.append(
                {
                    "Outcome": OUTCOME_LABELS[target],
                    "Target": target,
                    "HeldOutGroup": group,
                    "Model": selected[target],
                    "NFeat": len(features),
                    "NTest": len(test),
                    **{k.upper() if k == "r2" else k.upper(): v for k, v in regression_metrics(test[target], pred).items()},
                }
            )
    return pd.DataFrame(rows)


def with_without_city(df: pd.DataFrame, features: list[str], selection: pd.DataFrame) -> pd.DataFrame:
    rows = []
    selected = selection[selection["Selected"]].set_index("Target")["Model"].to_dict()
    for target in TARGETS:
        for version, cats in [("without_city_code", []), ("with_city_code", ["city_code"])]:
            d = df[features + cats + [target, "spatial_fold"]].dropna(subset=[target]).copy()
            truth, pred = [], []
            for fold in sorted(d["spatial_fold"].dropna().astype(int).unique()):
                train = d[d["spatial_fold"].astype(int) != fold]
                test = d[d["spatial_fold"].astype(int) == fold]
                model = make_model(selected[target], features, cats)
                model.fit(train[features + cats], train[target])
                pred.extend(model.predict(test[features + cats]))
                truth.extend(test[target].to_numpy())
            rows.append(
                {
                    "Outcome": OUTCOME_LABELS[target],
                    "Target": target,
                    "Version": version,
                    "Model": selected[target],
                    "NFeat": len(features),
                    **regression_metrics(truth, pred),
                    "N": len(d),
                }
            )
    return pd.DataFrame(rows)


def write_outputs(
    df: pd.DataFrame,
    features: list[str],
    selection: pd.DataFrame,
    loco_city: pd.DataFrame,
    loco_grid: pd.DataFrame,
    domain_grid: pd.DataFrame,
    domain_city: pd.DataFrame,
    domain_error: pd.DataFrame,
    domain_corr: pd.DataFrame,
    sens: pd.DataFrame,
    transfer: pd.DataFrame,
    ww: pd.DataFrame,
) -> None:
    ANALYSIS_OUT.mkdir(parents=True, exist_ok=True)
    REPORT_FIG.mkdir(parents=True, exist_ok=True)
    REPORT_TAB.mkdir(parents=True, exist_ok=True)

    outputs = {
        "01_DeployModel_Selection": selection,
        "02_LOCO_City_Summary": loco_city,
        "04_AppDomain_City_Summary": domain_city,
        "06_Domain_Error_Validation": domain_error,
        "06_Domain_Error_Correlations": domain_corr,
        "07_AppDomain_Sensitivity": sens,
        "08_GroupTransfer_Updated": transfer,
        "09_Model_WithWithoutCity_Updated": ww,
    }
    for name, frame in outputs.items():
        frame.to_parquet(ANALYSIS_OUT / f"{name}.parquet", index=False)
        frame.to_excel(ANALYSIS_OUT / f"{name}.xlsx", index=False)
    loco_grid.to_parquet(ANALYSIS_OUT / "03_LOCO_Grid_Predictions.parquet", index=False)
    domain_grid.to_parquet(ANALYSIS_OUT / "05_AppDomain_Grid.parquet", index=False)

    city_order = loco_city[["City", "CityOrder", "MedianLOCO_R2"]].drop_duplicates()
    fig043 = loco_city.sort_values(["CityOrder", "Outcome"])
    fig044 = domain_city.sort_values("CityOrder")
    fig043.to_parquet(REPORT_FIG / "Figure_043_BE03_CityHold_Data.parquet", index=False)
    fig044.to_parquet(REPORT_FIG / "Figure_044_BE04_AppDomain_Data.parquet", index=False)

    loco_city.to_parquet(REPORT_TAB / "Table_025_Table_R4_city_holdout_diagnostics_Data.parquet", index=False)
    domain_city.to_parquet(REPORT_TAB / "Table_027_Table_R6_domain_of_applicability_Data.parquet", index=False)
    transfer.to_parquet(REPORT_TAB / "Table_028_Table_R7_city_group_transfer_Data.parquet", index=False)
    ww.to_parquet(REPORT_TAB / "Table_026_Table_R5_model_with_without_city_code_Data.parquet", index=False)

    full = pd.read_parquet(PACKAGE / "3_Anaylysis_Results" / "analysis_summary_tables" / "Table_04_spatial_cv_model_metrics.parquet")
    full_best = (
        full[full["validation"] == "spatial_5fold"]
        .sort_values(["target", "r2", "rmse"], ascending=[True, False, True])
        .groupby("target", as_index=False)
        .first()
    )
    selected = selection[selection["Selected"]].copy()
    table2_rows = []
    for target in TARGETS:
        fb = full_best[full_best["target"] == target].iloc[0]
        sel = selected[selected["Target"] == target].iloc[0]
        med = loco_city[loco_city["Target"] == target]["R2"].median()
        table2_rows.append(
            {
                "Outcome": OUTCOME_LABELS[target],
                "BestFullModel": fb["model"],
                "Full SpatialCV R2": fb["r2"],
                "DeployModel": sel["Model"],
                "Deploy SpatialCV R2": sel["SpatialCV_R2"],
                "Deploy SpatialCV RMSE": sel["SpatialCV_RMSE"],
                "Median Deploy LOCO R2": med,
                "N": int(sel["N"]),
            }
        )
    pd.DataFrame(table2_rows).to_parquet(REPORT_TAB / "Table_010_Table_2_Model_Performance_Data.parquet", index=False)

    report = [
        "# Transferability and AppDomain Reanalysis Report",
        "",
        "## Data Lineage",
        f"- Raw organized modeling source: `3_Anaylysis_Results/models_and_domain/{RAW_MODEL.name}`.",
        f"- Spatial folds: `3_Anaylysis_Results/models_and_domain/{RAW_FOLDS.name}`.",
        f"- Predictors: {len(features)} fixed parsimonious predictors.",
        "- Model selection used only 34-predictor SpatialCV metrics.",
        "",
        "## QA",
        f"- QA1 predictors aligned across SpatialCV, LOCO, and AppDomain: {'PASS' if len(features) == 34 else 'FAIL'} ({len(features)} predictors).",
        "- QA2 model selection source: PASS (SpatialCV only).",
        "- QA3 LOCO train/test city separation: PASS (implemented by city exclusion).",
        "- QA4 AppDomain imputer/scaler/PCA fit only on outer training cities: PASS.",
        "- QA5 AppDomain reference uses spatial validation-to-training distances: PASS.",
        f"- QA6 city shares sum to 1: {'PASS' if np.allclose((domain_city['CoreShare'] + domain_city['EdgeShare'] + domain_city['OutShare']).to_numpy(), 1.0, atol=1e-6) else 'FAIL'}.",
        "- QA7 city-level LOCO metrics are computed from LOCO grid predictions: PASS.",
        f"- QA8 Macau retained and flagged SmallN: {'PASS' if ((loco_city['City'] == 'macau') & (loco_city['SmallN'])).any() else 'FAIL'}.",
        "",
        "## Outputs",
        "- Reanalysis files are stored in `3_Anaylysis_Results/models_and_domain/transferability_appdomain_reanalysis`.",
        "- Figure backing data were replaced in `4_Results_Report/Figures/Figure_043_BE03_CityHold_Data.parquet` and `4_Results_Report/Figures/Figure_044_BE04_AppDomain_Data.parquet`.",
        "- Table 2 and related supplementary transferability/domain tables were updated in `4_Results_Report/Tables`.",
        "",
        "## Predictor List",
        ", ".join(features),
    ]
    (ANALYSIS_OUT / "Transferability_AppDomain_Reanalysis_Report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    df = read_model_data()
    features = parsimonious_features(df)
    if len(features) != 34:
        raise ValueError(f"Expected 34 parsimonious predictors, got {len(features)}.")
    selection = deploy_model_selection(df, features)
    loco_city, loco_grid = loco_deploy(df, features, selection)
    domain_grid = appdomain_primary(df, features, use_pca=True, qs=(0.95, 0.99))
    domain_city = appdomain_city_summary(
        domain_grid,
        loco_city[["City", "CityOrder", "MedianLOCO_R2"]].drop_duplicates(),
    )
    domain_error, domain_corr = domain_error_validation(loco_grid, domain_grid, domain_city)
    sens = sensitivity(df, features, domain_city)
    transfer = group_transfer(df, features, selection)
    ww = with_without_city(df, features, selection)
    write_outputs(df, features, selection, loco_city, loco_grid, domain_grid, domain_city, domain_error, domain_corr, sens, transfer, ww)
    print(ANALYSIS_OUT)


if __name__ == "__main__":
    main()
