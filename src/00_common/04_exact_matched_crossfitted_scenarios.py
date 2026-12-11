from __future__ import annotations

import hashlib
import sqlite3
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))  # S07
from repo_config import V1_PACKAGE_ROOT  # S07: V1 package root from config/paths.yaml
PACKAGE = V1_PACKAGE_ROOT  # S07
ROOT = PACKAGE.parent


from reviewer_defense_utils import make_deploy_pipeline, parsimonious_features


MODEL_DATA = PACKAGE / "3_Anaylysis_Results/models_and_domain/model_data_mechanism_2018_2022.parquet"
FOLDS = PACKAGE / "3_Anaylysis_Results/models_and_domain/spatial_cv_folds.parquet"
SELECTION = PACKAGE / "3_Anaylysis_Results/models_and_domain/transferability_appdomain_reanalysis/01_DeployModel_Selection.parquet"
DOMAIN = PACKAGE / "3_Anaylysis_Results/models_and_domain/transferability_appdomain_reanalysis/05_AppDomain_Grid.parquet"
PRIORITY = PACKAGE / "3_Anaylysis_Results/deploy_model_downstream/01_Cooling_Priority_Zones_Deploy.parquet"
OSM_GRID = PACKAGE / "0_Raw_Data/OSM_Land_Constraints/osm_grid_constraints.parquet"
OSM_DISPLAY = PACKAGE / "4_Results_Report/Figures/Figure_048_BE08_GreenCap_Data.parquet"
GRID_GPKG = PACKAGE / "0_Raw_Data/Boundary_Grid/gba_grid_1km.gpkg"

OUT = PACKAGE / "3_Anaylysis_Results/scenarios"
REPORT_TABLES = PACKAGE / "4_Results_Report/Tables"
MANUAL_DATA = PACKAGE / "6_Orginazed_and_Optimized_Results/Manual_Optimized/Figures_Data/Figure_07_matched_budget_benefits"

TARGETS = {
    "DayHeat": "day_surface_heat_anomaly_2018_2022",
    "NightHeat": "night_surface_heat_anomaly_2018_2022",
    "CmpFreq": "compound_hot_frequency_2018_2022",
}
GREEN_FEATURES = ["tree_share", "vegetation_share", "blue_green_share"]
OFFSET_FEATURE = "built_cover_share"
INTENSITY = 0.05
RANDOM_SEED = 20260719
N_BLOCK_BOOT = 5000
N_CITY_BOOT = 5000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def projected_grid_centres(path: Path) -> pd.DataFrame:
    """Read the EPSG:6933 geometry envelope without optional GIS packages."""
    con = sqlite3.connect(path)
    try:
        rows = con.execute("SELECT grid_id, geom FROM gba_grid_1km").fetchall()
    finally:
        con.close()
    records = []
    for grid_id, blob in rows:
        flags = blob[3]
        little = bool(flags & 1)
        envelope_type = (flags >> 1) & 7
        if envelope_type == 0:
            raise ValueError("Grid GeoPackage geometry lacks an envelope.")
        endian = "<" if little else ">"
        min_x, max_x, min_y, max_y = struct.unpack(endian + "dddd", blob[8:40])
        records.append((grid_id, (min_x + max_x) / 2, (min_y + max_y) / 2))
    return pd.DataFrame(records, columns=["grid_id", "x_6933", "y_6933"])


def load_inputs() -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    model = pd.read_parquet(MODEL_DATA).loc[:, lambda d: ~d.columns.duplicated()].copy()
    folds = pd.read_parquet(FOLDS).drop_duplicates("grid_id")
    domain = pd.read_parquet(DOMAIN).rename(columns={"GridID": "grid_id", "City": "city_code"})
    priority = pd.read_parquet(PRIORITY).drop_duplicates("grid_id")
    osm = pd.read_parquet(OSM_GRID).drop_duplicates("grid_id")
    display = pd.read_parquet(OSM_DISPLAY).drop_duplicates("grid_id")
    check = osm[["grid_id", "osm_realistic_convertible_share"]].merge(
        display, on="grid_id", suffixes=("_source", "_display"), validate="one_to_one"
    )
    max_diff = (check["osm_realistic_convertible_share_source"] - check["osm_realistic_convertible_share_display"]).abs().max()
    assert max_diff <= 1e-12, f"OSM display/source mismatch: {max_diff}"

    keep_priority = ["grid_id", "heat_mitigation_demand", "model_implied_cooling_service", "demand_service_mismatch", "priority_class"]
    keep_osm = ["grid_id", "grid_area_m2", "osm_realistic_convertible_share"]
    osm_input = osm[keep_osm].rename(columns={"grid_area_m2": "scenario_grid_area_m2"})
    data = (
        model.merge(folds[["grid_id", "spatial_fold"]], on="grid_id", validate="one_to_one")
        .merge(domain[["grid_id", "DomainClass", "DomainPct"]], on="grid_id", validate="one_to_one")
        .merge(priority[keep_priority], on="grid_id", validate="one_to_one")
        .merge(osm_input, on="grid_id", validate="one_to_one")
        .merge(projected_grid_centres(GRID_GPKG), on="grid_id", validate="one_to_one")
    )
    assert len(data) == 58202 and data["grid_id"].is_unique
    features = parsimonious_features(data)
    assert len(features) == 34
    selected_rows = pd.read_parquet(SELECTION)
    selected = selected_rows[selected_rows["Selected"]].set_index("Outcome")["Model"].to_dict()
    assert selected == {"DayHeat": "hist_gradient_boosting", "NightHeat": "random_forest", "CmpFreq": "random_forest"}
    return data, features, selected


def build_eligible(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    out["grid_area_km2"] = out["scenario_grid_area_m2"] / 1_000_000.0
    out["osm_feasible_share"] = out["osm_realistic_convertible_share"].fillna(0).clip(0, 1)
    green_headroom = pd.concat([(1 - out[c].fillna(0)).clip(0, 1) for c in GREEN_FEATURES], axis=1).min(axis=1)
    out["feasible_share"] = pd.concat([out["osm_feasible_share"], green_headroom], axis=1).min(axis=1)
    supported = out["DomainClass"].isin(["Core", "Edge"])
    valid = out["grid_area_km2"].gt(0) & out[GREEN_FEATURES].notna().all(axis=1)
    out["eligible_flag"] = supported & valid & out["feasible_share"].gt(0)
    out["reason_excluded"] = ""
    out.loc[~supported, "reason_excluded"] = "Out predictor-space support"
    out.loc[supported & ~valid, "reason_excluded"] = "Missing baseline predictor or grid area"
    out.loc[supported & valid & ~out["feasible_share"].gt(0), "reason_excluded"] = "No OSM/headroom feasible capacity"
    return out


def priority_allocate(d: pd.DataFrame, budget: float) -> np.ndarray:
    rank_class = d["priority_class"].map({"high_demand_low_service": 0, "high_demand_other": 1}).fillna(2)
    order = np.lexsort((d["grid_id"].to_numpy(), -d["demand_service_mismatch"].fillna(-np.inf).to_numpy(), rank_class.to_numpy()))
    capacity_area = (d["grid_area_km2"] * d["feasible_share"]).to_numpy()
    added_area = np.zeros(len(d))
    remaining = budget
    for pos in order:
        if remaining <= 1e-12:
            break
        amount = min(capacity_area[pos], remaining)
        added_area[pos] = amount
        remaining -= amount
    assert remaining <= 1e-8
    return added_area / d["grid_area_km2"].to_numpy()


def uniform_allocate(d: pd.DataFrame, budget: float) -> np.ndarray:
    area = d["grid_area_km2"].to_numpy(float)
    cap = d["feasible_share"].to_numpy(float)
    lo, hi = 0.0, float(cap.max())
    for _ in range(100):
        level = (lo + hi) / 2
        used = float(np.sum(area * np.minimum(cap, level)))
        if used < budget:
            lo = level
        else:
            hi = level
    added = np.minimum(cap, (lo + hi) / 2)
    residual = budget - float(np.sum(area * added))
    if abs(residual) > 1e-10:
        open_cells = np.flatnonzero(added < cap - 1e-12)
        assert len(open_cells)
        pos = open_cells[0]
        added[pos] += residual / area[pos]
    return added


def build_allocations(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    eligible = data[data["eligible_flag"]].copy().reset_index(drop=True)
    capacity = float((eligible["grid_area_km2"] * eligible["feasible_share"]).sum())
    risk_raw = min(float((eligible["grid_area_km2"] * INTENSITY).sum()), capacity)
    uniform_raw = float((eligible["grid_area_km2"] * eligible["feasible_share"].clip(upper=INTENSITY)).sum())
    common = min(risk_raw, uniform_raw)
    eligible["added_share_risk"] = priority_allocate(eligible, common)
    eligible["added_share_uniform"] = uniform_allocate(eligible, common)
    eligible["added_area_risk_km2"] = eligible["grid_area_km2"] * eligible["added_share_risk"]
    eligible["added_area_uniform_km2"] = eligible["grid_area_km2"] * eligible["added_share_uniform"]

    for col in ["added_share_risk", "added_share_uniform"]:
        assert (eligible[col] >= -1e-12).all()
        assert (eligible[col] <= eligible["feasible_share"] + 1e-9).all()
        for green in GREEN_FEATURES:
            assert (eligible[green].fillna(0) + eligible[col] <= 1 + 1e-9).all()
    risk_budget = float(eligible["added_area_risk_km2"].sum())
    uniform_budget = float(eligible["added_area_uniform_km2"].sum())
    assert risk_budget <= capacity + 1e-8 and uniform_budget <= capacity + 1e-8
    assert abs(risk_budget - uniform_budget) <= 0.01
    assert abs(risk_budget - uniform_budget) / common <= 0.0001
    stats = {
        "total_osm_capacity_km2": float((data["grid_area_km2"] * data["osm_feasible_share"]).sum()),
        "supported_osm_capacity_km2": float((data.loc[data["DomainClass"].isin(["Core", "Edge"]), "grid_area_km2"] * data.loc[data["DomainClass"].isin(["Core", "Edge"]), "osm_feasible_share"]).sum()),
        "eligible_effective_capacity_km2": capacity,
        "risk_raw_budget_km2": risk_raw,
        "uniform_raw_budget_km2": uniform_raw,
        "common_budget_km2": common,
        "risk_realized_km2": risk_budget,
        "uniform_realized_km2": uniform_budget,
        "absolute_mismatch_km2": abs(risk_budget - uniform_budget),
        "relative_mismatch_pct": abs(risk_budget - uniform_budget) / common * 100,
    }
    return eligible, stats


def counterfactual(frame: pd.DataFrame, added_col: str) -> pd.DataFrame:
    out = frame.copy()
    addition = out[added_col].to_numpy()
    for col in GREEN_FEATURES:
        out[col] = (out[col].fillna(0) + addition).clip(0, 1)
    out[OFFSET_FEATURE] = (out[OFFSET_FEATURE].fillna(0) - addition).clip(0, 1)
    return out


def cross_fitted_predictions(all_data: pd.DataFrame, eligible: pd.DataFrame, features: list[str], selected: dict[str, str]) -> pd.DataFrame:
    risk = counterfactual(eligible, "added_share_risk")
    uniform = counterfactual(eligible, "added_share_uniform")
    records = []
    for outcome, target in TARGETS.items():
        scale = 100.0 if outcome == "CmpFreq" else 1.0
        for fold in sorted(eligible["spatial_fold"].unique()):
            print(f"[cross-fit] {outcome} fold {int(fold) + 1}/5", flush=True)
            train = all_data[all_data["spatial_fold"] != fold].dropna(subset=[target])
            test_mask = eligible["spatial_fold"] == fold
            model = make_deploy_pipeline(selected[outcome], features, max_iter=400)
            model.fit(train[features], train[target])
            base_pred = model.predict(eligible.loc[test_mask, features])
            risk_pred = model.predict(risk.loc[test_mask, features])
            uniform_pred = model.predict(uniform.loc[test_mask, features])
            tmp = eligible.loc[test_mask, ["grid_id", "city_code", "spatial_fold", "DomainClass", "feasible_share", "grid_area_km2", "total_population", "x_6933", "y_6933", "added_area_risk_km2", "added_area_uniform_km2"]].copy()
            tmp["outcome"] = outcome
            tmp["unit"] = "percentage points" if outcome == "CmpFreq" else "deg C"
            tmp["baseline_prediction"] = base_pred * scale
            tmp["risk_prediction"] = risk_pred * scale
            tmp["uniform_prediction"] = uniform_pred * scale
            tmp["risk_benefit"] = (base_pred - risk_pred) * scale
            tmp["uniform_benefit"] = (base_pred - uniform_pred) * scale
            tmp["paired_difference"] = tmp["risk_benefit"] - tmp["uniform_benefit"]
            records.append(tmp)
    result = pd.concat(records, ignore_index=True)
    assert len(result) == len(eligible) * len(TARGETS)
    return result


def bootstrap_blocks(grid: pd.DataFrame, block_km: int, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = grid.copy()
    size = block_km * 1000
    d["block_id"] = (np.floor(d["x_6933"] / size).astype(int).astype(str) + "_" + np.floor(d["y_6933"] / size).astype(int).astype(str))
    grouped = d.groupby(["outcome", "city_code", "block_id"], as_index=False).agg(
        risk_sum=("risk_benefit", "sum"), uniform_sum=("uniform_benefit", "sum"), diff_sum=("paired_difference", "sum"), n=("grid_id", "size")
    )
    rng = np.random.default_rng(RANDOM_SEED + block_km)
    draws = []
    for outcome, od in grouped.groupby("outcome"):
        city_groups = [g.reset_index(drop=True) for _, g in od.groupby("city_code")]
        for replicate in range(n_boot):
            risk_sum = uniform_sum = diff_sum = 0.0
            n = 0
            for city in city_groups:
                sampled = city.iloc[rng.integers(0, len(city), len(city))]
                risk_sum += sampled["risk_sum"].sum()
                uniform_sum += sampled["uniform_sum"].sum()
                diff_sum += sampled["diff_sum"].sum()
                n += int(sampled["n"].sum())
            draws.append((block_km, replicate, outcome, risk_sum / n, uniform_sum / n, diff_sum / n))
    draw_df = pd.DataFrame(draws, columns=["block_km", "replicate", "outcome", "risk_mean", "uniform_mean", "difference"])
    rows = []
    for outcome, g in draw_df.groupby("outcome"):
        point = d[d["outcome"] == outcome]
        rows.append({
            "block_km": block_km,
            "outcome": outcome,
            "risk_mean": point["risk_benefit"].mean(),
            "uniform_mean": point["uniform_benefit"].mean(),
            "difference": point["paired_difference"].mean(),
            "ci_low": g["difference"].quantile(0.025),
            "ci_high": g["difference"].quantile(0.975),
            "bootstrap_median_difference": g["difference"].median(),
            "bootstrap_support_probability": (g["difference"] > 0).mean(),
        })
    return draw_df, pd.DataFrame(rows)


def city_bootstrap(grid: pd.DataFrame, all_cities: list[str], n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    city = grid.groupby(["outcome", "city_code"], as_index=False).agg(
        risk_sum=("risk_benefit", "sum"), uniform_sum=("uniform_benefit", "sum"), diff_sum=("paired_difference", "sum"), n=("grid_id", "size")
    )
    rng = np.random.default_rng(RANDOM_SEED + 11)
    draws = []
    for outcome, od in city.groupby("outcome"):
        od = pd.DataFrame({"city_code": all_cities}).merge(od, on="city_code", how="left").fillna(
            {"risk_sum": 0.0, "uniform_sum": 0.0, "diff_sum": 0.0, "n": 0}
        )
        for replicate in range(n_boot):
            sampled = od.iloc[rng.integers(0, len(od), len(od))]
            n = sampled["n"].sum()
            if n == 0:
                continue
            draws.append((replicate, outcome, sampled["risk_sum"].sum() / n, sampled["uniform_sum"].sum() / n, sampled["diff_sum"].sum() / n))
    draw_df = pd.DataFrame(draws, columns=["replicate", "outcome", "risk_mean", "uniform_mean", "difference"])
    summary = draw_df.groupby("outcome", as_index=False).agg(
        ci_low=("difference", lambda x: x.quantile(0.025)), ci_high=("difference", lambda x: x.quantile(0.975)),
        bootstrap_median_difference=("difference", "median"), bootstrap_support_probability=("difference", lambda x: (x > 0).mean())
    )
    return draw_df, summary


def summaries(grid: pd.DataFrame, primary: pd.DataFrame, city_sensitivity: pd.DataFrame, budget: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for outcome, d in grid.groupby("outcome"):
        ci = primary[(primary["outcome"] == outcome) & (primary["block_km"] == 10)].iloc[0]
        city_ci = city_sensitivity[city_sensitivity["outcome"] == outcome].iloc[0]
        weights = d["total_population"].fillna(0).clip(lower=0)
        pop_diff = np.average(d["paired_difference"], weights=weights) if weights.sum() else np.nan
        rows.append({
            "Outcome": outcome, "CommonBudgetKm2": budget, "RiskMean": d["risk_benefit"].mean(), "UniformMean": d["uniform_benefit"].mean(),
            "Difference": d["paired_difference"].mean(), "CILow": ci["ci_low"], "CIHigh": ci["ci_high"],
            "SupportProbability": ci["bootstrap_support_probability"], "NegativeBenefitShare": (d["risk_benefit"] < 0).mean(),
            "PopulationWeightedDifference": pop_diff, "CityCILow": city_ci["ci_low"], "CityCIHigh": city_ci["ci_high"],
        })
    summary = pd.DataFrame(rows)
    city = grid.groupby(["city_code", "outcome"], as_index=False).agg(
        risk_mean=("risk_benefit", "mean"), uniform_mean=("uniform_benefit", "mean"), difference=("paired_difference", "mean"),
        negative_benefit_share=("risk_benefit", lambda x: (x < 0).mean()), eligible_area=("grid_area_km2", "sum")
    )
    return summary, city


def write_outputs(data: pd.DataFrame, eligible: pd.DataFrame, stats: dict[str, float], grid: pd.DataFrame, block_draws: pd.DataFrame, block_summary: pd.DataFrame, city_draws: pd.DataFrame, city_summary: pd.DataFrame, summary: pd.DataFrame, city: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_TABLES.mkdir(parents=True, exist_ok=True)
    MANUAL_DATA.mkdir(parents=True, exist_ok=True)

    audit_cols = ["grid_id", "city_code", "grid_area_km2", "DomainClass", "osm_feasible_share", "feasible_share", "eligible_flag", "reason_excluded"]
    data[audit_cols].to_parquet(OUT / "Scenario_Common_Eligible_Grid_Audit.parquet", index=False)
    allocation_cols = audit_cols[:-2] + ["priority_class", "demand_service_mismatch", "added_share_risk", "added_share_uniform", "added_area_risk_km2", "added_area_uniform_km2"]
    eligible[allocation_cols].to_parquet(OUT / "Scenario_ExactMatched_Allocation.parquet", index=False)
    grid.to_parquet(OUT / "Scenario_CrossFitted_Grid_Benefits.parquet", index=False)
    block_draws.to_parquet(OUT / "Scenario_SpatialBlock_Bootstrap.parquet", index=False)
    block_summary.to_parquet(OUT / "Scenario_SpatialBlock_Bootstrap_Summary.parquet", index=False)
    city_draws.to_parquet(OUT / "Scenario_CityBootstrap_Sensitivity.parquet", index=False)
    city.to_excel(OUT / "Scenario_City_Heterogeneity.xlsx", index=False)
    summary.to_parquet(OUT / "Scenario_ExactMatched_Summary.parquet", index=False)
    summary.to_excel(OUT / "Scenario_ExactMatched_Summary.xlsx", index=False)
    summary.to_parquet(REPORT_TABLES / "Table_012_Table_4_Matched_Budget_Scenario_Data.parquet", index=False)

    city_plot = grid.groupby(["outcome", "city_code"], as_index=False).agg(RiskPrior=("risk_benefit", "mean"), Uniform=("uniform_benefit", "mean"))
    all_plot = grid.groupby("outcome", as_index=False).agg(RiskPrior=("risk_benefit", "mean"), Uniform=("uniform_benefit", "mean")).assign(city_code="all_supported_grids")
    plot = pd.concat([all_plot, city_plot], ignore_index=True).merge(summary[["Outcome", "CILow", "CIHigh"]], left_on="outcome", right_on="Outcome", how="left")
    for outcome, filename in [("DayHeat", "Figure_054_BE14_SceneDay_Data.xlsx"), ("NightHeat", "Figure_055_BE15_SceneNgt_Data.xlsx"), ("CmpFreq", "Figure_056_BE16_SceneCmp_Data.xlsx")]:
        plot[plot["outcome"] == outcome].to_excel(MANUAL_DATA / filename, index=False)

    source_hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in [MODEL_DATA, FOLDS, SELECTION, DOMAIN, PRIORITY, OSM_GRID, GRID_GPKG]}
    lines = [
        "# Scenario Capacity Consistency Audit", "", "## Definitions", "",
        "`osm_realistic_convertible_share` is the fraction of the full 1-km grid represented by mapped OSM soft-open area after multiplicative hard-constraint exclusion. It is not a fraction of non-green area and is not parcel-confirmed plantable land.", "",
        "Scenario area uses the equal-area grid geometry (`grid_area_m2`) and counts each grid once. Outcome and bootstrap rows are generated only after allocation and never enter the area sum. Only Core and Edge predictor-space support is eligible.", "",
        "To satisfy the physical headroom assertion for all perturbed green predictors, effective scenario capacity is the smaller of OSM convertible share and remaining headroom to one. This makes scenario capacity more restrictive than the regional OSM screening total.", "",
        "## Direct grid-level totals", "",
    ]
    lines.extend([f"- {key}: {value:.12g}" for key, value in stats.items()])
    lines.extend(["", "## Assertions", "", "- Per-grid additions are non-negative.", "- Per-grid additions do not exceed effective feasible share.", "- Baseline green share plus addition does not exceed one.", "- Risk-priority and uniform allocations use the same eligible rows and exactly matched total area.", "- Out-support grids are excluded.", "", "## Source hashes", ""])
    lines.extend([f"- `{path}`: `{digest}`" for path, digest in source_hashes.items()])
    (PACKAGE / "Scenario_Capacity_Consistency_Audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    data, features, selected = load_inputs()
    data = build_eligible(data)
    eligible, stats = build_allocations(data)
    grid = cross_fitted_predictions(data, eligible, features, selected)
    block_outputs = [bootstrap_blocks(grid, size, N_BLOCK_BOOT) for size in [10, 20]]
    block_draws = pd.concat([x[0] for x in block_outputs], ignore_index=True)
    block_summary = pd.concat([x[1] for x in block_outputs], ignore_index=True)
    city_draws, city_summary = city_bootstrap(grid, sorted(data["city_code"].dropna().unique()), N_CITY_BOOT)
    summary, city = summaries(grid, block_summary, city_summary, stats["common_budget_km2"])
    write_outputs(data, eligible, stats, grid, block_draws, block_summary, city_draws, city_summary, summary, city)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
