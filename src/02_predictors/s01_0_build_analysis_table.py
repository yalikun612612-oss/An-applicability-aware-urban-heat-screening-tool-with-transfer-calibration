"""S01-0.4: build 01_Shared/data/analysis_table_r1.parquet (58,202 rows, verified columns only) and verify it.

Verification (task book): DayHeat HGB on the 20 km main folds from the table alone must reproduce R2 = 0.796 (|diff| <= 0.001).
Writes: the table; S01 tables S01_analysis_table_area_check.csv, S01_analysis_table_verification.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

STEP1_DAY_R2 = 0.7962186942006644


def build() -> pd.DataFrame:
    import geopandas as gpd
    grid = gpd.read_file(da.path_of("shared.grid_gpkg"))
    assert grid.crs.to_epsg() == 6933 and len(grid) == 58202
    grid["area_m2"] = grid.geometry.area
    model = da.read_table("shared.model_table", ["grid_id", "city_code", "grid_area_m2", "total_population", "elderly_65_plus",
                                                  "children_0_5"] + da.FEATURES28, table="model_table")
    heat = da.read_table("shared.heat_mechanism", ["grid_id", "day_surface_heat_anomaly_2018_2022",
                                                   "night_surface_heat_anomaly_2018_2022"], table="heat_mechanism")
    pooled = da.read_table("shared.cmpfreq_pooled", None, table="cmpfreq_pooled")
    q2 = pooled[pooled.specification == "Q2"][["grid_id", "compound_frequency", "valid_paired_observations"]]
    f20 = da.read_table("shared.folds_20km", ["grid_id", "block_id", "fold"], table="folds")
    f10 = da.read_table("shared.folds_10km", ["grid_id", "block_id", "fold"], table="folds")
    osm = da.read_table("shared.osm_constraints", ["grid_id", "grid_area_m2", "osm_realistic_convertible_share"], table="osm")

    t = model.merge(grid[["grid_id", "city_name", "area_m2", "area_km2"]], on="grid_id", how="left", validate="one_to_one")
    t = t.merge(heat, on="grid_id", how="left", validate="one_to_one")
    t = t.merge(q2, on="grid_id", how="left", validate="one_to_one")
    t = t.merge(f20.rename(columns={"block_id": "block20_id", "fold": "fold_20km"}), on="grid_id", how="left", validate="one_to_one")
    t = t.merge(f10.rename(columns={"block_id": "block10_id", "fold": "fold_10km"}), on="grid_id", how="left", validate="one_to_one")
    t = t.merge(osm.rename(columns={"grid_area_m2": "osm_area_m2"}), on="grid_id", how="left", validate="one_to_one")
    assert (t.grid_id.values == model.grid_id.values).all(), "row order must equal the model table (Step1 order)"

    area = pd.DataFrame([{
        "comparison": "area_m2 (EPSG:6933 geometry) vs model table grid_area_m2", "max_abs_diff_m2": float((t.area_m2 - t.grid_area_m2).abs().max()),
        "n_diff_gt_1m2": int(((t.area_m2 - t.grid_area_m2).abs() > 1).sum())},
        {"comparison": "area_m2 vs OSM table grid_area_m2", "max_abs_diff_m2": float((t.area_m2 - t.osm_area_m2).abs().max()),
         "n_diff_gt_1m2": int(((t.area_m2 - t.osm_area_m2).abs() > 1).sum())},
        {"comparison": "area_m2 vs gpkg attribute area_km2*1e6", "max_abs_diff_m2": float((t.area_m2 - t.area_km2 * 1e6).abs().max()),
         "n_diff_gt_1m2": int(((t.area_m2 - t.area_km2 * 1e6).abs() > 1).sum())},
        {"comparison": "area_m2 summary", "max_abs_diff_m2": np.nan, "n_diff_gt_1m2": np.nan,
         "note": f"min {t.area_m2.min():.1f}, median {t.area_m2.median():.1f}, max {t.area_m2.max():.1f}, n<999,000 m2 = {int((t.area_m2 < 999000).sum())}"}])

    out = pd.DataFrame({
        "grid_id": t.grid_id, "city_code": t.city_code, "city_name": t.city_name, "area_m2": t.area_m2,
        **{c: t[c] for c in da.FEATURES28},
        "dayheat_c": t.day_surface_heat_anomaly_2018_2022, "nightheat_c": t.night_surface_heat_anomaly_2018_2022,
        "n_pairs_q2": t.valid_paired_observations.fillna(0).astype(int),
    })
    out["p20_flag"] = out.n_pairs_q2 >= 20
    # the modelling target is defined only on P20 support; low-support grids get NaN so the value cannot be used by mistake
    out["cmpfreq_q2_frac"] = np.where(out.p20_flag, t.compound_frequency, np.nan)
    out["fold_20km"] = t.fold_20km.astype(int)
    out["fold_10km"] = t.fold_10km.astype(int)
    out["block20_id"] = t.block20_id
    out["block10_id"] = t.block10_id
    out["cap_osm_share"] = t.osm_realistic_convertible_share
    out["cap_min_share"] = np.minimum(t.osm_realistic_convertible_share, t.built_cover_share + t.bare_share)
    out["population_total"] = t.total_population
    out["pop_65plus"] = t.elderly_65_plus
    out["pop_0_5"] = t.children_0_5
    cols = ["grid_id", "city_code", "city_name", "area_m2"] + da.FEATURES28 + ["dayheat_c", "nightheat_c", "cmpfreq_q2_frac",
            "n_pairs_q2", "p20_flag", "fold_20km", "fold_10km", "block20_id", "block10_id", "cap_osm_share", "cap_min_share",
            "population_total", "pop_65plus", "pop_0_5"]
    out = out[cols]
    assert len(out) == 58202 and out.grid_id.is_unique and out.city_name.notna().all() and out.city_code.notna().all()
    return out, area


def main():
    t0 = time.time()
    res = da.results_dir()
    table, area = build()
    dst = da.path_of("shared.analysis_table")
    if dst.exists():
        raise SystemExit(f"{dst} already exists; not overwriting")
    table.to_parquet(dst, index=False)
    area.to_csv(res / "tables" / "S01_analysis_table_area_check.csv", index=False, encoding="utf-8-sig")

    # verification: DayHeat HGB on 20 km main folds, table only
    t = da.load_analysis_table()
    oof = da.block_cv(t, "dayheat_c", da.FEATURES28, "fold_20km")
    m = da.metrics(oof.y, oof.pred)
    checks = pd.DataFrame([
        {"check": "rows", "value": len(t), "expected": 58202, "pass": len(t) == 58202},
        {"check": "dayheat_c non-missing", "value": int(t.dayheat_c.notna().sum()), "expected": 56797, "pass": int(t.dayheat_c.notna().sum()) == 56797},
        {"check": "nightheat_c non-missing", "value": int(t.nightheat_c.notna().sum()), "expected": 56795, "pass": int(t.nightheat_c.notna().sum()) == 56795},
        {"check": "p20_flag count", "value": int(t.p20_flag.sum()), "expected": 56555, "pass": int(t.p20_flag.sum()) == 56555},
        {"check": "OSM capacity km2 = sum(area_m2*cap_osm_share)/1e6", "value": float((t.area_m2 * t.cap_osm_share).sum() / 1e6),
         "expected": 884.05, "pass": abs((t.area_m2 * t.cap_osm_share).sum() / 1e6 - 884.05) < 0.5},
        {"check": "DayHeat HGB 20 km block CV R2 (table only)", "value": m["R2"], "expected": STEP1_DAY_R2,
         "pass": abs(m["R2"] - STEP1_DAY_R2) <= 0.001},
        {"check": "DayHeat MAE degC", "value": m["MAE"], "expected": 0.5832, "pass": abs(m["MAE"] - 0.5832) < 0.002},
    ])
    checks.to_csv(res / "tables" / "S01_analysis_table_verification.csv", index=False, encoding="utf-8-sig")
    print(checks.to_string())
    da.log_run("S01-0.4", Path(__file__).name, t0, time.time(), f"analysis_table_r1 sha256={da.sha256(dst)}; DayHeat R2={m['R2']:.6f}",
               [str(da.path_of(k)) for k in ["shared.model_table", "shared.heat_mechanism", "shared.cmpfreq_pooled", "shared.folds_20km",
                                             "shared.folds_10km", "shared.osm_constraints", "shared.grid_gpkg"]])
    if not checks["pass"].all():
        raise SystemExit("STOP: verification failed")


if __name__ == "__main__":
    main()
