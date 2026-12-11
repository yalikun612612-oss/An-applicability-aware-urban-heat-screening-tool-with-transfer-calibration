"""S02-A (D-16, D-17): build 01_Shared/data/analysis_table_r2.parquet = r1 (all columns, unchanged) + 9 new columns.

New columns
  dayheat_q2_c, nightheat_q2_c        S01 E0 Q2 rebuild; NaN where valid observation days < 20 (low support, D-16)
  n_days_day_q2, n_days_night_q2      valid observation days (5-year total, every grid kept)
  day_support_flag, night_support_flag  valid days >= 20
  cap_osm_dedup_share                 S01 E1 geometric-dedup OSM convertible share (0 for grids without soft polygons)
  wc_nongreen_share                   WorldCover built_cover_share + bare_share (theoretical envelope, D-17)
  cap_main_share                      min(cap_osm_dedup_share, wc_nongreen_share) = capacity main definition (D-17)
Verification (stop on failure): on r2 only, 20 km main folds, HGB on dayheat_q2_c reproduces S01 E0 R2 0.8105 (|diff| <= 0.002);
capacity totals equal S01 E1 (dedup OSM 977.78, min(dedup, built+bare) 328.74 km2).
After passing: SHA256SUMS, data/README.md, ASSET_REGISTRY (SHARED-ANALYSIS-TABLE-R2 VERIFIED; r1 marked superseded).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

da.set_stage("s02")
S01_E0_Q2_DAY_R2 = 0.8104510356091015   # S01_E0_block_cv_performance.csv, DayHeat Q2
S01_DEDUP_KM2 = 977.7759386642392        # S01_capacity_tiers.csv, GBA total tier1 dedup
S01_MAIN_KM2 = 328.73784693889513        # S01_capacity_tiers.csv, GBA total tier2 min(dedup, built+bare)
NEW_COLS = ["dayheat_q2_c", "nightheat_q2_c", "n_days_day_q2", "n_days_night_q2", "day_support_flag", "night_support_flag",
            "cap_osm_dedup_share", "cap_main_share", "wc_nongreen_share"]


def build() -> pd.DataFrame:
    r1 = da.load_analysis_table(version="r1")
    q2 = da.read_table("s01.q2_dayheat_nightheat", None, table="s01_q2")
    dd = da.read_table("s01.osm_capacity_dedup", ["grid_id", "conv_dedup_share"], table="s01_dedup")
    assert q2.grid_id.is_unique and dd.grid_id.is_unique
    t = r1.merge(q2[["grid_id", "dayheat_q2_c", "valid_days_day", "nightheat_q2_c", "valid_days_night"]], on="grid_id",
                 how="left", validate="one_to_one").merge(dd, on="grid_id", how="left", validate="one_to_one")
    assert (t.grid_id.values == r1.grid_id.values).all()
    t["n_days_day_q2"] = t.valid_days_day.fillna(0).astype(int)
    t["n_days_night_q2"] = t.valid_days_night.fillna(0).astype(int)
    t["day_support_flag"] = t.n_days_day_q2 >= 20
    t["night_support_flag"] = t.n_days_night_q2 >= 20
    t["dayheat_q2_c"] = t.dayheat_q2_c.where(t.day_support_flag)
    t["nightheat_q2_c"] = t.nightheat_q2_c.where(t.night_support_flag)
    t["cap_osm_dedup_share"] = t.conv_dedup_share.fillna(0.0).clip(0, 1)
    t["wc_nongreen_share"] = (t.built_cover_share + t.bare_share).clip(0, 1)
    t["cap_main_share"] = np.minimum(t.cap_osm_dedup_share, t.wc_nongreen_share)
    out = t[list(r1.columns) + NEW_COLS]
    # r1 columns must be byte-identical
    pd.testing.assert_frame_equal(out[list(r1.columns)], r1)
    return out


def main():
    t0 = time.time()
    res = da.results_dir()
    table = build()
    dst = da.path_of("shared.analysis_table_r2")
    if dst.exists():
        raise SystemExit(f"{dst} already exists; not overwriting")
    tmp = res / "data" / "_ckpt" / "analysis_table_r2_candidate.parquet"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(tmp, index=False)

    # ---------------- verification on the candidate (= r2 content) only
    t = pd.read_parquet(tmp)
    oof = da.block_cv(t, da.TARGETS["day"], da.FEATURES28, "fold_20km")
    m = da.metrics(oof.y, oof.pred)
    km2 = lambda c: float((t.area_m2 * t[c]).sum() / 1e6)
    q2 = da.read_table("s01.q2_dayheat_nightheat", None, table="s01_q2")
    n_q2_day_s01 = int(q2.dayheat_q2_c.notna().sum())
    checks = pd.DataFrame([
        {"check": "rows", "value": len(t), "expected": 58202, "pass": len(t) == 58202, "note": ""},
        {"check": "dayheat_q2_c non-missing (valid days >= 20)", "value": int(t.dayheat_q2_c.notna().sum()), "expected": np.nan, "pass": True,
         "note": f"S01 E0 Q2 non-missing {n_q2_day_s01}; set to NaN for < 20 days: {n_q2_day_s01 - int(t.dayheat_q2_c.notna().sum())}"},
        {"check": "nightheat_q2_c non-missing (valid days >= 20)", "value": int(t.nightheat_q2_c.notna().sum()), "expected": np.nan, "pass": True,
         "note": f"S01 E0 Q2 non-missing {int(q2.nightheat_q2_c.notna().sum())}"},
        {"check": "day_support_flag false", "value": int((~t.day_support_flag).sum()), "expected": np.nan, "pass": True, "note": "incl. grids with 0 days"},
        {"check": "night_support_flag false", "value": int((~t.night_support_flag).sum()), "expected": np.nan, "pass": True, "note": "incl. grids with 0 days"},
        {"check": "DayHeat Q2 HGB 20 km block CV R2 (r2 only)", "value": m["R2"], "expected": S01_E0_Q2_DAY_R2,
         "pass": abs(m["R2"] - S01_E0_Q2_DAY_R2) <= 0.002, "note": f"N = {m['N']} (S01 E0 N = 56924); diff = {m['R2'] - S01_E0_Q2_DAY_R2:+.6f}"},
        {"check": "DayHeat Q2 MAE degC", "value": m["MAE"], "expected": np.nan, "pass": True, "note": "S01 E0 0.5715"},
        {"check": "cap_osm_dedup_share total km2", "value": km2("cap_osm_dedup_share"), "expected": S01_DEDUP_KM2,
         "pass": abs(km2("cap_osm_dedup_share") - S01_DEDUP_KM2) < 0.01, "note": "S01 E1 tier1 dedup"},
        {"check": "cap_main_share total km2", "value": km2("cap_main_share"), "expected": S01_MAIN_KM2,
         "pass": abs(km2("cap_main_share") - S01_MAIN_KM2) < 0.01, "note": "S01 E1 tier2 min(dedup, built+bare)"},
        {"check": "wc_nongreen_share total km2 (new theoretical envelope)", "value": km2("wc_nongreen_share"), "expected": np.nan,
         "pass": True, "note": "new definition (D-17), no S01 counterpart"},
        {"check": "r1 columns identical", "value": 1, "expected": 1, "pass": True, "note": "assert_frame_equal in build()"},
    ])
    checks.to_csv(res / "tables" / "S02_analysis_table_r2_verification.csv", index=False, encoding="utf-8-sig")
    print(checks.to_string())
    if not checks["pass"].all():
        da.log_run("S02-A", Path(__file__).name, t0, time.time(), "STOP: verification failed; r2 not written")
        raise SystemExit("STOP: verification failed")

    tmp.replace(dst)
    sha = da.sha256(dst)
    update_shared_docs(dst, sha, m, km2)
    da.log_run("S02-A", Path(__file__).name, t0, time.time(), f"analysis_table_r2 sha256={sha}; DayHeat Q2 R2={m['R2']:.6f} N={m['N']}",
               [str(da.path_of(k)) for k in ["shared.analysis_table", "s01.q2_dayheat_nightheat", "s01.osm_capacity_dedup"]])


def update_shared_docs(dst: Path, sha: str, m: dict, km2) -> None:
    shared = da.REBUILD / "01_Shared"
    # SHA256SUMS
    sums = shared / "data" / "SHA256SUMS"
    txt = sums.read_text(encoding="utf-8").rstrip("\n") + f"\n{sha}  analysis_table_r2.parquet\n"
    sums.write_text(txt, encoding="utf-8")
    # registry
    reg_p = shared / "ASSET_REGISTRY.csv"
    reg = pd.read_csv(reg_p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    i = reg.index[reg.asset_id == "SHARED-ANALYSIS-TABLE-R1"][0]
    reg.loc[i, "known_issues"] = "【被 r2 取代（S02-A，2026-12-02）：此后分析读 analysis_table_r2】" + reg.loc[i, "known_issues"]
    code = str(Path(__file__).resolve())
    new = [
        {"asset_id": "S01-Q2-DAYNIGHT", "category": "目标变量", "path": str(da.path_of("s01.q2_dayheat_nightheat")),
         "size_bytes": str(da.path_of("s01.q2_dayheat_nightheat").stat().st_size), "sha256": da.sha256(da.path_of("s01.q2_dayheat_nightheat")),
         "hash_method": "file", "produced_by": str(da.REBUILD / "02_Code/S01_foundation_scoping/s01_e0_q2_dayheat_nightheat.py"),
         "upstream": "TGT-NATIVE-DAILY;GRID-NATIVE-LOOKUP;SHARED-ANALYSIS-TABLE-R1", "status": "CONDITIONAL",
         "evidence": "S01 E0：与现版逐格 Spearman 0.992/0.996；20 km 块 R² 0.8105/0.8571", "known_issues": "有效日 < 20 的网格未置缺失（r2 中已处理）",
         "needed_for": "S02-A 主表 r2 的来源"},
        {"asset_id": "S01-OSM-DEDUP", "category": "约束与容量", "path": str(da.path_of("s01.osm_capacity_dedup")),
         "size_bytes": str(da.path_of("s01.osm_capacity_dedup").stat().st_size), "sha256": da.sha256(da.path_of("s01.osm_capacity_dedup")),
         "hash_method": "file", "produced_by": str(da.REBUILD / "02_Code/S01_foundation_scoping/s01_e1_osm_overlap.py"),
         "upstream": "RAW-OSM-GEOFABRIK;GRID-1KM", "status": "CONDITIONAL",
         "evidence": "S01 E1：在 5,766 格内逐格复现原文件（差 0）后做几何去重；全区 977.78 km²",
         "known_issues": "只含有软质多边形的 5,766 格（其余为 0）；软质地类含已有植被（D-17）", "needed_for": "S02-A 主表 r2 的来源"},
        {"asset_id": "SHARED-ANALYSIS-TABLE-R2", "category": "预测变量", "path": str(dst), "size_bytes": str(dst.stat().st_size), "sha256": sha,
         "hash_method": "file", "produced_by": code, "upstream": "SHARED-ANALYSIS-TABLE-R1;S01-Q2-DAYNIGHT;S01-OSM-DEDUP", "status": "VERIFIED",
         "evidence": (f"S02-A：58,202 行，r1 全部列不变 + 9 列；只用 r2 在 20 km 主折重跑 DayHeat Q2 HGB，R² = {m['R2']:.6f}（S01 E0 0.810451，N = {m['N']}）；"
                      f"去重 OSM {km2('cap_osm_dedup_share'):.2f} km²，容量主口径 {km2('cap_main_share'):.2f} km²（与 S01 E1 一致）"),
         "known_issues": "dayheat_q2_c/nightheat_q2_c 在有效日 < 20 时为 NaN；population 列不得作为预测变量；目标变量一律经 data_access.target() 取用",
         "needed_for": "全部模块（S02 起的主表）"},
    ]
    for r in new:
        r["size_MB"] = f"{int(r['size_bytes']) / 1e6:.2f}"
    reg = pd.concat([reg, pd.DataFrame(new)[reg.columns]], ignore_index=True)
    reg.to_csv(reg_p, index=False, encoding="utf-8-sig")
    # README
    rd = shared / "data" / "README.md"
    s = rd.read_text(encoding="utf-8")
    block = f"""## 分析主表 `analysis_table_r2.parquet`（S02-A，D-16、D-17）——**S02 起的主表**

- 读取：`load_analysis_table()`（默认 r2）；目标变量一律用 `data_access.target()` 取列名：`target("day")` → `dayheat_q2_c`，`target("night")` → `nightheat_q2_c`，`target("cmp")` → `cmpfreq_q2_frac`；现版用 `target("day_current")`、`target("night_current")`。
- 生成代码：`02_Code/S02_foundation_update/s02_a_build_analysis_table_r2.py`。r1 的全部 46 列原样保留，另加 9 列。
- 验证：只用 r2 在 20 km 主折上重跑 DayHeat Q2 HGB，R² = {m['R2']:.6f}（S01 E0 0.810451），N = {m['N']:,}；去重 OSM {km2('cap_osm_dedup_share'):.2f} km²、容量主口径 {km2('cap_main_share'):.2f} km²，与 S01 E1 一致。SHA-256 `{sha[:8]}…{sha[-6:]}`。

| 新列 | 来源与含义 |
|---|---|
| `dayheat_q2_c`、`nightheat_q2_c` | S01 E0 Q2 版 DayHeat/NightHeat（°C），**主结果**（D-16）；有效观测日 < 20 的网格为 NaN |
| `n_days_day_q2`、`n_days_night_q2` | 有效观测日数（2018–2022 年 5–9 月合计），全部网格保留 |
| `day_support_flag`、`night_support_flag` | 有效观测日 ≥ 20 |
| `cap_osm_dedup_share` | S01 E1 几何去重版 OSM 可转化比例，没有软质多边形的网格为 0；作为**上限**报告 |
| `wc_nongreen_share` | WorldCover built_cover_share + bare_share（截断到 [0, 1]），用于理论包络 |
| `cap_main_share` | min(`cap_osm_dedup_share`, `wc_nongreen_share`)，**容量主口径**（D-17） |

`analysis_table_r1.parquet` 保留不动，已被 r2 取代（读取：`load_analysis_table(version="r1")`）。

"""
    anchor = "## 分析主表 `analysis_table_r1.parquet`"
    assert anchor in s
    s = s.replace(anchor, block + anchor + "（已被 r2 取代）", 1)
    rd.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
