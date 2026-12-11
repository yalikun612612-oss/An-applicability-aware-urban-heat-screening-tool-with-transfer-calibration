"""S06L E (data part): must-use text numbers, original-manuscript values, and the check against the reviewer's values.

Only reads registered outputs. Writes data/S06L_registry_part_core.csv and data/S06L_reviewer_value_check.csv.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from s06l_common import (DAT, ROOT, S01, S02, S03, S04R, STEP1, Registry, log_run, read_csv, rel)

T = "正文必用"


def main() -> None:
    t0 = time.time()
    R = Registry("core")
    chk = []  # (label, reviewer value, file value, compare precision)

    def must(label, reviewer, value, digits, **kw):
        R.v(value, target=T, **kw)
        chk.append({"项目": label, "审核方记录值": reviewer, "文件值（完整精度）": value,
                    "比较位数": digits, "来源文件": rel(kw["src"]), "来源中的列名或行": kw["loc"]})

    # grids
    f = S02 / "tables/S02_analysis_table_r2_verification.csv"
    d = read_csv(f)
    must("网格总数", 58202, int(d.loc[d.check == "rows", "value"].iloc[0]), 0, unit="格", meaning="1 km 网格总数",
         src=f, loc="check = rows / value")
    # cities
    f = S02 / "tables/S02_capacity_tiers_main.csv"
    d = read_csv(f)
    must("城市数", 11, int((d.city != "GBA total").sum()), 0, unit="城", meaning="研究区城市数（不含 GBA total 行的城市行计数）",
         src=f, loc="city 列，GBA total 以外的行数", typ="汇总")
    # predictors
    f = S02 / "tables/S02_B3_blockwise.csv"
    d = read_csv(f)
    must("预测变量数", 28, int(d.NFeat.max()), 0, unit="个", meaning="主模型预测变量数",
         src=f, loc="NFeat（Step 5 全部变量组）")
    # Moran
    f = STEP1 / "A1_main_fold_selection.json"
    j = json.loads(f.read_text(encoding="utf-8"))
    must("Moran's I 距离", 24, j["r_max_km"], 0, unit="km",
         meaning="Moran's I 首次 < 0.05 的 2 km 距离带上沿（三个结果变量取最大），20 km 块尺度的依据",
         src=f, loc="r_max_km")
    # P3 DayHeat city median R2 (nested selection, k = 5%)
    f = S03 / "tables/S03_A_protocol_selection.csv"
    d = read_csv(f)
    nest = json.loads(d.loc[(d.Outcome == "DayHeat") & (d.Step == "nested: median over cities"), "Detail"].iloc[0])
    must("DayHeat 城市中位 R²（P0）", 0.66, nest["R2_P0"], 2, unit="R²",
         meaning="DayHeat 跨城迁移 P0（不校准）城市中位 R²（嵌套选择，k = 5%）", src=f,
         loc="Outcome = DayHeat, Step = nested: median over cities, Detail.R2_P0")
    must("DayHeat 城市中位 R²（P3）", 0.78, nest["R2"], 2, unit="R²",
         meaning="DayHeat 跨城迁移 P3（收缩偏移校正）城市中位 R²（嵌套选择，k = 5%）", src=f,
         loc="Outcome = DayHeat, Step = nested: median over cities, Detail.R2")
    # clear-sky warm bias
    f = S02 / "tables/S02_F_clearsky_bias_by_city.csv"
    d = read_csv(f)
    must("晴空日偏热幅度", 1.30, d.loc[d.city_code == "GBA total", "tmax_valid_minus_all_degC"].iloc[0], 2, unit="°C",
         meaning="有效配对日的 ERA5-Land 日最高气温减全部日（全区）", src=f,
         loc="city_code = GBA total / tmax_valid_minus_all_degC")
    # IPW
    f = S03 / "tables/S03_E_ipw_truncation.csv"
    d = read_csv(f)
    g = d[(d.truncation_percentile == 99.0) & (d.city_code == "GBA total")].iloc[0]
    must("CmpFreq 全区均值（原版）", 9.72, g.mean_original_pct, 2, unit="%", meaning="CmpFreq 全区均值，未加权（P20 网格）",
         src=f, loc="truncation_percentile = 99, city_code = GBA total / mean_original_pct")
    must("CmpFreq 全区均值（IPW 99%）", 5.44, g.mean_ipw_pct, 2, unit="%", meaning="CmpFreq 全区均值，IPW（99% 截断）",
         src=f, loc="truncation_percentile = 99, city_code = GBA total / mean_ipw_pct")
    must("IPW 前后逐格排序 ρ", 0.991, g.spearman_vs_original, 3, unit="ρ",
         meaning="IPW（99%）与原版 CmpFreq 的逐格 Spearman ρ（全区）", src=f,
         loc="truncation_percentile = 99, city_code = GBA total / spearman_vs_original")
    # Landsat
    f = S02 / "tables/S02_G_cross_section_agreement.csv"
    d = read_csv(f)
    must("Landsat 横截面 r", 0.889, d.loc[d.city_code == "GBA total", "pearson"].iloc[0], 3, unit="r",
         meaning="各网格 Landsat 平均异常与 DayHeat（Q2）的横截面 Pearson r（全区）", src=f,
         loc="city_code = GBA total / pearson")
    f = S02 / "tables/S02_G_scene_agreement_summary.csv"
    d = read_csv(f)
    must("Landsat 逐景中位 r", 0.78, d.loc[d.city_code == "GBA total", "median_pearson"].iloc[0], 2, unit="r",
         meaning="城市-景 Landsat 与 MODIS 异常值 Pearson r 的中位数（71 个城市-景）", src=f,
         loc="city_code = GBA total / median_pearson")
    # A class and stable subset
    f = S03 / "tables/S03_C_stability.csv"
    d = read_csv(f)
    g = d[(d.level == "stability of main-setting A grids") & (d.city == "GBA total")].iloc[0]
    must("A 类网格数", 1153, int(g.n_A_main), 0, unit="格", meaning="主设定下理由代码 A（可以行动）的网格数", src=f,
         loc="level = stability of main-setting A grids, city = GBA total / n_A_main")
    must("稳定子集网格数", 718, int(g["stable_ge_0.8"]), 0, unit="格", meaning="A 类中 27 种设定下入选比例 ≥ 0.8 的网格数",
         src=f, loc="level = stability of main-setting A grids, city = GBA total / stable_ge_0.8")
    # workflows
    f = S03 / "tables/S03_D_workflow_comparison.csv"
    d = read_csv(f)
    for w, lab in [("W1 hotspots", "W1"), ("W2 demand-supply mismatch", "W2")]:
        val = d[(d.section == "selected-set profile") & (d.workflow == w) & (d.key == "share cap_main_share = 0")].value.iloc[0]
        must(f"{lab} 选中网格容量为 0 的比例", 0.90, val, 2, unit="比例", meaning=f"{lab} 选中网格中容量主口径为 0 的比例",
             src=f, loc=f"section = selected-set profile, workflow = {w}, key = share cap_main_share = 0")
    val = d[(d.section == "pairwise Jaccard") & (d.workflow == "W3 demand-feasibility composite")
            & (d.key == "W4 reason codes (A)")].value.iloc[0]
    must("W3 与 W4 的 Jaccard", 0.79, val, 2, unit="Jaccard", meaning="W3（需求-可行性合成）与 W4（理由代码 A）选中网格的 Jaccard",
         src=f, loc="section = pairwise Jaccard, workflow = W3 demand-feasibility composite, key = W4 reason codes (A)")
    # S04R (registered outputs only; labels kept)
    f = S04R / "tables/S04R_brief_K6_check.csv"
    d = read_csv(f)
    for r, rv in [("M1", 15), ("M2", 14)]:
        must(f"K6 {r} 通过数", rv, int(d.loc[d.rater == r, "Passed"].iloc[0]), 0, unit="格（共 20）",
             meaning=f"判读员 {r} 检验方格通过数（K6，质量计算）", src=f, loc=f"rater = {r} / Passed")
    f = S04R / "tables/S04R_brief_K4_agreement.csv"
    d = read_csv(f).iloc[0]
    lab = "（顺序违规计算，只作描述，D-45③）"
    for c, rv, m in [("WeightedKappa_V", 0.163, "V 类等级两人加权 κ"), ("CI_low", 0.033, "加权 κ 的 95% bootstrap 下限"),
                     ("CI_high", 0.310, "加权 κ 的 95% bootstrap 上限")]:
        must(f"K4 {c}", rv, d[c], 3, unit="κ", meaning=m + lab, src=f, loc=c)
    f = S04R / "tables/S04R_brief_K1_K5.csv"
    d = read_csv(f)
    g = d[d.Subset == "全部 393 格"].iloc[0]
    for r, rv in [("M1", 0.969), ("M2", 0.958)]:
        must(f"K1 {r}", rv, g[f"K1_L0_NoIdle_{r}"], 3, unit="比例",
             meaning=f"判读员 {r} 的 L0 层无闲置地比例（K1 描述值）{lab}", src=f,
             loc=f"Subset = 全部 393 格 / K1_L0_NoIdle_{r}")

    # ---- values written in the task book's table B (T5) — checked here, registered with T5 in s06l_2
    f = S02 / "tables/S02_capacity_tiers_main.csv"
    d = read_csv(f).set_index("city").loc["GBA total"]
    for col, rv, k, lab in [("theoretical_envelope_wc_builtbare_km2", 8538.8, 1, "T5 理论包络（WorldCover built+bare）"),
                            ("osm_proxy_upper_dedup_km2", 977.8, 1, "T5 OSM 去重版上限"),
                            ("capacity_main_km2", 328.74, 2, "T5 容量主口径")]:
        chk.append({"项目": lab, "审核方记录值": rv, "文件值（完整精度）": d[col], "比较位数": k, "来源文件": rel(f),
                    "来源中的列名或行": f"city = GBA total / {col}"})

    # ---- original-manuscript values (撤下或更正)
    tex = ROOT / "04_Manuscript/R1_source/main/main.tex"
    orig = [
        (0.895, "R²", "原稿：DayHeat “空间”五折 CV R²（实为按 grid_id 哈希的随机折，34 变量）；更正依据 D-03", "main.tex 第 200、355 行"),
        (0.924, "R²", "原稿：NightHeat “空间”五折 CV R²（实为随机折）；更正依据 D-03", "main.tex 第 200、355 行"),
        (0.871, "R²", "原稿：CmpFreq “空间”五折 CV R²（实为随机折）；更正依据 D-03", "main.tex 第 200、268、355、427 行"),
        (884.05, "km²", "原稿：OSM 可行容量代理（未做几何去重）；更正依据 D-17（改为去重版上限与 min 主口径）", "main.tex 第 200、377、409、435、443 行"),
        (26137.6, "km²", "原稿：理论非绿包络（Dynamic World 2024）；更正依据 D-17（改用 WorldCover built+bare）", "main.tex 第 200、377 行"),
    ]
    for val, unit, m, loc in orig:
        R.v(val, unit, m, tex, loc, "原稿值", typ="原值")
    f = S01 / "tables/S01_capacity_tiers.csv"
    d = read_csv(f)
    g = d[d.city == "GBA total"].iloc[0]
    R.v(g.tier1_osm_proxy_original_km2, "km²", "原稿值复现：OSM 可行容量代理（原方法，全区）；更正依据 D-17", f,
        "city = GBA total / tier1_osm_proxy_original_km2", "原稿值")
    R.v(g.tier0_theoretical_envelope_km2, "km²", "原稿值复现：理论非绿包络（DW 2024，全区）；更正依据 D-17", f,
        "city = GBA total / tier0_theoretical_envelope_km2", "原稿值")

    R.save()
    c = pd.DataFrame(chk)

    def same(r):
        a, b, k = float(r["审核方记录值"]), float(r["文件值（完整精度）"]), int(r["比较位数"])
        if "容量为 0" in r["项目"]:  # reviewer wrote "约 90%": accept within ±1 percentage point
            return abs(b - a) <= 0.01
        return round(b, k) == round(a, k)

    c["一致"] = c.apply(same, axis=1)
    c.to_csv(DAT / "S06L_reviewer_value_check.csv", index=False, encoding="utf-8-sig")
    print(c[["项目", "审核方记录值", "文件值（完整精度）", "一致"]].to_string(index=False))
    log_run("S06L-E core", "s06l_1_registry_core.py", t0, f"{len(R.rows)} records; mismatches {int((~c['一致']).sum())}")


if __name__ == "__main__":
    main()
