"""S06L B + C: main tables T1–T5 and supplementary tables S-T1–S-T11.

Read / filter / merge / round / tabulate only. Medians over cities and counts over the analysis table are marked
“汇总” in the registry. Writes tables/S06L_<name>.csv (full precision) and .md (task-book rounding), and
data/S06L_registry_part_tables.csv.
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd

from s06l_common import (CITY_EN, CITY_ORDER, DAT, PROJECT, ROOT, S01, S02, S03, S04R, STEP1, TAB, Registry,
                         f_3, f_area, f_n, f_pct, f_pp, f_r2, f_t, log_run, read_csv, rel, to_md)
import data_access as da  # noqa: E402  (path set by s06l_common)

R = Registry("tables")
OUTCOMES = ["DayHeat", "NightHeat", "CmpFreq"]
UNIT = {"DayHeat": "°C", "NightHeat": "°C", "CmpFreq": "pp"}
FMT_ERR = {"DayHeat": f_t, "NightHeat": f_t, "CmpFreq": f_pp}
D45 = "顺序违规计算，只作描述（D-45③）"
# copy of Step1 r1_common.GROUPS (= S02 s02_b_reliability_q2.GROUPS); checked against data_access.FEATURES28 below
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
assert sum(GROUPS.values(), []) == da.FEATURES28


def write_parts(name: str, title: str, parts: list[tuple[str, pd.DataFrame, pd.DataFrame]], notes: list[str]):
    """Multi-part table: one CSV (Part column) + one MD with one sub-table per part."""
    full = pd.concat([p[1].assign(Part=p[0])[["Part"] + list(p[1].columns)] for p in parts], ignore_index=True)
    full.to_csv(TAB / f"S06L_{name}.csv", index=False, encoding="utf-8-sig")
    md = [f"# {title}", ""] + [f"- {n}" for n in notes] + [""]
    for sub, _, m in parts:
        md.append(to_md(m, sub).replace("# ", "## ", 1))
    (TAB / f"S06L_{name}.md").write_text("\n".join(md), encoding="utf-8")


def write_one(name, title, full, md, notes):
    full.to_csv(TAB / f"S06L_{name}.csv", index=False, encoding="utf-8-sig")
    (TAB / f"S06L_{name}.md").write_text(to_md(md, title, notes), encoding="utf-8")


# ============================================================================= T1
def t1():
    tg = "T1"
    f_ver = S02 / "tables/S02_analysis_table_r2_verification.csv"
    ver = read_csv(f_ver).set_index("check")
    at_path = ROOT / da.PATHS["shared"]["analysis_table_r2"]
    at = da.load_analysis_table(["grid_id", "p20_flag", "cmpfreq_q2_frac", "day_support_flag", "night_support_flag"])
    n_day = R.v(int(ver.loc["dayheat_q2_c non-missing (valid days >= 20)", "value"]), "格", "DayHeat（Q2）有效网格数（有效日 ≥ 20）",
                f_ver, "check = dayheat_q2_c non-missing (valid days >= 20) / value", tg)
    n_night = R.v(int(ver.loc["nightheat_q2_c non-missing (valid days >= 20)", "value"]), "格", "NightHeat（Q2）有效网格数（有效日 ≥ 20）",
                  f_ver, "check = nightheat_q2_c non-missing (valid days >= 20) / value", tg)
    low_day = R.v(int(ver.loc["day_support_flag false", "value"]), "格", "DayHeat 低支持网格数（有效日 < 20，含 0 天）",
                  f_ver, "check = day_support_flag false / value", tg)
    low_night = R.v(int(ver.loc["night_support_flag false", "value"]), "格", "NightHeat 低支持网格数（有效日 < 20，含 0 天）",
                    f_ver, "check = night_support_flag false / value", tg)
    n_cmp = R.v(int(at.p20_flag.sum()), "格", "CmpFreq（Q2-P20）有效网格数（有效配对 ≥ 20）", at_path,
                "p20_flag 为真的行数（经 data_access.load_analysis_table）", tg, "汇总")
    low_cmp = R.v(int((~at.p20_flag.astype(bool)).sum()), "格", "CmpFreq 低支持网格数（有效配对 < 20）", at_path,
                  "p20_flag 为假的行数（经 data_access.load_analysis_table）", tg, "汇总")
    assert n_cmp == int(at.cmpfreq_q2_frac.notna().sum())
    total = R.v(int(ver.loc["rows", "value"]), "格", "网格总数", f_ver, "check = rows / value", tg)
    out = pd.DataFrame([
        {"Outcome": "DayHeat", "Column": "dayheat_q2_c", "Unit": "°C",
         "Definition": "2018–2022 年 5–9 月白天地表热异常：网格 Q2 LST 减同城同日建成占比 ≥ 0.10 网格的 Q2 LST 中位数，取多年均值",
         "Quality": "Q2（原生 QA 位筛选）；有效观测日 ≥ 20", "ValidGrids": n_day, "LowSupportGrids": low_day},
        {"Outcome": "NightHeat", "Column": "nightheat_q2_c", "Unit": "°C",
         "Definition": "同上，夜间 LST", "Quality": "Q2；有效观测日 ≥ 20", "ValidGrids": n_night, "LowSupportGrids": low_night},
        {"Outcome": "CmpFreq", "Column": "cmpfreq_q2_frac", "Unit": "比例（×100 为 %）",
         "Definition": "Q2 晴空昼夜配对日中，白天与夜间 LST 同时超过城市 × 日序 P90 阈值（2003–2012）的日数占比（条件频率）",
         "Quality": "Q2；有效配对 ≥ 20（P20）", "ValidGrids": n_cmp, "LowSupportGrids": low_cmp},
    ])
    out["TotalGrids"] = total
    md1 = out.assign(ValidGrids=out.ValidGrids.map(f_n), LowSupportGrids=out.LowSupportGrids.map(f_n),
                     TotalGrids=out.TotalGrids.map(f_n))
    md1.columns = ["结果变量", "列名", "单位", "定义", "质量口径", "有效网格数", "低支持网格数", "网格总数"]

    # predictors by group; sources from the raw-data manifest column schemas
    f_raw = PROJECT / "Submission_Package/9_Manifest_Or_Log/raw_data_manifest.csv"
    raw = pd.read_csv(f_raw, encoding="utf-8-sig")
    schema_col = [c for c in raw.columns if raw[c].astype(str).str.contains("grid_id:VARCHAR").any()][0]
    src_of = {}
    for _, r in raw.iterrows():
        cols = {c.split(":")[0].strip() for c in str(r[schema_col]).split(";")}
        for v in da.FEATURES28:
            base = re.sub(r"_mean_2018_2022$", "", v)
            if v in cols or base in cols:
                src_of.setdefault(v, r.iloc[0])
    groups = {"terrain": "地形", "blue_green": "蓝绿组成", "built_morphology": "建成形态", "lcz": "局地气候区（LCZ）",
              "nightlight": "夜间灯光"}
    f_b3 = S02 / "tables/S02_B3_blockwise.csv"
    rows = []
    for g, zh in groups.items():
        vs = GROUPS[g]
        srcs = sorted({src_of.get(v, "未在原始数据清单中直接列出（派生列）") for v in vs})
        rows.append({"Group": g, "GroupName": zh, "NVars": len(vs), "Variables": ", ".join(vs), "SourceData": "; ".join(srcs)})
    pr = pd.DataFrame(rows)
    b3 = read_csv(f_b3)
    o1 = b3[(b3.Outcome == "DayHeat") & (b3.Order == "Order1_main")].set_index("AddedGroup").NFeat
    cum = 0
    for g in groups:
        n = int(pr.loc[pr.Group == g, "NVars"].iloc[0])
        cum += n
        assert int(o1[g]) == cum
        R.v(n, "个", f"预测变量组 {g} 的变量数", f_b3, f"Outcome = DayHeat, Order1_main, AddedGroup = {g} / NFeat 增量", tg, "汇总")
    R.v(int(pr.NVars.sum()), "个", "预测变量总数", f_b3, "NFeat（Step 5）", tg)
    f_da = ROOT / "02_Code/common/data_access.py"
    era5 = pd.DataFrame([{"Group": "ERA5 城市常数（已去掉，D-04）", "GroupName": "—", "NVars": len(da.ERA5_COLUMNS),
                          "Variables": ", ".join(da.ERA5_COLUMNS), "SourceData": "ERA5-Land（每城一个值）"}])
    R.v(len(da.ERA5_COLUMNS), "个", "已从主模型去掉的 ERA5 城市常数变量数（D-04）", f_da, "ERA5_COLUMNS", tg, "汇总")
    pr = pd.concat([pr, era5], ignore_index=True)
    md2 = pr.copy()
    md2.columns = ["组", "组名", "变量数", "变量", "来源数据"]
    write_parts("T1_data_and_indicators", "T1 数据与指标",
                [("A 结果变量", out, md1), ("B 预测变量（28 个，按组）", pr, md2)],
                ["三个结果变量统一为 Q2 质量口径（D-16）；低支持网格不作建模目标。",
                 "来源数据按 `Submission_Package/9_Manifest_Or_Log/raw_data_manifest.csv` 中各数据集的列清单匹配。",
                 "原稿的 34 个预测变量中有 6 个 ERA5 城市常数变量，已去掉（D-04）；末行列出这 6 个变量。"])


# ============================================================================= T2
def t2():
    tg = "T2"
    f1 = S02 / "tables/S02_B1_validation_ladder.csv"
    f2 = STEP1 / "A2_validation_ladder.csv"
    b1 = read_csv(f1)
    a2 = read_csv(f2)
    tiers = {"Random 5-fold": "随机五折", "10 km block 5-fold": "10 km 块", "20 km block 5-fold": "20 km 块（主折）",
             "Leave-one-city-out": "LOCO"}
    rows = []
    for o in OUTCOMES:
        for v, zh in tiers.items():
            if o == "CmpFreq":
                src, d = f2, a2[(a2.Outcome == o) & (a2.Validation == v) & (a2.Algorithm == "HGB") & (a2.PredictorSet == 28)]
                loc = f"Outcome = CmpFreq, Validation = {v}, PredictorSet = 28, Algorithm = HGB"
            else:
                src, d = f1, b1[(b1.Outcome == o) & (b1.Validation == v) & (b1.Algorithm == "HGB")]
                loc = f"Outcome = {o}, Validation = {v}, Algorithm = HGB"
            r = d.iloc[0]
            rows.append({"Outcome": o, "Validation": v, "ValidationZh": zh, "Algorithm": "HGB",
                         "R2": R.v(r.R2, "R²", f"{o} {zh} 验证 R²（HGB）", src, loc + " / R2", tg),
                         "RMSE": R.v(r.RMSE, UNIT[o], f"{o} {zh} 验证 RMSE（HGB）", src, loc + " / RMSE", tg),
                         "N": R.v(int(r.N), "格", f"{o} {zh} 验证样本数", src, loc + " / N", tg)})
    t = pd.DataFrame(rows)
    # nested selection
    f3, f4 = S02 / "tables/S02_B2_nested_summary.csv", STEP1 / "A2_nested_summary.csv"
    sel = {}
    for o in OUTCOMES:
        src = f4 if o == "CmpFreq" else f3
        r = read_csv(src).set_index("Outcome").loc[o]
        votes = json.loads(str(r.Votes).replace("'", '"'))
        sel[o] = R.v(int(votes.get("HGB", 0)), "次（共 5 个外层折）", f"{o} 嵌套算法选择中 HGB 入选次数", src,
                     f"Outcome = {o} / Votes", tg)
    t["HGB_selected_of_5"] = t.Outcome.map(sel)
    j = json.loads((STEP1 / "A1_main_fold_selection.json").read_text(encoding="utf-8"))
    R.v(j["r_max_km"], "km", "20 km 主折块尺度依据：Moran's I 自相关距离（三个结果变量取最大）",
        STEP1 / "A1_main_fold_selection.json", "r_max_km", tg)
    for o, k in j["r_km_by_outcome"].items():
        R.v(k, "km", f"{o} 残差 Moran's I 首次 < 0.05 的距离", STEP1 / "A1_main_fold_selection.json",
            f"r_km_by_outcome.{o}", tg)
    t["Note"] = np.where(t.Validation == "20 km block 5-fold",
                         f"块尺度依据：Moran's I 自相关距离 {j['r_max_km']:.0f} km（Step1 A1）", "")
    t["Source"] = np.where(t.Outcome == "CmpFreq", rel(f2), rel(f1))
    md = pd.DataFrame({"结果变量": t.Outcome, "验证": t.ValidationZh, "R²": t.R2.map(f_r2),
                       "RMSE": [FMT_ERR[o](x) for o, x in zip(t.Outcome, t.RMSE)],
                       "单位": t.Outcome.map(UNIT), "N": t.N.map(f_n), "HGB 入选（/5）": t.HGB_selected_of_5, "注": t.Note})
    write_one("T2_validation_ladder", "T2 验证阶梯（28 个预测变量，HGB）", t, md,
              ["DayHeat、NightHeat 为 Q2 主结果（S02 B1、B2）；CmpFreq 取 Step1 A2（28 变量，S02 未重跑 CmpFreq）。",
               "CmpFreq 的 RMSE 单位为百分点（pp）。"])


# ============================================================================= T3
def t3():
    tg = "T3"
    f = S03 / "tables/S03_A_protocol_by_city.csv"
    a = read_csv(f)
    rows = []
    main = {"DayHeat": "P3", "NightHeat": "P3", "CmpFreq": "不可迁移（D-30）"}
    for o in OUTCOMES:
        for p in ["P0", "P1", "P2", "P3", "P4"]:
            d = a[(a.Outcome == o) & (a.Protocol == p) & (a.k == 5) & (a.City != "macau")]
            assert len(d) == 10 and d.R2_mean.notna().all()
            loc = f"Outcome = {o}, Protocol = {p}, k = 5, City ≠ macau（10 城）"
            rows.append({"Outcome": o, "Protocol": p, "k_pct": 5, "NCities": len(d),
                         "CityMedianR2": R.v(d.R2_mean.median(), "R²", f"{o} {p} 跨城迁移城市中位 R²（k = 5%）", f,
                                             loc + " / R2_mean 的中位数", tg, "汇总"),
                         "CityMedianBias": R.v(d.Bias_mean.median(), UNIT[o], f"{o} {p} 跨城迁移城市中位偏差（预测 − 观测，k = 5%）",
                                               f, loc + " / Bias_mean 的中位数", tg, "汇总"),
                         "MainProtocol": "主协议" if main[o] == p else ""})
        m = a[(a.Outcome == o) & (a.Protocol == "P0") & (a.k == 0) & (a.City == "macau")].iloc[0]
        rows.append({"Outcome": o, "Protocol": "澳门（LOCO，k = 0）", "k_pct": 0, "NCities": 1,
                     "CityMedianR2": R.v(m.R2_mean, "R²", f"{o} 澳门 LOCO R²（块数不足，P1–P4 不适用）", f,
                                         f"Outcome = {o}, Protocol = P0, k = 0, City = macau / R2_mean", tg),
                     "CityMedianBias": R.v(m.Bias_mean, UNIT[o], f"{o} 澳门 LOCO 偏差", f,
                                           f"Outcome = {o}, Protocol = P0, k = 0, City = macau / Bias_mean", tg),
                     "MainProtocol": "单独标注：块数不足，P1–P4 不适用"})
    t = pd.DataFrame(rows)
    for o in OUTCOMES:
        if o == "CmpFreq":
            t.loc[(t.Outcome == o) & t.Protocol.str.startswith("P"), "MainProtocol"] = "判为不可迁移（D-30）"
    md = pd.DataFrame({"结果变量": t.Outcome, "协议": t.Protocol, "城市数": t.NCities, "城市中位 R²": t.CityMedianR2.map(f_r2),
                       "城市中位偏差": [FMT_ERR[o](x) for o, x in zip(t.Outcome, t.CityMedianBias)],
                       "单位": t.Outcome.map(UNIT), "注": t.MainProtocol})
    write_one("T3_transfer_protocols", "T3 跨城迁移（P0–P4，k = 5%）", t, md,
              ["城市中位数取 10 个城市（不含澳门）各自 5 次重复的均值后的中位数；偏差 = 预测 − 观测。",
               "主协议：DayHeat、NightHeat 为 P3；CmpFreq 判为不可迁移（D-30）。澳门只有 LOCO 结果，单独列出。"])


# ============================================================================= T4
def t4():
    tg = "T4"
    f = S03 / "tables/S03_C_reason_codes_by_city.csv"
    d = read_csv(f).set_index("city").loc["GBA total"]
    names = {"N": "需求不高", "G": "已较绿", "O": "需补观测", "X": "地面无机会", "U": "响应不确定", "A": "可以行动"}
    rows = []
    for c, zh in names.items():
        rows.append({"Section": "理由代码", "Item": f"{c} {zh}",
                     "Grids": R.v(int(d[f"n_{c}"]), "格", f"理由代码 {c}（{zh}）网格数（全区，主设定）", f, f"city = GBA total / n_{c}", tg),
                     "Share": R.v(d[f"share_{c}"], "比例", f"理由代码 {c}（{zh}）网格占比（全区）", f, f"city = GBA total / share_{c}", tg),
                     "Value": np.nan})
    rows.append({"Section": "理由代码", "Item": "合计", "Grids": R.v(int(d.grids), "格", "理由代码合计网格数", f, "city = GBA total / grids", tg),
                 "Share": 1.0, "Value": np.nan})
    f2 = S03 / "tables/S03_C_stability.csv"
    s = read_csv(f2)
    g = s[(s.level == "stability of main-setting A grids") & (s.city == "GBA total")].iloc[0]
    nA = int(g.n_A_main)
    for col, zh in [("stable_ge_0.8", "稳定入选（27 种设定中入选比例 ≥ 0.8）"), ("marginal_0.2_0.8", "边缘（0.2–0.8）"),
                    ("rare_lt_0.2", "极少（< 0.2）")]:
        n = R.v(int(g[col]), "格", f"A 类中{zh}的网格数", f2, f"level = stability of main-setting A grids, city = GBA total / {col}", tg)
        rows.append({"Section": "A 类稳定度", "Item": zh, "Grids": n,
                     "Share": R.v(n / nA, "比例", f"A 类中{zh}的比例", f2, f"{col} / n_A_main", tg, "汇总"), "Value": np.nan})
    f3 = S03 / "tables/S03_D_workflow_comparison.csv"
    w = read_csv(f3)
    wf = {"W1 hotspots": "W1 只看热点", "W2 demand-supply mismatch": "W2 需求-供给错配",
          "W3 demand-feasibility composite": "W3 需求-可行性合成", "W4 reason codes (A)": "W4 理由代码（本文）"}
    for k, zh in wf.items():
        p = w[(w.section == "selected-set profile") & (w.workflow == k)].set_index("key").value
        n = R.v(int(p["N"]), "格", f"{zh} 选中网格数", f3, f"section = selected-set profile, workflow = {k}, key = N", tg)
        rows.append({"Section": "流程对比：选中网格中容量为 0 的比例", "Item": zh, "Grids": n,
                     "Share": R.v(p["share cap_main_share = 0"], "比例", f"{zh} 选中网格中容量主口径为 0 的比例", f3,
                                  f"section = selected-set profile, workflow = {k}, key = share cap_main_share = 0", tg),
                     "Value": np.nan})
    jac = w[(w.section == "pairwise Jaccard") & (w.workflow == "W3 demand-feasibility composite") & (w.key == "W4 reason codes (A)")].value.iloc[0]
    rows.append({"Section": "流程对比", "Item": "W3 与 W4 的 Jaccard 指数", "Grids": np.nan, "Share": np.nan,
                 "Value": R.v(jac, "Jaccard", "W3 与 W4 选中网格的 Jaccard 指数", f3,
                              "section = pairwise Jaccard, workflow = W3 demand-feasibility composite, key = W4 reason codes (A)", tg)})
    t = pd.DataFrame(rows)
    md = pd.DataFrame({"部分": t.Section, "项目": t.Item, "网格数": t.Grids.map(f_n), "占比": t.Share.map(f_pct),
                       "指数": t.Value.map(f_3)})
    write_one("T4_screening_reason_codes", "T4 筛选与理由代码（主设定 D-main / 0.75 / 0.25）", t, md,
              ["理由代码占比的分母为全部 58,202 格；稳定度占比的分母为主设定 A 类网格数。",
               "W1–W4 各取 1,153 格（主设定 A 类数）。"])


# ============================================================================= T5
def t5():
    tg = "T5"
    f = S02 / "tables/S02_capacity_tiers_main.csv"
    d = read_csv(f).set_index("city")
    tiers = [("theoretical_envelope_wc_builtbare_km2", "理论包络",
              "WorldCover 2021 built + bare 面积（每格 built_cover_share + bare_share，截断到 [0, 1]）"),
             ("osm_proxy_upper_dedup_km2", "OSM 代理上限（去重版）",
              "OSM 可转化软质地类按几何去重后的面积；含已有植被的软质地类，作为上限报告"),
             ("capacity_main_km2", "容量主口径", "每格 min(OSM 去重版可转化比例, built + bare) × 网格面积（D-17）")]
    rows = []
    for col, zh, de in tiers:
        r = {"Tier": zh, "Definition": de}
        for c in ["GBA total"] + CITY_ORDER:
            r[CITY_EN[c]] = R.v(d.loc[c, col], "km²", f"{zh}（{CITY_EN[c]}）", f, f"city = {c} / {col}", tg)
        rows.append(r)
    t = pd.DataFrame(rows)
    ng = R.v(int(d.loc["GBA total", "grids_capacity_main_gt0"]), "格", "容量主口径 > 0 的网格数（全区）", f,
             "city = GBA total / grids_capacity_main_gt0", tg)
    nc = R.v(int(d.loc["GBA total", "grids_conflict_dedup_gt_builtbare"]), "格", "去重 OSM > built+bare 的冲突网格数（全区）", f,
             "city = GBA total / grids_conflict_dedup_gt_builtbare", tg)
    md = t.copy()
    md.columns = ["层", "定义"] + list(t.columns[2:])
    for c in md.columns[2:]:
        md[c] = md[c].map(f_area)
    write_one("T5_capacity_tiers", "T5 容量的三层口径（km²）", t, md,
              [f"容量主口径 > 0 的网格 {ng:,} 个；去重 OSM > built+bare 的冲突网格 {nc:,} 个（全区）。",
               "原稿值（26,137.6 km²、884.05 km²）见数字清单“原稿值”，更正依据 D-17。"])


# ============================================================================= S-T1
def st1():
    tg = "S-T1"
    f1, f2 = S02 / "tables/S02_B3_blockwise.csv", STEP1 / "A3_blockwise.csv"
    d = pd.concat([read_csv(f1).assign(src=str(f1)), read_csv(f2).query("Outcome == 'CmpFreq'").assign(src=str(f2))])
    rows = []
    for _, r in d.iterrows():
        src = f1 if r.src == str(f1) else f2
        loc = f"Outcome = {r.Outcome}, Order = {r.Order}, Step = {r.Step}"
        rows.append({"Outcome": r.Outcome, "Order": r.Order, "Step": int(r.Step), "AddedGroup": r.AddedGroup, "NFeat": int(r.NFeat),
                     "R2": R.v(r.R2, "R²", f"{r.Outcome} 分块第 {int(r.Step)} 步（{r.Order}，加入 {r.AddedGroup}）R²", src, loc + " / R2", tg),
                     "DeltaR2": R.v(r.DeltaR2, "ΔR²", f"{r.Outcome} 加入 {r.AddedGroup} 的 ΔR²（{r.Order}）", src, loc + " / DeltaR2", tg),
                     "Source": rel(src)})
    t = pd.DataFrame(rows)
    md = pd.DataFrame({"结果变量": t.Outcome, "顺序": t.Order.map({"Order1_main": "蓝绿第 2 位加入", "Order2_bluegreen_last": "蓝绿最后加入"}),
                       "步": t.Step, "加入组": t.AddedGroup, "变量数": t.NFeat, "R²": t.R2.map(f_r2), "ΔR²": t.DeltaR2.map(f_r2)})
    write_one("ST1_blockwise_delta_r2", "S-T1 分块变量组 ΔR²（20 km 主折，HGB）", t, md,
              ["DayHeat、NightHeat：S02 B3（Q2）；CmpFreq：Step1 A3。"])


# ============================================================================= S-T2
def st2():
    tg = "S-T2"
    f1, f2 = S02 / "tables/S02_B4_loco_by_city.csv", STEP1 / "A4_loco_final_by_city.csv"
    rows = []
    for _, r in read_csv(f1).iterrows():
        rows.append((r, f1))
    for _, r in read_csv(f2).query("Outcome == 'CmpFreq'").iterrows():
        rows.append((r, f2))
    out = []
    for r, src in rows:
        loc = f"Outcome = {r.Outcome}, City = {r.City}"
        city = CITY_EN.get(r.City, "Pooled OOF")
        out.append({"Outcome": r.Outcome, "City": city, "N": R.v(int(r.N), "格", f"{r.Outcome} LOCO {city} 网格数", src, loc + " / N", tg),
                    "R2": R.v(r.R2, "R²", f"{r.Outcome} LOCO {city} R²", src, loc + " / R2", tg),
                    "RMSE": R.v(r.RMSE, UNIT[r.Outcome], f"{r.Outcome} LOCO {city} RMSE", src, loc + " / RMSE", tg),
                    "Bias": R.v(r.Bias, UNIT[r.Outcome], f"{r.Outcome} LOCO {city} 偏差（预测 − 观测）", src, loc + " / Bias", tg),
                    "Note": "澳门：样本少，单独说明" if r.City == "macau" else "", "Source": rel(src)})
    t = pd.DataFrame(out)
    md = pd.DataFrame({"结果变量": t.Outcome, "城市": t.City, "N": t.N.map(f_n), "R²": t.R2.map(f_r2),
                       "RMSE": [FMT_ERR[o](x) for o, x in zip(t.Outcome, t.RMSE)],
                       "偏差": [FMT_ERR[o](x) for o, x in zip(t.Outcome, t.Bias)], "单位": t.Outcome.map(UNIT), "注": t.Note})
    write_one("ST2_loco_by_city", "S-T2 逐城 LOCO（HGB，28 变量）", t, md,
              ["DayHeat、NightHeat：S02 B4（Q2）；CmpFreq：Step1 A4（S03 A 核对重新生成的 LOCO 与之一致，最大差 5.6 × 10⁻¹⁷）。",
               "偏差 = 预测 − 观测。"])


# ============================================================================= S-T3
def st3():
    tg = "S-T3"
    f = S03 / "tables/S03_B_conformal_coverage.csv"
    d = read_csv(f).query("Method == 'absolute'")
    out = []
    for _, r in d.iterrows():
        city = CITY_EN.get(r.City, "Pooled")
        loc = f"Outcome = {r.Outcome}, Protocol = {r.Protocol}, k = {r.k}, Method = absolute, City = {r.City}"
        out.append({"Outcome": r.Outcome, "Protocol": r.Protocol, "k_pct": int(r.k), "City": city,
                    "Coverage": R.v(r.coverage_mean, "比例", f"{r.Outcome} 90% 预测区间覆盖率（{city}，k = {r.k}%）", f, loc + " / coverage_mean", tg),
                    "CoverageMin": R.v(r.coverage_min, "比例", f"{r.Outcome} 覆盖率 5 次重复最小值（{city}，k = {r.k}%）", f, loc + " / coverage_min", tg),
                    "CoverageMax": R.v(r.coverage_max, "比例", f"{r.Outcome} 覆盖率 5 次重复最大值（{city}，k = {r.k}%）", f, loc + " / coverage_max", tg),
                    "MeanHalfWidth": R.v(r.mean_halfwidth, UNIT[r.Outcome], f"{r.Outcome} 区间平均半宽（{city}，k = {r.k}%）", f, loc + " / mean_halfwidth", tg),
                    "Below085": bool(r["coverage_below_0.85"])})
    t = pd.DataFrame(out)
    md = pd.DataFrame({"结果变量": t.Outcome, "协议": t.Protocol, "k": t.k_pct.astype(str) + "%", "城市": t.City,
                       "覆盖率": t.Coverage.map(f_pct), "范围": t.CoverageMin.map(f_pct) + "–" + t.CoverageMax.map(f_pct),
                       "平均半宽": [FMT_ERR[o](x) for o, x in zip(t.Outcome, t.MeanHalfWidth)], "单位": t.Outcome.map(UNIT),
                       "< 85%": np.where(t.Below085, "是", "")})
    write_one("ST3_prediction_interval_coverage", "S-T3 跨城 90% 预测区间覆盖率（绝对半宽版，D-31）", t, md,
              ["名义覆盖率 90%；覆盖率为 5 次重复的均值。澳门块数不足，不适用。",
               "所用协议：DayHeat、NightHeat 为 P3，CmpFreq 为 P4（S03 A 各结局在 10 城上的选择）。"])


# ============================================================================= S-T4
def st4():
    tg = "S-T4"
    f1, f2 = S02 / "tables/S02_B6_domain_error_spearman.csv", STEP1 / "A5_domain_error_spearman.csv"
    d = pd.concat([read_csv(f1).assign(src=str(f1)), read_csv(f2).query("Outcome == 'CmpFreq'").assign(src=str(f2))])
    out = []
    for _, r in d.iterrows():
        src = f1 if r.src == str(f1) else f2
        loc = f"Outcome = {r.Outcome}, ErrorSource = {r.ErrorSource}"
        out.append({"Outcome": r.Outcome, "ErrorSource": r.ErrorSource,
                    "N": R.v(int(r.N), "格", f"{r.Outcome} 适用域-误差检验样本数（{r.ErrorSource}）", src, loc + " / N", tg),
                    "SpearmanRho": R.v(r.Spearman_DomainPct_AbsErr, "ρ", f"{r.Outcome} 适用域距离百分位与 |误差| 的 Spearman ρ（{r.ErrorSource}）",
                                       src, loc + " / Spearman_DomainPct_AbsErr", tg), "Source": rel(src)})
    t = pd.DataFrame(out)
    md = pd.DataFrame({"结果变量": t.Outcome, "误差来源": t.ErrorSource.map({"LOCO": "LOCO", "Block20km_CV": "20 km 块 CV"}),
                       "N": t.N.map(f_n), "Spearman ρ": t.SpearmanRho.map(f_3)})
    write_one("ST4_appdomain_error_spearman", "S-T4 适用域与误差的 Spearman ρ", t, md,
              ["DayHeat、NightHeat：S02 B6（Q2）；CmpFreq：Step1 A5。适用域类别沿用 Step1 A5。"])


# ============================================================================= S-T5
def st5():
    tg = "S-T5"
    f1 = S02 / "tables/S02_F_clearsky_bias_by_city.csv"
    a = read_csv(f1)
    p1 = []
    for _, r in a.iterrows():
        c = CITY_EN.get(r.city_code, r.city_code)
        loc = f"city_code = {r.city_code}"
        p1.append({"City": c,
                   "ValidPairShare": R.v(r.valid_share, "比例", f"有效配对网格-日占比（{c}）", f1, loc + " / valid_share", tg),
                   "TmaxDiff_degC": R.v(r.tmax_valid_minus_all_degC, "°C", f"有效配对日减全部日的 ERA5-Land 日最高气温差（{c}）", f1, loc + " / tmax_valid_minus_all_degC", tg),
                   "TmeanDiff_degC": R.v(r.tmean_valid_minus_all_degC, "°C", f"有效配对日减全部日的日均气温差（{c}）", f1, loc + " / tmean_valid_minus_all_degC", tg),
                   "AnomDiff_degC": R.v(r.anom_valid_minus_all_degC, "°C", f"有效配对日减全部日的日最高气温距平差（{c}）", f1, loc + " / anom_valid_minus_all_degC", tg)})
    p1 = pd.DataFrame(p1)
    m1 = pd.DataFrame({"城市": p1.City, "有效配对占比": p1.ValidPairShare.map(f_pct), "日最高气温差（°C）": p1.TmaxDiff_degC.map(f_t),
                       "日均气温差（°C）": p1.TmeanDiff_degC.map(f_t), "距平差（°C）": p1.AnomDiff_degC.map(f_t)})
    f2 = S03 / "tables/S03_E_ipw_truncation.csv"
    e = read_csv(f2)
    p2 = []
    for _, r in e.iterrows():
        c = CITY_EN.get(r.city_code, r.city_code)
        tp = r.truncation_percentile
        loc = f"truncation_percentile = {tp}, city_code = {r.city_code}"
        row = {"Truncation_pct": tp, "City": c,
               "WeightCap": R.v(r.weight_cap, "权重", f"IPW 权重上限（{tp}% 截断）", f2, loc + " / weight_cap", tg),
               "MeanOriginal_pct": R.v(r.mean_original_pct, "%", f"CmpFreq 原版均值（{c}）", f2, loc + " / mean_original_pct", tg),
               "MeanIPW_pct": R.v(r.mean_ipw_pct, "%", f"CmpFreq IPW 均值（{c}，{tp}% 截断）", f2, loc + " / mean_ipw_pct", tg),
               "SpearmanVsOriginal": R.v(r.spearman_vs_original, "ρ", f"IPW 与原版逐格排序 ρ（{c}，{tp}% 截断）", f2, loc + " / spearman_vs_original", tg),
               "Top10Jaccard": R.v(r.top10_jaccard_vs_original, "Jaccard", f"IPW 与原版前 10% 网格 Jaccard（{c}，{tp}% 截断）", f2, loc + " / top10_jaccard_vs_original", tg),
               "HGB20km_R2_IPW": R.v(r.HGB20km_R2, "R²", f"IPW 版 CmpFreq 20 km 主折 HGB R²（{tp}% 截断）", f2, loc + " / HGB20km_R2", tg),
               "HGB20km_R2_original": R.v(r.HGB20km_R2_original, "R²", "原版 CmpFreq 20 km 主折 HGB R²", f2, loc + " / HGB20km_R2_original", tg)}
        p2.append(row)
    p2 = pd.DataFrame(p2)
    p2["Baseline"] = np.where(p2.Truncation_pct == 99.0, "基准（D-33）", "敏感性")
    m2 = pd.DataFrame({"截断": p2.Truncation_pct.map(lambda x: f"{x:g}%"), "城市": p2.City, "权重上限": p2.WeightCap.map(lambda x: f"{x:.1f}"),
                       "原版均值": p2.MeanOriginal_pct.map(f_pp) + "%", "IPW 均值": p2.MeanIPW_pct.map(f_pp) + "%",
                       "排序 ρ": p2.SpearmanVsOriginal.map(f_3), "前 10% Jaccard": p2.Top10Jaccard.map(f_3),
                       "20 km R²（IPW / 原版）": [f"{f_r2(a_)} / {f_r2(b_)}" if pd.notna(a_) else "" for a_, b_ in zip(p2.HGB20km_R2_IPW, p2.HGB20km_R2_original)],
                       "角色": p2.Baseline})
    write_parts("ST5_clearsky_bias_ipw", "S-T5 晴空选择偏差与 IPW 截断点",
                [("A 有效配对日与全部日的温差（S02 F）", p1, m1), ("B IPW 截断点 95%、99%、99.5%（S03 E）", p2, m2)],
                ["IPW 以 99% 截断为基准，95% 与 99.5% 为敏感性（D-33）。", "全区 IPW 均值基于 56,555 个 P20 网格。"])


# ============================================================================= S-T6
def st6():
    tg = "S-T6"
    f1 = S02 / "tables/S02_G_cross_section_agreement.csv"
    f2 = S02 / "tables/S02_G_scene_agreement_summary.csv"
    a, b = read_csv(f1), read_csv(f2)
    out = []
    for _, r in a.iterrows():
        c = CITY_EN.get(r.city_code, r.city_code)
        s = b[b.city_code == r.city_code].iloc[0]
        la, lb = f"city_code = {r.city_code}", f"city_code = {r.city_code}"
        out.append({"City": c,
                    "CS_NGrids": R.v(int(r.n_grids), "格", f"Landsat 横截面比较网格数（{c}）", f1, la + " / n_grids", tg),
                    "CS_MedianScenesPerGrid": R.v(r.median_scenes_per_grid, "景", f"每格 Landsat 景数中位数（{c}）", f1, la + " / median_scenes_per_grid", tg),
                    "CS_Pearson": R.v(r.pearson, "r", f"横截面 Pearson r（{c}）", f1, la + " / pearson", tg),
                    "CS_Spearman": R.v(r.spearman, "ρ", f"横截面 Spearman ρ（{c}）", f1, la + " / spearman", tg),
                    "CS_Top10Jaccard": R.v(r.top10_jaccard, "Jaccard", f"横截面前 10% Jaccard（{c}）", f1, la + " / top10_jaccard", tg),
                    "Scene_NCityScenes": R.v(int(s.n_scene_city), "个", f"城市-景数（共同网格 ≥ 30，{c}）", f2, lb + " / n_scene_city", tg),
                    "Scene_MedianPearson": R.v(s.median_pearson, "r", f"逐景 Pearson r 中位数（{c}）", f2, lb + " / median_pearson", tg),
                    "Scene_P25Pearson": R.v(s.p25_pearson, "r", f"逐景 Pearson r P25（{c}）", f2, lb + " / p25_pearson", tg),
                    "Scene_P75Pearson": R.v(s.p75_pearson, "r", f"逐景 Pearson r P75（{c}）", f2, lb + " / p75_pearson", tg),
                    "Scene_MedianSpearman": R.v(s.median_spearman, "ρ", f"逐景 Spearman ρ 中位数（{c}）", f2, lb + " / median_spearman", tg),
                    "Scene_MedianMAE_degC": R.v(s.median_MAE_anom_degC, "°C", f"逐景异常值 MAE 中位数（{c}）", f2, lb + " / median_MAE_anom_degC", tg),
                    "Note": "澳门：40 格、1 个城市-景，单独说明（D-25）" if r.city_code == "macau" else ""})
    t = pd.DataFrame(out)
    md = pd.DataFrame({"城市": t.City, "横截面网格": t.CS_NGrids.map(f_n), "每格景数中位": t.CS_MedianScenesPerGrid.map(lambda x: f"{x:.0f}"),
                       "横截面 r": t.CS_Pearson.map(f_3), "横截面 ρ": t.CS_Spearman.map(f_3), "前 10% Jaccard": t.CS_Top10Jaccard.map(f_3),
                       "城市-景数": t.Scene_NCityScenes, "逐景 r 中位（P25–P75）": [f"{f_3(m)}（{f_3(p)}–{f_3(q)}）" for m, p, q in zip(t.Scene_MedianPearson, t.Scene_P25Pearson, t.Scene_P75Pearson)],
                       "逐景 ρ 中位": t.Scene_MedianSpearman.map(f_3), "逐景 MAE 中位（°C）": t.Scene_MedianMAE_degC.map(f_t), "注": t.Note})
    write_one("ST6_landsat_validation", "S-T6 Landsat 独立验证（DayHeat 异常值）", t, md,
              ["横截面：各网格全部可用景的 Landsat 平均异常值 vs `dayheat_q2_c`。逐景：同日 Terra Q2 白天异常值，共同网格 ≥ 30 的城市-景。",
               "只比较异常值与排序，不比较绝对温度（D-21）。"])


# ============================================================================= S-T7
def st7():
    tg = "S-T7"
    f = S01 / "tables/S01_E0_q2_vs_current.csv"
    d = read_csv(f)
    out = []
    for _, r in d.iterrows():
        loc = f"outcome = {r.outcome}"
        out.append({"Outcome": r.outcome,
                    "N_both": R.v(int(r.n_both), "格", f"{r.outcome} 两版都有值的网格数", f, loc + " / n_both", tg),
                    "Spearman": R.v(r.spearman, "ρ", f"{r.outcome} Q2 与原 QA 口径的逐格 Spearman ρ", f, loc + " / spearman", tg),
                    "R2_current_20km": R.v(r.R2_current, "R²", f"{r.outcome} 原口径 20 km 块 HGB R²", f, loc + " / R2_current", tg),
                    "R2_q2_20km": R.v(r.R2_q2, "R²", f"{r.outcome} Q2 口径 20 km 块 HGB R²", f, loc + " / R2_q2", tg),
                    "AbsR2Diff": R.v(r.abs_R2_diff, "R²", f"{r.outcome} 两口径 20 km 块 R² 差的绝对值", f, loc + " / abs_R2_diff", tg),
                    "MeanDiff_degC": R.v(r.mean_diff_q2_minus_current, "°C", f"{r.outcome} 逐格平均差（Q2 − 原口径）", f, loc + " / mean_diff_q2_minus_current", tg)})
    t = pd.DataFrame(out)
    md = pd.DataFrame({"结果变量": t.Outcome, "共同网格": t.N_both.map(f_n), "逐格 ρ": t.Spearman.map(f_3),
                       "20 km R² 原口径": t.R2_current_20km.map(f_r2), "20 km R² Q2": t.R2_q2_20km.map(f_r2),
                       "R² 差": t.AbsR2Diff.map(f_r2), "平均差（°C）": t.MeanDiff_degC.map(f_t)})
    write_one("ST7_q2_vs_original_qa", "S-T7 Q2 与原 QA 口径的对比（S01 E0）", t, md,
              ["原口径：未做原生 QA 位筛选。S01 E0 中 Q2 版 N = 56,924（未剔除有效日 < 20 的 51 格）；主结果用 S02 的 56,873。"])


# ============================================================================= S-T8
def st8():
    tg = "S-T8"
    f = S02 / "tables/S02_backtest_design_power.csv"
    d = read_csv(f)
    cols = [("dDW_threshold", "ΔDW 阈值", "概率"), ("n_treated_candidates", "处理候选格", "格"), ("n_excluded_construction", "排除（施工/加密）", "格"),
            ("n_treated_matched", "匹配后处理格", "格"), ("n_control_pool", "对照池", "格"), ("n_unique_matched_controls", "实际用到的对照格", "格"),
            ("n_blocks40_treated", "处理格所在 40 km 块", "个"), ("max_abs_SMD_before", "最大 |SMD|（匹配前）", "SMD"),
            ("max_abs_SMD_after", "最大 |SMD|（匹配后）", "SMD"), ("placebo_diff_degC", "安慰剂差值", "°C"),
            ("placebo_ci95_low", "安慰剂 95% 下限", "°C"), ("placebo_ci95_high", "安慰剂 95% 上限", "°C"),
            ("bootstrap_SE_degC", "块 bootstrap SE", "°C"), ("MDE_degC", "MDE", "°C"),
            ("expected_effect_DW_degC", "预期效应（DW）", "°C"), ("expected_effect_NDVI_degC", "预期效应（NDVI）", "°C"),
            ("ratio_expected_DW_over_MDE", "预期/MDE（DW）", "比值"), ("ratio_expected_NDVI_over_MDE", "预期/MDE（NDVI）", "比值")]
    out = []
    for _, r in d.iterrows():
        row = {"Outcome": r.outcome, "Tier": r.tier, "Role": r.role}
        loc0 = f"outcome = {r.outcome}, tier = {r.tier}"
        for c, zh, u in cols:
            row[c] = R.v(r[c], u, f"回测 {r.outcome} {r.tier}：{zh}", f, f"{loc0} / {c}", tg)
        for c in ["c1_n_ge_200", "c2_all_abs_SMD_lt_0.10", "c3_placebo_ci_has_0_and_le_MDE", "c4_ratio_DW_ge_1", "all_four_met"]:
            row[c] = bool(r[c])
        row["Judgement"] = r.overall_judgement
        out.append(row)
    t = pd.DataFrame(out)
    ck = lambda b: "✓" if b else "✗"  # noqa: E731
    md = pd.DataFrame({"结果变量": t.Outcome, "档": t.Tier.map({"main (top 5%)": "主档（前 5%）", "secondary (top 2%)": "次档（前 2%）"}),
                       "n 匹配后": t.n_treated_matched.map(f_n), "最大 |SMD| 前 → 后": [f"{a:.3f} → {b:.3f}" for a, b in zip(t.max_abs_SMD_before, t.max_abs_SMD_after)],
                       "安慰剂差值（95% 区间，°C）": [f"{f_t(a)}（{f_t(b)}, {f_t(c)}）" for a, b, c in zip(t.placebo_diff_degC, t.placebo_ci95_low, t.placebo_ci95_high)],
                       "MDE（°C）": t.MDE_degC.map(f_t), "预期/MDE（DW）": t.ratio_expected_DW_over_MDE.map(lambda x: f"{x:.2f}"),
                       "(i) n ≥ 200": t.c1_n_ge_200.map(ck), "(ii) |SMD| < 0.10": t["c2_all_abs_SMD_lt_0.10"].map(ck),
                       "(iii) 安慰剂": t.c3_placebo_ci_has_0_and_le_MDE.map(ck), "(iv) 比值 ≥ 1": t.c4_ratio_DW_ge_1.map(ck),
                       "四条": t.all_four_met.map(ck), "角色": t.Role.map({"decision (DayHeat)": "决策（DayHeat）", "report only (NightHeat)": "只报告"})})
    write_one("ST8_backtest_design_power", "S-T8 历史回测：事先登记的设计、四条标准与功效评估", t, md,
              ["按 D-18、D-22 放弃，未做结果分析。", "设计：城市网格；处理组为 ΔDW 前 5% / 前 2% 且 ΔNDVI > 0；城市内马氏距离 1:4 有放回匹配；40 km 块 bootstrap 2,000 次；安慰剂为 2016–18 均值 − 2013–15 均值；MDE = 2.8 × SE（S02 D）。",
               "温度按规定保留 2 位小数；完整精度见 csv。"])


# ============================================================================= S-T9
def st9():
    tg = "S-T9"
    f = STEP1 / "B3_scenario_summary.csv"
    d = read_csv(f)
    keep = d[(d.EligibleSet == "main") & (((d.Rule == "S-main") & d.Budget.isin(["25%", "50%", "100%"]))
                                      | (d.Rule.isin(["S-builtfirst", "S-barefirst"]) & (d.Budget == "100%")))]
    out = []
    for _, r in keep.iterrows():
        loc = f"Variant = {r.Variant}, Outcome = {r.Outcome}"
        lab = f"{r.Outcome} {r.Rule} {r.Type} 预算 {r.Budget}"
        out.append({"Rule": r.Rule, "Type": r.Type, "Budget": r.Budget,
                    "BudgetKm2": R.v(r.BudgetKm2, "km²", f"情景预算面积（{r.Budget}）", f, loc + " / BudgetKm2", tg),
                    "Outcome": r.Outcome, "Unit": r.Unit,
                    "Difference": R.v(r.Difference, r.Unit, f"{lab}：风险优先减均匀分配的区域均值差", f, loc + " / Difference", tg),
                    "BlockCILow": R.v(r.BlockCILow, r.Unit, f"{lab}：差值的块 bootstrap 95% 下限", f, loc + " / BlockCILow", tg),
                    "BlockCIHigh": R.v(r.BlockCIHigh, r.Unit, f"{lab}：差值的块 bootstrap 95% 上限", f, loc + " / BlockCIHigh", tg),
                    "CityCILow": R.v(r.CityCILow, r.Unit, f"{lab}：差值的城市 bootstrap 95% 下限", f, loc + " / CityCILow", tg),
                    "CityCIHigh": R.v(r.CityCIHigh, r.Unit, f"{lab}：差值的城市 bootstrap 95% 上限", f, loc + " / CityCIHigh", tg)})
    t = pd.DataFrame(out)
    fe = lambda u, x: f_t(x) if u == "degC" else f_pp(x)  # noqa: E731
    md = pd.DataFrame({"规则": t.Rule.map({"S-main": "主规则", "S-builtfirst": "建成优先", "S-barefirst": "裸地优先"}),
                       "类型": t.Type.map({"T": "乔木型", "G": "草地型"}), "预算": t.Budget, "预算面积（km²）": t.BudgetKm2.map(f_area),
                       "结果变量": t.Outcome, "差值": [fe(u, x) for u, x in zip(t.Unit, t.Difference)],
                       "块 95% 区间": [f"[{fe(u, a)}, {fe(u, b)}]" for u, a, b in zip(t.Unit, t.BlockCILow, t.BlockCIHigh)],
                       "城市 95% 区间": [f"[{fe(u, a)}, {fe(u, b)}]" for u, a, b in zip(t.Unit, t.CityCILow, t.CityCIHigh)],
                       "单位": t.Unit.map({"degC": "°C", "pp": "pp"})})
    write_one("ST9_scenario_boundary_old_capacity", "S-T9 情景模块（Step1，旧容量口径，结论不显著，只作边界报告）", t, md,
              ["旧容量口径：min(OSM 原版, built + bare)（281.89 km² 口径），情景未按新容量主口径重跑。",
               "差值 = 风险优先 − 均匀分配（区域均值）。只列出 EligibleSet = main 中主规则 25/50/100% 预算与两种替代规则 100% 预算；200% 与满容量预算两种分配相同、差值为 0，未列出；with_out 与 S-legacy 未列出（任务书未要求）。",
               "温度按规定保留 2 位小数，多数差值显示为 0.00；完整精度见 csv。"])


# ============================================================================= S-T10
def st10():
    tg = "S-T10"
    tb = S04R / "tables"
    parts = []
    f = tb / "S04R_brief_K6_check.csv"
    d = read_csv(f)
    p = pd.DataFrame({"Rater": d.rater, "CheckCells": [R.v(int(x), "格", f"{r} 检验方格数", f, f"rater = {r} / CheckCells", tg) for r, x in zip(d.rater, d.CheckCells)],
                      "Passed": [R.v(int(x), "格", f"{r} 检验方格通过数（K6）", f, f"rater = {r} / Passed", tg) for r, x in zip(d.rater, d.Passed)],
                      "K6": d.K6, "Label": "质量 K6（D-40 第一步，合规）"})
    parts.append(("K6 检验方格（质量计算）", p, p.rename(columns={"Rater": "判读员", "CheckCells": "检验方格", "Passed": "通过", "Label": "MANIFEST 标注"})))
    f = tb / "S04R_brief_K6_check_by_type.csv"
    d = read_csv(f)
    p = pd.DataFrame({"Rater": d.rater, "Type": d.type,
                      "N": [R.v(int(x), "格", f"{r} {t_} 类检验方格数", f, f"rater = {r}, type = {t_} / N", tg) for r, t_, x in zip(d.rater, d.type, d.N)],
                      "Passed": [R.v(int(x), "格", f"{r} {t_} 类检验方格通过数", f, f"rater = {r}, type = {t_} / Passed", tg) for r, t_, x in zip(d.rater, d.type, d.Passed)],
                      "Label": "质量 K6 分类型明细（合规）"})
    parts.append(("K6 分类型明细", p, p.rename(columns={"Rater": "判读员", "Type": "类型", "Passed": "通过", "Label": "MANIFEST 标注"})))
    f = tb / "S04R_brief_K7_ops.csv"
    d = read_csv(f)
    rows = []
    for _, r in d.iterrows():
        loc = f"rater = {r.rater}"
        rows.append({"Rater": r.rater,
                     "NoOpsShare": R.v(r.NoOpsShare, "比例", f"{r.rater} 无任何操作的方格比例（K7）", f, loc + " / NoOpsShare", tg),
                     "HiddenGt50Share": R.v(r.HiddenGt50Share, "比例", f"{r.rater} 页面隐藏时长 > 50% 的方格比例（K7）", f, loc + " / HiddenGt50Share", tg),
                     "EffLt30sShare": R.v(r.EffLt30sShare, "比例", f"{r.rater} 有效时长 < 30 秒的方格比例（K7）", f, loc + " / EffLt30sShare", tg),
                     "MedianEffectiveSec": R.v(r.MedianEffectiveSec, "秒", f"{r.rater} 每格有效时长中位数", f, loc + " / MedianEffectiveSec", tg),
                     "TotalEffectiveHours": R.v(r.TotalEffectiveHours, "小时", f"{r.rater} 有效时长合计", f, loc + " / TotalEffectiveHours", tg),
                     "K7": r.K7, "Label": "质量 K7（D-40 第一步，合规）"})
    p = pd.DataFrame(rows)
    m = pd.DataFrame({"判读员": p.Rater, "无操作": p.NoOpsShare.map(f_pct), "隐藏 > 50%": p.HiddenGt50Share.map(f_pct),
                      "有效时长 < 30 s": p.EffLt30sShare.map(f_pct), "有效时长中位（s）": p.MedianEffectiveSec.map(lambda x: f"{x:.1f}"),
                      "合计（h）": p.TotalEffectiveHours.map(lambda x: f"{x:.1f}"), "K7": p.K7, "MANIFEST 标注": p.Label})
    parts.append(("K7 操作记录（质量计算）", p, m))
    f = tb / "S04R_brief_K4_agreement.csv"
    r = read_csv(f).iloc[0]
    p = pd.DataFrame([{"WeightedKappa_V": R.v(r.WeightedKappa_V, "κ", f"V 类等级两人加权 κ（K4，{D45}）", f, "WeightedKappa_V", tg),
                       "CI_low": R.v(r.CI_low, "κ", f"K4 95% 下限（{D45}）", f, "CI_low", tg),
                       "CI_high": R.v(r.CI_high, "κ", f"K4 95% 上限（{D45}）", f, "CI_high", tg),
                       "ExactAgreement": R.v(r.ExactAgreement, "比例", f"V 类等级完全一致比例（{D45}）", f, "ExactAgreement", tg),
                       "Within1Agreement": R.v(r.Within1Agreement, "比例", f"V 类等级相差 ≤ 1 档比例（{D45}）", f, "Within1Agreement", tg),
                       "N": R.v(int(r.N), "格", "K4 样本数", f, "N", tg), "K4": r.K4,
                       "Label": "顺序违规计算，只作描述（D-45③）：K4 仅在两人都通过 K6、K7 时计算"}])
    m = pd.DataFrame({"加权 κ [95% CI]": [f"{f_3(p.WeightedKappa_V[0])} [{f_3(p.CI_low[0])}, {f_3(p.CI_high[0])}]"],
                      "完全一致": [f_pct(p.ExactAgreement[0])], "相差 ≤ 1 档": [f_pct(p.Within1Agreement[0])], "N": [p.N[0]],
                      "K4": [p.K4[0]], "MANIFEST 标注": [p.Label[0]]})
    parts.append(("K4 两人一致性（顺序违规计算，只作描述，D-45③）", p, m))
    f = tb / "S04R_brief_K1_K5.csv"
    d = read_csv(f)
    rows = []
    for _, r in d.iterrows():
        loc = f"Subset = {r.Subset}"
        rows.append({"Subset": r.Subset, "N": int(r.N), "L0_N": int(r.L0_N),
                     **{c: R.v(r[c], "比例", f"{c}（{r.Subset}，{D45}）", f, f"{loc} / {c}", tg)
                        for c in ["K1_L0_NoIdle_M1", "K1_L0_NoIdle_M2", "K1_L0_NoIdle_mean", "HighDemand_IdleShare_M1", "SE_M1",
                                  "HighDemand_IdleShare_M2", "SE_M2", "HighDemand_IdleShare_mean"]},
                     "K1": r.K1, "Label": "顺序违规计算，只作描述（D-45③）：K1 及其 K5 版本在质量决定登记前计算"})
        R.v(int(r.N), "格", f"K1 样本数（{r.Subset}）", f, f"{loc} / N", tg)
        R.v(int(r.L0_N), "格", f"K1 L0 样本数（{r.Subset}）", f, f"{loc} / L0_N", tg)
    p = pd.DataFrame(rows)
    m = pd.DataFrame({"子集": p.Subset, "N": p.N, "L0 N": p.L0_N, "L0 无闲置 M1": p.K1_L0_NoIdle_M1.map(f_pct),
                      "L0 无闲置 M2": p.K1_L0_NoIdle_M2.map(f_pct), "高需求闲置占比 M1（SE）": [f"{f_pct(a)}（{f_pct(b)}）" for a, b in zip(p.HighDemand_IdleShare_M1, p.SE_M1)],
                      "高需求闲置占比 M2（SE）": [f"{f_pct(a)}（{f_pct(b)}）" for a, b in zip(p.HighDemand_IdleShare_M2, p.SE_M2)],
                      "K1": p.K1, "MANIFEST 标注": p.Label})
    parts.append(("K1（含 K5 版本；顺序违规计算，只作描述，D-45③）", p, m))
    f = tb / "S04R_brief_K2_by_stratum.csv"
    d = read_csv(f)
    rows = []
    for _, r in d.iterrows():
        loc = f"stratum = {r.stratum}"
        rows.append({"Stratum": r.stratum, "N": R.v(int(r.N), "格", f"{r.stratum} 层样本数", f, loc + " / N", tg),
                     **{c: R.v(r[c], "档" if "MeanV" in c else "比例", f"{r.stratum} 层 {c}（{D45}）", f, f"{loc} / {c}", tg)
                        for c in ["MeanV_M1", "MeanV_M2", "IdleShare_M1", "IdleShare_M2"]},
                     "Label": "顺序违规计算，只作描述（D-45③）"})
    p = pd.DataFrame(rows)
    m = pd.DataFrame({"层": p.Stratum, "N": p.N, "V 均值 M1": p.MeanV_M1.map(lambda x: f"{x:.2f}"), "V 均值 M2": p.MeanV_M2.map(lambda x: f"{x:.2f}"),
                      "闲置占比 M1": p.IdleShare_M1.map(f_pct), "闲置占比 M2": p.IdleShare_M2.map(f_pct), "MANIFEST 标注": p.Label})
    parts.append(("K2 分层（顺序违规计算，只作描述，D-45③）", p, m))
    f = tb / "S04R_brief_K2_kappa.csv"
    d = read_csv(f)
    p = pd.DataFrame({"Rater": d.rater, "WeightedKappa_bin_vs_V": [R.v(x, "κ", f"{r} 容量分档与 V 等级的加权 κ（K2，{D45}）", f, f"rater = {r} / WeightedKappa_bin_vs_V", tg) for r, x in zip(d.rater, d.WeightedKappa_bin_vs_V)],
                      "Monotone_L0toL3": d.Monotone_L0toL3, "Label": "顺序违规计算，只作描述（D-45③）"})
    m = pd.DataFrame({"判读员": p.Rater, "加权 κ": p.WeightedKappa_bin_vs_V.map(f_3), "L0→L3 单调": np.where(p.Monotone_L0toL3, "是", "否"), "MANIFEST 标注": p.Label})
    parts.append(("K2 加权 κ（顺序违规计算，只作描述，D-45③）", p, m))
    f = tb / "S04R_brief_grade_distribution.csv"
    d = read_csv(f)
    rows = []
    for _, r in d.iterrows():
        row = {"Rater": r.rater, "Class": r.Class}
        for gcol in ["0", "1", "2", "3", "4"]:
            row[f"Grade{gcol}"] = R.v(int(r[gcol]), "格", f"{r.rater} {r.Class} 等级 {gcol} 的格数（{D45}）", f, f"rater = {r.rater}, Class = {r.Class} / {gcol}", tg)
        row["Label"] = "顺序违规计算，只作描述（D-45③）：各类等级分布"
        rows.append(row)
    p = pd.DataFrame(rows)
    parts.append(("四类等级分布（正式样本 393 格；顺序违规计算，只作描述，D-45③）", p,
                  p.rename(columns={"Rater": "判读员", "Class": "类别", "Label": "MANIFEST 标注"})))
    write_parts("ST10_annotation_S04R", "S-T10 人工判读（S04R）",
                parts, ["本轮未通过 D-40 预设质量标准（K6：M1 15/20、M2 14/20，均低于 17；K7 均为“操作异常”；D-45①）。",
                        "按 D-45④ 作为“未通过预设质量标准的探索性判读”在补充材料中报告；K3 不计算。",
                        "只引用 S04R 已登记输出，标注照搬 S04R_MANIFEST；本表没有对判读数据做任何新计算。",
                        "类别：V 闲置未利用地、C 施工清场地、N 自然裸露地面、S 硬化开放地面；等级 0–4。"])


# ============================================================================= S-T11
def st11():
    tg = "S-T11"
    f = S03 / "tables/S03_C_stability.csv"
    d = read_csv(f).query("level == 'A count by setting'")
    out = []
    for i, (_, r) in enumerate(d.iterrows(), 1):
        loc = f"level = A count by setting, demand_version = {r.demand_version}, demand_thr = {r.demand_thr}, bluegreen_thr = {r.bluegreen_thr}"
        out.append({"Setting": i, "DemandVersion": f"D-{r.demand_version}",
                    "DemandThreshold": R.v(r.demand_thr, "百分位", f"设定 {i} 的需求阈值", f, loc + " / demand_thr", tg),
                    "BlueGreenThreshold": R.v(r.bluegreen_thr, "指数", f"设定 {i} 的蓝绿指数上限", f, loc + " / bluegreen_thr", tg),
                    "N_A": R.v(int(r.n_A), "格", f"设定 {i}（D-{r.demand_version} / {r.demand_thr} / {r.bluegreen_thr}）的 A 类网格数", f, loc + " / n_A", tg),
                    "Main": "主设定" if (r.demand_version == "main" and r.demand_thr == 0.75 and r.bluegreen_thr == 0.25) else ""})
    t = pd.DataFrame(out)
    g = read_csv(f).query("level == 'A count over 27 settings'").iloc[0]
    for c, zh in [("min_A", "最少"), ("max_A", "最多"), ("median_A", "中位数")]:
        R.v(g[c], "格", f"27 种设定下 A 类网格数{zh}", f, f"level = A count over 27 settings / {c}", tg)
    md = pd.DataFrame({"设定": t.Setting, "需求版本": t.DemandVersion, "需求阈值": t.DemandThreshold.map(lambda x: f"{x:.2f}"),
                       "蓝绿指数上限": t.BlueGreenThreshold.map(lambda x: f"{x:.2f}"), "A 类网格数": t.N_A.map(f_n), "注": t.Main})
    write_one("ST11_reason_code_settings", "S-T11 理由代码 27 种设定的参数与 A 类网格数", t, md,
              [f"27 种设定 = 需求版本 3（D-main、D-nopop、D-gba）× 需求阈值 3 × 蓝绿指数上限 3。A 类网格数 {int(g.min_A):,}–{int(g.max_A):,}，中位数 {int(g.median_A):,}。"])


def main() -> None:
    t0 = time.time()
    for fn in (t1, t2, t3, t4, t5, st1, st2, st3, st4, st5, st6, st7, st8, st9, st10, st11):
        fn()
        print("done", fn.__name__)
    p = R.save()
    log_run("S06L-B/C tables", "s06l_2_tables.py", t0, f"{len(R.rows)} registry records -> {p.name}")


if __name__ == "__main__":
    main()
