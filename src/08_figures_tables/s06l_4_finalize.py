"""S06L E (final) + MANIFEST.

registry : merge data/S06L_registry_part_{core,tables,figures}.csv into data/S06L_numbers_registry.csv
           (one row per number: same source file + same source location + same value -> one id, uses joined).
manifest : write S06L_MANIFEST.csv (file, purpose, source files, SHA-256) for every S06L output and script.

Usage: python s06l_4_finalize.py registry | manifest
"""
from __future__ import annotations

import re
import sys
import time

import pandas as pd

from s06l_common import DAT, OUT, ROOT, Registry, log_run, read_csv, rel, sha256

TYPE_RANK = {"原值": 0, "汇总": 1, "四舍五入": 2}


def registry() -> None:
    t0 = time.time()
    parts = [read_csv(DAT / f"S06L_registry_part_{p}.csv") for p in ("core", "tables", "figures", "landsat")]
    d = pd.concat(parts, ignore_index=True)
    d["_v"] = d["数值"].astype(str)
    key = ["来源文件", "来源中的列名或行", "_v"]
    order = {k: i for i, k in enumerate(d.drop_duplicates(key)[key].itertuples(index=False))}

    def agg(g):
        r = g.iloc[0].copy()
        r["对应表图"] = "；".join(dict.fromkeys(x for s in g["对应表图"] for x in str(s).split("；")))
        r["类型（原值 / 汇总 / 四舍五入）"] = min(g["类型（原值 / 汇总 / 四舍五入）"], key=TYPE_RANK.get)
        return r

    m = d.groupby(key, sort=False, group_keys=False).apply(agg).reset_index(drop=True)
    m["_o"] = [order[tuple(x)] for x in m[key].itertuples(index=False)]
    m = m.sort_values("_o")
    m.insert(0, "id", [f"N{i:04d}" for i in range(1, len(m) + 1)])
    m = m.drop(columns=["_v", "_o"])[["id"] + Registry.COLS]
    m.to_csv(DAT / "S06L_numbers_registry.csv", index=False, encoding="utf-8-sig")
    print(len(d), "records ->", len(m), "numbers;", m["类型（原值 / 汇总 / 四舍五入）"].value_counts().to_dict())
    log_run("S06L-E registry", "s06l_4_finalize.py registry", t0, f"{len(d)} records -> {len(m)} registry rows")


PURPOSE = {
    "T1": "正文表 T1 数据与指标", "T2": "正文表 T2 验证阶梯", "T3": "正文表 T3 跨城迁移", "T4": "正文表 T4 筛选与理由代码",
    "T5": "正文表 T5 容量三层口径", "ST1": "补充表 S-T1 分块 ΔR²", "ST2": "补充表 S-T2 逐城 LOCO", "ST3": "补充表 S-T3 预测区间覆盖率",
    "ST4": "补充表 S-T4 适用域-误差 ρ", "ST5": "补充表 S-T5 晴空偏差与 IPW", "ST6": "补充表 S-T6 Landsat 验证",
    "ST7": "补充表 S-T7 Q2 与原 QA 口径", "ST8": "补充表 S-T8 回测设计与功效", "ST9": "补充表 S-T9 情景模块（旧容量口径）",
    "ST10": "补充表 S-T10 人工判读（D-45 标注照搬）", "ST11": "补充表 S-T11 理由代码 27 种设定",
    "F1": "正文图 F1 研究区与框架", "F2": "正文图 F2 年度趋势（重新导出）", "F3": "正文图 F3 需求层地图", "F4": "正文图 F4 验证（a 验证阶梯，b Landsat 横截面 hexbin）",
    "F5": "正文图 F5 迁移逐城", "F6": "正文图 F6 筛选", "SF1": "补充图 S-F1 IPW 截断点", "SF2": "补充图 S-F2 逐城覆盖率",
    "SF3": "补充图 S-F3 判读等级分布（未通过预设质量标准，只作描述）",
}


def target_of(code: str) -> str:
    return {"ST": "S-T", "SF": "S-F"}.get(code[:2], "") + (code[2:] if code[:2] in ("ST", "SF") else code)


def manifest() -> None:
    t0 = time.time()
    log_run("S06L-MANIFEST", "s06l_4_finalize.py manifest", t0, "MANIFEST written after this log line (run-log hash in MANIFEST includes it)")
    reg = read_csv(DAT / "S06L_numbers_registry.csv")
    rows = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p.name == "S06L_MANIFEST.csv":
            continue
        name = p.name
        mt = re.match(r"S06L_(S?[TF]\d+|ST\d+|SF\d+)_", name)
        if mt:
            code = mt.group(1)
            tgt = target_of(code)
            srcs = sorted({s for s, u in zip(reg["来源文件"], reg["对应表图"]) if any(x == tgt or x.startswith(tgt) and not x[len(tgt):].isdigit()
                                                                                for x in str(u).split("；"))})
            purpose = PURPOSE.get(code, code) + {".csv": "（完整精度）", ".md": "（按任务书位数）", ".pdf": "（PDF 矢量）",
                                                 ".png": "（PNG 600 dpi）", ".txt": "（图说明：来源、脚本、面板）"}.get(p.suffix, "")
            if p.suffix == ".txt" or code.startswith(("F", "SF")):
                txt = (p.with_suffix(".txt")).read_text(encoding="utf-8") if p.with_suffix(".txt").exists() else ""
                srcs = sorted(set(srcs) | set(re.findall(r"^- ((?:\.\./)?[^\s：]+\.\w+)$", txt, flags=re.M)))
        else:
            purpose = {"S06L_numbers_registry.csv": "数字清单（E）", "S06L_reviewer_value_check.csv": "审核方记录值与文件值核对（E，报告“差异”的依据）",
                       "S06L_Report.md": "S06L 报告（F）", "S06L_run_log.csv": "运行日志",
                       "S06L_landsat_grid_anomaly.csv": "逐格 Landsat 平均异常值（F4b 数据；作者 2026-12-08 授权计算，复现 S02-G 横截面 n 与 r）"}.get(name, "")
            if name.startswith("S06L_registry_part_"):
                purpose = "数字清单中间文件（按来源脚本分部）"
            srcs = ["见 S06L_numbers_registry.csv 的“来源文件”列"] if "registry" in name or "check" in name else []
            if name == "S06L_landsat_grid_anomaly.csv":
                srcs = ["03_Results/S02_foundation_update/data/S02_landsat_1km.parquet", "01_Shared/data/analysis_table_r2.parquet（data_access）"]
        rows.append({"文件名": rel(p), "用途": purpose, "来源文件": "; ".join(srcs), "SHA-256": sha256(p)})
    for p in sorted((ROOT / "02_Code/S06L").glob("*.py")):
        rows.append({"文件名": rel(p), "用途": "S06L 脚本", "来源文件": "", "SHA-256": sha256(p)})
    src = ROOT / "04_Manuscript/R1_source"
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rows.append({"文件名": rel(p), "用途": "S06L A：原稿 LaTeX 源文件副本（只读）",
                         "来源文件": rel(ROOT.parent / "Manuscript_Submitted_v1/Manuscript_Package" / p.relative_to(src)), "SHA-256": sha256(p)})
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "S06L_MANIFEST.csv", index=False, encoding="utf-8-sig")
    print(len(m), "manifest rows")


if __name__ == "__main__":
    {"registry": registry, "manifest": manifest}[sys.argv[1]]()
