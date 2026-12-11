"""S07 B2 (D-47): pre-registered sensitivity analysis of D-40 on the frozen S04R annotation data. Descriptive only (D-45).

Method: the K1 and K2 code of 02_Code/S04R_annotation_v2/s04r_5_brief_summary.py is reused unchanged (load(), wkappa(),
stratified_share() are imported; the K1/K2 lines are copied verbatim). The only change is the input grade column:
  (a) VC  = max(class_V, class_C)
  (b) VCS = max(class_V, class_C, class_S)
instead of class_V. K1 on all 393 formal cells; K2 by stratum and capacity bin vs merged grade (quadratic weighted kappa).
Each metric is reported for M1, M2 and the mean of the two. K3 and other metrics are not computed. No interpretation.
Inputs: frozen S04R exports and S02 E stratum table, exactly as read by s04r_5_brief_summary.load().
Outputs: 03_Results/S04R_annotation_v2/tables/S04R_D47_sensitivity.csv and .md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "07_checks"))  # S07 repo layout
from s04r_5_brief_summary import RES, load, stratified_share, wkappa  # noqa: E402

LABEL = "D-40 事先登记的敏感性分析，只作描述（D-47）"
MERGES = {"(a) V+C 取较高一档": ["class_V", "class_C"], "(b) V+C+S 取最高一档": ["class_V", "class_C", "class_S"]}


def main() -> None:
    d = load()
    f = d[d.sample_type == "formal"].copy()
    rows = []
    for merge, cols in MERGES.items():
        f["grade"] = f[cols].max(axis=1)
        wide = f.pivot_table(index=["grid_id", "stratum"], columns="rater", values="grade").reset_index()
        assert len(wide) == 393
        # ---- K1 (verbatim from s04r_5_brief_summary, subset = all 393 cells)
        w = wide
        for r in ["M1", "M2"]:
            w = w.assign(**{f"idle_{r}": w[r] >= 2})
        l0 = w[w.stratum == "L0"]
        est = {}
        for r in ["M1", "M2"]:
            e, se = stratified_share(w.rename(columns={f"idle_{r}": "idle"}), "idle")
            est[r] = (e, se)

        def add(metric, stratum, n, m1, m2, mean):
            rows.append({"Merge": merge, "Metric": metric, "Stratum": stratum, "N": n, "M1": m1, "M2": m2, "Mean": mean})

        add("K1：L0 层无开放地比例（合并等级 ≤ 1）", "L0", len(l0), (l0.M1 <= 1).mean(), (l0.M2 <= 1).mean(),
            ((l0.M1 <= 1).mean() + (l0.M2 <= 1).mean()) / 2)
        add("高需求网格有开放地的分层加权比例（合并等级 ≥ 2）", "全部（层权重）", len(w), est["M1"][0], est["M2"][0], (est["M1"][0] + est["M2"][0]) / 2)
        add("上一行的标准误", "全部（层权重）", len(w), est["M1"][1], est["M2"][1], np.nan)
        # ---- K2 (verbatim, grade column replaced)
        strat = wide.groupby("stratum").agg(N=("grid_id", "size"), MeanV_M1=("M1", "mean"), MeanV_M2=("M2", "mean")).reset_index()
        strat["MeanV_mean"] = (strat.MeanV_M1 + strat.MeanV_M2) / 2
        for s in ["L0", "L1", "L2", "L3"]:
            r_ = strat.set_index("stratum").loc[s]
            add("K2：合并等级均值", s, int(r_.N), r_.MeanV_M1, r_.MeanV_M2, r_.MeanV_mean)
        ordinal = wide[wide.stratum.isin(["L0", "L1", "L2", "L3"])].copy()
        ordinal["bin"] = ordinal.stratum.str[1].astype(int)
        kap = {r: wkappa(ordinal.bin, ordinal[r].clip(0, 3), k=4) for r in ["M1", "M2"]}
        add("K2：容量分档与合并等级的二次加权 κ", "L0–L3", len(ordinal), kap["M1"], kap["M2"], (kap["M1"] + kap["M2"]) / 2)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "tables/S04R_D47_sensitivity.csv", index=False, encoding="utf-8-sig")
    md = out.copy()
    for c in ["M1", "M2", "Mean"]:
        md[c] = md[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    lines = ["# S04R D-47 敏感性分析（K1、K2，两种合并口径）", "", f"> {LABEL}。输入为冻结的 S04R 判读数据；K3 未计算。", "",
             "| " + " | ".join(md.columns) + " |", "|" + "|".join("---" for _ in md.columns) + "|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in md.itertuples(index=False)]
    lines += ["", "- “Mean” 为 M1、M2 两人结果的算术平均；标准误一行不报平均。比例与 κ 保留 3 位小数，完整精度见同名 csv。"]
    (RES / "tables/S04R_D47_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
