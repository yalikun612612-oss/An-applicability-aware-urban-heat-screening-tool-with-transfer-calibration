"""S04R 判读结果简要汇报（作者 2026-12-07 要求；D-44 已接受当前结果为最终结果）。

顺序遵循 D-40：先质量（K6、K7、K4），后实质（K1、K2、K5 的 K1 部分）。K3 需要 OSM 去重分档，
留待正式任务书。种子 20260719。只读输入，输出写入 03_Results/S04R_annotation_v2/tables/S04R_brief_*.csv。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07
from repo_config import CFG, REBUILD_ROOT  # S07: from config/paths.yaml
ROOT = REBUILD_ROOT  # S07
ANN = ROOT / "01_Shared/data/annotation"
RES = ROOT / "03_Results/S04R_annotation_v2"
SEED = 20260719
N_STRATUM = {"L0": 10250, "L1": 395, "L2": 414, "L3": 465, "LC": 502}  # S02 E 节抽样框
RATERS = {"M1": Path(CFG["s04r"]["rater_export_M1"]), "M2": Path(CFG["s04r"]["rater_export_M2"])}  # S07: non-public exports


def load() -> pd.DataFrame:
    key = pd.read_csv(RES / "data/annotation/S04R_annotation_key_v2.csv")
    s02 = pd.read_csv(ROOT / "03_Results/S02_foundation_update/data/annotation/S02_annotation_key.csv")
    chk = pd.read_csv(RES / "data/S04R_check_cells.csv")
    parts = []
    for page, path in RATERS.items():
        d = pd.read_csv(path)
        d = d.merge(key[key.page == page][["code", "grid_id", "sample_type", "check_type"]], left_on="cell_code", right_on="code", validate="one_to_one")
        d["rater"] = page
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d = d.merge(s02[["grid_id", "stratum"]], on="grid_id", how="left")
    d = d.merge(chk[["grid_id", "candidate_code", "type", "expected_rule"]], on="grid_id", how="left")
    return d


def check_pass(r) -> bool:
    v, c, n, s = r.class_V, r.class_C, r.class_N, r.class_S
    if r.expected_rule == "VCN_le1":
        return max(v, c, n) <= 1
    if r.expected_rule == "VCNS_eq0":
        return max(v, c, n, s) == 0
    if r.expected_rule == "anyVCN_ge3":
        return max(v, c, n) >= 3
    raise ValueError(r.expected_rule)


def wkappa(a, b, k=5) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int)
    o = np.zeros((k, k))
    np.add.at(o, (a, b), 1)
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    w = np.subtract.outer(np.arange(k), np.arange(k)) ** 2 / (k - 1) ** 2
    return 1 - (w * o).sum() / (w * e).sum()


def stratified_share(f: pd.DataFrame, col: str) -> tuple[float, float]:
    """层权重估计 P(col) 及标准误（各层按抽样框 N 加权）。"""
    tot = sum(N_STRATUM.values())
    est = var = 0.0
    for h, g in f.groupby("stratum"):
        w = N_STRATUM[h] / tot
        p = g[col].mean()
        est += w * p
        var += w ** 2 * p * (1 - p) / max(len(g) - 1, 1)
    return est, var ** 0.5


def main() -> None:
    d = load()
    out = RES / "tables"
    rng = np.random.default_rng(SEED)

    # ---- K6 检验方格
    chk = d[d.sample_type == "check"].copy()
    chk["pass"] = chk.apply(check_pass, axis=1)
    k6 = chk.groupby("rater").agg(CheckCells=("pass", "size"), Passed=("pass", "sum")).reset_index()
    k6["K6"] = np.where(k6.Passed >= 17, "通过", "作废线（≤16）")
    k6_detail = chk.groupby(["rater", "type"]).agg(N=("pass", "size"), Passed=("pass", "sum")).reset_index()

    # ---- K7 操作记录
    d["no_ops"] = (d.ops_zoom + d.ops_drag + d.ops_subgrid_toggle + d.ops_divider_drag) == 0
    d["hidden_gt50"] = d.ops_hidden_ms > 0.5 * d.ops_effective_ms
    d["eff_lt30s"] = d.ops_effective_ms < 30000
    k7 = d.groupby("rater").agg(NoOpsShare=("no_ops", "mean"), HiddenGt50Share=("hidden_gt50", "mean"),
                                EffLt30sShare=("eff_lt30s", "mean"), MedianEffectiveSec=("ops_effective_ms", lambda x: x.median() / 1000),
                                TotalEffectiveHours=("ops_effective_ms", lambda x: x.sum() / 3.6e6)).reset_index()
    k7["K7"] = np.where(k7[["NoOpsShare", "HiddenGt50Share", "EffLt30sShare"]].max(axis=1) > 0.20, "操作异常", "正常")

    # ---- 正式样本宽表
    f = d[d.sample_type == "formal"]
    wide = f.pivot_table(index=["grid_id", "stratum"], columns="rater", values="class_V").reset_index()
    wide_date = f.pivot_table(index="grid_id", columns="rater", values="imagery_date_outside_2020_2022").reset_index()
    wide = wide.merge(wide_date.rename(columns={"M1": "out_M1", "M2": "out_M2"}), on="grid_id")
    assert len(wide) == 393

    # ---- K4 两人一致性
    kap = wkappa(wide.M1, wide.M2)
    boots = [wkappa(*wide.sample(len(wide), replace=True, random_state=int(rng.integers(1e9)))[["M1", "M2"]].T.values) for _ in range(2000)]
    k4 = pd.DataFrame([{"WeightedKappa_V": kap, "CI_low": np.quantile(boots, .025), "CI_high": np.quantile(boots, .975),
                        "ExactAgreement": (wide.M1 == wide.M2).mean(), "Within1Agreement": ((wide.M1 - wide.M2).abs() <= 1).mean(), "N": len(wide)}])
    k4["K4"] = np.select([kap >= .6, kap >= .4], ["≥0.60 照常", "0.40–0.60 提示性"], "<0.40 只作描述")

    # ---- K1 / K2 / K5
    rows = []
    for subset, mask in [("全部 393 格", np.ones(len(wide), bool)), ("K5：剔除影像日期超出 2020–2022", (wide.out_M1 == 0).to_numpy())]:
        w = wide[mask]
        for r in ["M1", "M2"]:
            w = w.assign(**{f"idle_{r}": w[r] >= 2})
        l0 = w[w.stratum == "L0"]
        est = {}
        for r in ["M1", "M2"]:
            e, se = stratified_share(w.rename(columns={f"idle_{r}": "idle"}), "idle")
            est[r] = (e, se)
        rows.append({
            "Subset": subset, "N": len(w), "L0_N": len(l0),
            "K1_L0_NoIdle_M1": (l0.M1 <= 1).mean(), "K1_L0_NoIdle_M2": (l0.M2 <= 1).mean(),
            "K1_L0_NoIdle_mean": ((l0.M1 <= 1).mean() + (l0.M2 <= 1).mean()) / 2,
            "HighDemand_IdleShare_M1": est["M1"][0], "SE_M1": est["M1"][1],
            "HighDemand_IdleShare_M2": est["M2"][0], "SE_M2": est["M2"][1],
            "HighDemand_IdleShare_mean": (est["M1"][0] + est["M2"][0]) / 2,
        })
    k1 = pd.DataFrame(rows)
    m = k1.iloc[0].K1_L0_NoIdle_mean
    k1["K1"] = np.select([k1.K1_L0_NoIdle_mean >= .8, k1.K1_L0_NoIdle_mean >= .65], ["≥0.80 成立", "0.65–0.80 改写措辞"], "<0.65 容量指标不成立")

    strat = wide.groupby("stratum").agg(N=("grid_id", "size"), MeanV_M1=("M1", "mean"), MeanV_M2=("M2", "mean"),
                                        IdleShare_M1=("M1", lambda x: (x >= 2).mean()), IdleShare_M2=("M2", lambda x: (x >= 2).mean())).reset_index()
    strat["MeanV_mean"] = (strat.MeanV_M1 + strat.MeanV_M2) / 2
    ordinal = wide[wide.stratum.isin(["L0", "L1", "L2", "L3"])].copy()
    ordinal["bin"] = ordinal.stratum.str[1].astype(int)
    k2 = pd.DataFrame([{"rater": r, "WeightedKappa_bin_vs_V": wkappa(ordinal.bin, ordinal[r].clip(0, 3), k=4),
                        "Monotone_L0toL3": bool(np.all(np.diff(strat.set_index("stratum").loc[["L0", "L1", "L2", "L3"], f"MeanV_{r}"].values) > 0))}
                       for r in ["M1", "M2"]])

    # ---- 描述：四类等级分布（两人合计）
    dist = f.melt(id_vars=["rater"], value_vars=["class_V", "class_C", "class_N", "class_S"], var_name="Class", value_name="Grade") \
            .groupby(["rater", "Class", "Grade"]).size().unstack(fill_value=0).reset_index()

    for name, frame in {"K6_check": k6, "K6_check_by_type": k6_detail, "K7_ops": k7, "K4_agreement": k4, "K1_K5": k1,
                        "K2_by_stratum": strat, "K2_kappa": k2, "grade_distribution": dist}.items():
        frame.to_csv(out / f"S04R_brief_{name}.csv", index=False, encoding="utf-8-sig")
        print(f"== {name}\n{frame.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
