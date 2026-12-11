"""S03-A (D-26): transfer calibration protocols P0-P4, pre-set selection rule, nested (leave-one-city-out) selection.

For every held-out city c (Macau N/A) the LOCO HGB model (28 predictors, Step1 / 06.make_model settings, trained without c)
predicts c. Calibration blocks: k% of c's 10 km blocks (k = 5, 10, 20), ceil(k% x n_blocks), at least 1, test blocks >= 50%;
5 repeats; the RNG is the Step1 / S02 B5 formula, so every protocol uses the same calibration and test blocks.
  P0 no correction                       pred
  P1 always offset                       pred - mean residual on calibration grids (residual = pred - obs)
  P2 offset if significant               block-mean residuals r_b (m blocks); t = mean(r_b) / (sd(r_b)/sqrt(m)); |t| >= 2 -> P1, else P0
                                         (m = 1: t undefined -> no correction)
  P3 shrunken offset                     P1 offset x tau2 / (tau2 + s2/m); s2 = variance of the block-mean residuals;
                                         tau2 = variance (ddof 1) of the LOCO mean residuals of the OTHER cities (no information from c);
                                         m = 1: s2 = median over the other cities of the variance of their LOCO 10 km block-mean residuals
  P4 local retraining                    calibration grids added to the training set (= S02 B5(a))
Metrics on the test blocks: R2, MAE, bias (mean pred - obs). CmpFreq MAE / bias in percentage points.
CmpFreq LOCO predictions are regenerated here with the Step1 settings (HGB, 28 predictors, Q2-P20 target) and checked against
Step1 A4 (LOCO by city).
Selection (pre-set): main = lowest median city MAE at k = 5; robustness = the protocol's MAE in every city <= 1.10 x P0 MAE,
otherwise the next protocol by the main criterion. Nested: for each city c the rule is applied to the other 9 cities, and the
selected protocol is evaluated on c. Each outcome separately; unified protocol = lowest sum of main-criterion ranks.
Outputs: tables/S03_A_protocol_by_city.csv, tables/S03_A_protocol_selection.csv, figures/S03_A_protocol_curves.png;
per-grid test predictions for S03-B in data/_ckpt/a/ (cleared at the end of S03).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

da.set_stage("s03")
SEED = da.SEED
RES = da.results_dir()
CK = RES / "data" / "_ckpt" / "a"
F28 = da.FEATURES28
OUTCOMES = {"DayHeat": "day", "NightHeat": "night", "CmpFreq": "cmp"}
SCALE = {"DayHeat": 1.0, "NightHeat": 1.0, "CmpFreq": 100.0}
KS, REPS = [5, 10, 20], 5
PROTOS = ["P0", "P1", "P2", "P3", "P4"]


def metrics(y, p, s):
    y = np.asarray(y, float); p = np.asarray(p, float)
    r = p - y
    return {"R2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), "MAE": float(np.abs(r).mean() * s), "Bias": float(r.mean() * s),
            "N": int(len(y))}


def loco_preds(t, target):
    path = CK / f"loco_{target}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    lab = t.dropna(subset=[target])
    out = []
    for c in sorted(lab.city_code.unique()):
        tt = time.time()
        m = da.make_hgb(F28).fit(lab.loc[lab.city_code != c, F28], lab.loc[lab.city_code != c, target])
        g = lab[lab.city_code == c]
        out.append(pd.DataFrame({"grid_id": g.grid_id.values, "city_code": c, "block10_id": g.block10_id.values, "y": g[target].values,
                                 "pred": m.predict(g[F28])}))
        log_timing(f"LOCO {target} {c}", time.time() - tt)
    o = pd.concat(out, ignore_index=True)
    o.to_parquet(path, index=False)
    return o


def log_timing(step, sec):
    p = CK / "timing.csv"
    pd.DataFrame([{"step": step, "seconds": round(sec, 1)}]).to_csv(p, mode="a", header=not p.exists(), index=False)


def run_outcome(t, outcome):
    target = da.target(OUTCOMES[outcome]); s = SCALE[outcome]
    loco = loco_preds(t, target)
    loco["res"] = loco.pred - loco.y
    lab = t.dropna(subset=[target])
    cities = sorted(lab.city_code.unique())
    city_mean_res = loco.groupby("city_code").res.mean()
    block_var = loco.groupby(["city_code", "block10_id"]).res.mean().groupby("city_code").var(ddof=1)
    rows, preds = [], []
    for c in cities:
        lc = loco[loco.city_code == c].set_index("grid_id")
        cg = lab[lab.city_code == c]
        blocks = np.array(sorted(cg.block10_id.unique())); nb = len(blocks)
        m0 = metrics(lc.y, lc.pred, s)
        rows.append({"Outcome": outcome, "City": c, "Protocol": "P0", "k": 0, "rep": -1, "NBlocks": nb, "NCal": 0, **m0, "Note": "LOCO, whole city"})
        if c == "macau":
            for pr in PROTOS:
                for k in KS:
                    rows.append({"Outcome": outcome, "City": c, "Protocol": pr, "k": k, "rep": -1, "NBlocks": nb, "Note": "N/A: too few blocks"})
            continue
        others = [x for x in city_mean_res.index if x != c]
        tau2 = float(city_mean_res[others].var(ddof=1))
        s2_fallback = float(block_var[[x for x in others if x in block_var.index]].median())
        for k in KS:
            m = min(max(1, math.ceil(k / 100 * nb)), nb // 2)
            for rep in range(REPS):
                path = CK / f"{target}_{c}_k{k}_rep{rep}.parquet"
                if path.exists():
                    d = pd.read_parquet(path)
                else:
                    rng = np.random.default_rng(SEED + 7919 * k + rep + 104729 * cities.index(c))  # Step1 / S02 B5 formula
                    cal = set(rng.choice(blocks, size=m, replace=False))
                    is_cal = cg.block10_id.isin(cal)
                    calg, test = cg[is_cal], cg[~is_cal]
                    rc = lc.loc[calg.grid_id]
                    off1 = float(rc.res.mean())
                    bm = rc.groupby("block10_id").res.mean()
                    if len(bm) >= 2:
                        sd = float(bm.std(ddof=1)); tstat = float(bm.mean() / (sd / math.sqrt(len(bm)))) if sd > 0 else np.inf
                        s2 = float(bm.var(ddof=1))
                    else:
                        tstat, s2 = np.nan, s2_fallback
                    off2 = off1 if (np.isfinite(tstat) and abs(tstat) >= 2) or (tstat == np.inf) else 0.0
                    shrink = tau2 / (tau2 + s2 / len(bm))
                    off3 = off1 * shrink
                    tt = time.time()
                    tr = pd.concat([lab[lab.city_code != c], calg])
                    p4 = da.make_hgb(F28).fit(tr[F28], tr[target]).predict(test[F28])
                    log_timing(f"P4 {target} {c} k{k} rep{rep}", time.time() - tt)
                    base = lc.loc[test.grid_id, "pred"].to_numpy()
                    d = pd.DataFrame({"grid_id": test.grid_id.values, "y": test[target].values, "P0": base, "P1": base - off1,
                                      "P2": base - off2, "P3": base - off3, "P4": p4})
                    d.attrs = {}
                    meta = {"m": len(bm), "offset_P1": off1, "t": tstat, "P2_applied": bool(off2 != 0), "tau2": tau2, "s2": s2, "shrink": shrink}
                    d["meta"] = json.dumps(meta)
                    d.to_parquet(path, index=False)
                meta = json.loads(d.meta.iloc[0])
                for pr in PROTOS:
                    rows.append({"Outcome": outcome, "City": c, "Protocol": pr, "k": k, "rep": rep, "NBlocks": nb, "NCal": meta["m"],
                                 **metrics(d.y, d[pr], s), "Note": "", "P2_applied": meta["P2_applied"], "t_stat": meta["t"],
                                 "shrink_P3": meta["shrink"], "offset_P1": meta["offset_P1"] * s})
                preds.append(d.drop(columns="meta").assign(city_code=c, k=k, rep=rep))
        print(f"  {outcome} {c} done", flush=True)
    pd.concat(preds, ignore_index=True).to_parquet(CK / f"preds_{outcome}.parquet", index=False)
    return pd.DataFrame(rows), loco


def select(city_mae: pd.DataFrame) -> tuple[str, list]:
    """city_mae: index city, columns protocols, MAE at k = 5 (mean of reps). Pre-set rule."""
    order = city_mae.median().sort_values(kind="stable")
    trace = []
    for pr in order.index:
        ok = bool((city_mae[pr] <= 1.10 * city_mae["P0"]).all())
        trace.append({"protocol": pr, "median_MAE": float(order[pr]), "max_ratio_to_P0": float((city_mae[pr] / city_mae["P0"]).max()), "passes": ok})
        if ok:
            return pr, trace
    return "P0", trace


def main():
    t0 = time.time()
    CK.mkdir(parents=True, exist_ok=True)
    t = da.load_analysis_table()
    # timing probe
    tt = time.time()
    lab = t.dropna(subset=[da.target("day")])
    da.make_hgb(F28).fit(lab.loc[lab.city_code != "guangzhou", F28], lab.loc[lab.city_code != "guangzhou", da.target("day")])
    da.log_run("S03-A timing", Path(__file__).name, t0, time.time(),
               f"one LOCO HGB fit (DayHeat, without guangzhou): {time.time() - tt:.1f}s; expected ~33 LOCO + 450 P4 fits")
    allrows, sel_rows, nested_rows = [], [], []
    ranks = {}
    for outcome in OUTCOMES:
        rows, loco = run_outcome(t, outcome)
        if outcome == "CmpFreq":  # check regenerated LOCO against Step1 A4
            a4 = pd.read_csv(da.path_of("registry.r1_results_dir") / "A4_loco_final_by_city.csv", encoding="utf-8-sig")
            a4 = a4[(a4.Outcome == "CmpFreq")].set_index("City")
            mine = loco.groupby("city_code").apply(lambda g: metrics(g.y, g.pred, 1)["R2"])
            diff = float((mine - a4.R2.reindex(mine.index)).abs().max())
            sel_rows.append({"Outcome": "CmpFreq", "Step": "check: regenerated LOCO vs Step1 A4 (R2 by city)", "Detail": f"max |diff| = {diff:.2e}"})
            assert diff < 1e-9, diff
        allrows.append(rows)
        r = rows[rows.rep >= 0]
        city_mae = r[r.k == 5].groupby(["City", "Protocol"]).MAE.mean().unstack()
        chosen, trace = select(city_mae)
        ranks[outcome] = city_mae.median().rank(method="min")
        for tr in trace:
            sel_rows.append({"Outcome": outcome, "Step": f"rule on all 10 cities: {tr['protocol']}", "Detail": json.dumps(tr)})
        sel_rows.append({"Outcome": outcome, "Step": "SELECTED (all 10 cities)", "Detail": chosen})
        for c in city_mae.index:
            pr, _ = select(city_mae.drop(index=c))
            g = r[(r.City == c) & (r.k == 5) & (r.Protocol == pr)]
            g0 = r[(r.City == c) & (r.k == 5) & (r.Protocol == "P0")]
            nested_rows.append({"Outcome": outcome, "City": c, "SelectedWithoutCity": pr, "R2": g.R2.mean(), "MAE": g.MAE.mean(), "Bias": g.Bias.mean(),
                                "R2_P0": g0.R2.mean(), "MAE_P0": g0.MAE.mean()})
        print(outcome, chosen, flush=True)
    rows = pd.concat(allrows, ignore_index=True)
    # by-city table: 5-repeat mean and range
    r = rows[rows.rep >= 0]
    agg = (r.groupby(["Outcome", "Protocol", "k", "City"]).agg(NBlocks=("NBlocks", "first"), NCal=("NCal", "first"), N_test_mean=("N", "mean"),
           R2_mean=("R2", "mean"), R2_min=("R2", "min"), R2_max=("R2", "max"), MAE_mean=("MAE", "mean"), MAE_min=("MAE", "min"), MAE_max=("MAE", "max"),
           Bias_mean=("Bias", "mean"), Bias_min=("Bias", "min"), Bias_max=("Bias", "max"), P2_applied_share=("P2_applied", "mean"),
           shrink_P3_mean=("shrink_P3", "mean")).reset_index())
    k0 = rows[rows.k == 0].rename(columns={"R2": "R2_mean", "MAE": "MAE_mean", "Bias": "Bias_mean", "N": "N_test_mean"})
    na = rows[rows.Note.astype(str).str.startswith("N/A")][["Outcome", "Protocol", "k", "City", "NBlocks", "Note"]]
    agg = pd.concat([k0[["Outcome", "Protocol", "k", "City", "NBlocks", "N_test_mean", "R2_mean", "MAE_mean", "Bias_mean", "Note"]], agg, na],
                    ignore_index=True).sort_values(["Outcome", "Protocol", "k", "City"])
    agg.to_csv(RES / "tables" / "S03_A_protocol_by_city.csv", index=False, encoding="utf-8-sig")
    # unified
    rk = pd.DataFrame(ranks)
    rk["rank_sum"] = rk.sum(axis=1)
    for pr, row in rk.sort_values("rank_sum").iterrows():
        sel_rows.append({"Outcome": "ALL (unified)", "Step": f"rank sum {pr}", "Detail": json.dumps({k: float(v) for k, v in row.items()})})
    sel_rows.append({"Outcome": "ALL (unified)", "Step": "SELECTED (unified, lowest rank sum)", "Detail": rk.rank_sum.idxmin()})
    nested = pd.DataFrame(nested_rows)
    for o, g in nested.groupby("Outcome"):
        sel_rows.append({"Outcome": o, "Step": "nested: median over cities", "Detail": json.dumps({"R2": float(g.R2.median()), "MAE": float(g.MAE.median()),
                         "R2_P0": float(g.R2_P0.median()), "MAE_P0": float(g.MAE_P0.median()), "selections": g.SelectedWithoutCity.value_counts().to_dict()})})
    sel = pd.concat([pd.DataFrame(sel_rows), nested.assign(Step="nested: city").rename(columns={"SelectedWithoutCity": "Detail"})], ignore_index=True)
    sel.to_csv(RES / "tables" / "S03_A_protocol_selection.csv", index=False, encoding="utf-8-sig")
    # figure: median city MAE vs k
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    med = r.groupby(["Outcome", "Protocol", "k", "City"]).MAE.mean().groupby(["Outcome", "Protocol", "k"]).median().reset_index()
    names = {"P0": "P0 no correction", "P1": "P1 always offset", "P2": "P2 offset if |t| ≥ 2", "P3": "P3 shrunken offset", "P4": "P4 local retraining"}
    colors = {"P0": "#6b6b6b", "P1": "#1f5fa8", "P2": "#3f9e8f", "P3": "#d08c2b", "P4": "#b5485d"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, o in zip(axes, OUTCOMES):
        for pr in PROTOS:
            g = med[(med.Outcome == o) & (med.Protocol == pr)]
            ax.plot(g.k, g.MAE, marker="o", ms=4, lw=1.6, color=colors[pr], label=names[pr])
        ax.set_title(o, fontsize=11); ax.set_xticks(KS); ax.set_xlabel("calibration blocks k (%)")
        ax.set_ylabel("median city MAE (" + ("pp" if o == "CmpFreq" else "°C") + ")")
        ax.grid(alpha=0.25, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "figures" / "S03_A_protocol_curves.png", dpi=200)
    tm = pd.read_csv(CK / "timing.csv")
    da.log_run("S03-A", Path(__file__).name, t0, time.time(), f"fits {len(tm)}, fit seconds {tm.seconds.sum():.0f}; " +
               "; ".join(f"{s.Outcome}: {s.Detail}" for s in pd.DataFrame(sel_rows).itertuples() if s.Step.startswith("SELECTED")),
               [str(da.path_of("shared.analysis_table_r2")), str(da.path_of("registry.r1_results_dir"))])
    print(pd.DataFrame(sel_rows).to_string())


if __name__ == "__main__":
    main()
