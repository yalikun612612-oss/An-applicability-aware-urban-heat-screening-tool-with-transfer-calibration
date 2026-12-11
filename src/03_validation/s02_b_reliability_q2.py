"""S02-B (D-16): reliability results rerun for the Q2 DayHeat / NightHeat main targets. CmpFreq unchanged (Step1 cited).

Methods and parameters identical to Step1 Part A (Submission_Package/1_Analysis_Codes/17_revision_r1/01_reanalysis/,
a2-a5; the functions used are copied below, the frozen folder is not modified):
 B.1 validation ladder, 28 predictors: random 5-fold (KFold shuffle, seed), 10 km block, 20 km block, LOCO. HGB all rows; RF only 20 km.
 B.2 nested algorithm selection, 20 km main folds, 5 outer x 4 inner (inner block folds built inside each outer training set with
     the Step1 city-stratified rule, seed SEED + 1000 + 20 + k), HGB vs RF, criterion inner pooled OOF R2 (tie RMSE), final = majority.
 B.3 blockwise increments, two orders (Step1 A3), final algorithm, main folds.
 B.4 LOCO per city: n, R2, MAE, RMSE, bias (mean pred - obs), Bias2 / MSE.
 B.5 transfer calibration (HGB), per held-out city, k = 5/10/20% of its 10 km blocks (Step1 rule, 5 repeats, same RNG):
     (a) local retraining with the k% blocks added to training;  (b) offset only: the LOCO model is not retrained, the mean residual
     on the same k% blocks is subtracted from its predictions. Both evaluated on the same remaining blocks. k = 0 = LOCO. Macau N/A.
 B.6 applicability domain: Step1 A5 classes unchanged; MAE by class and Spearman(DomainPct, |error|) for 20 km CV and LOCO errors.
 B.7 tables/S02_reliability_q2_vs_current.csv: every metric above, Step1 (current) next to Q2.
Targets come from data_access.target(); fold-level checkpoints in data/_ckpt/b/ (cleared at the end of S02).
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

da.set_stage("s02")
SEED = da.SEED
RES = da.results_dir()
CKPT = RES / "data" / "_ckpt" / "b"
TIMING = CKPT / "timing.csv"
OUTCOMES = {"DayHeat": "day", "NightHeat": "night"}
ALGOS = {"HGB": da.make_hgb, "RF": da.make_rf}
GROUPS = {  # = Step1 r1_common.GROUPS
    "terrain": ["elevation_mean", "elevation_min", "elevation_max", "slope_mean", "slope_sd"],
    "blue_green": ["tree_share", "vegetation_share", "water_share", "blue_green_share"],
    "built_morphology": ["built_cover_share", "built_surface_share", "bare_share", "building_height_mean",
                         "building_height_sd", "building_volume_density", "building_height_all_cells_mean"],
    "lcz": ["lcz_built_type", "lcz_mode", "lcz_large_lowrise_share", "lcz_natural_share", "lcz_compact_high_share",
            "lcz_compact_mid_share", "lcz_open_high_share", "lcz_purity"],
    "nightlight": ["nightlight_average_masked_mean_mean_2018_2022", "nightlight_minimum_mean_mean_2018_2022",
                   "nightlight_median_mean_mean_2018_2022", "nightlight_cvg_mean_mean_2018_2022"],
}
ORDERS = {"Order1_main": ["terrain", "blue_green", "built_morphology", "lcz", "nightlight"],
          "Order2_bluegreen_last": ["terrain", "built_morphology", "lcz", "nightlight", "blue_green"]}
ABBR = {"terrain": "T", "blue_green": "BG", "built_morphology": "BM", "lcz": "LCZ", "nightlight": "NL"}
F28 = da.FEATURES28
KS, REPS = [5, 10, 20], 5


def log_timing(step, sec, note=""):
    pd.DataFrame([{"step": step, "seconds": round(sec, 1), "note": note, "at": time.strftime("%H:%M:%S")}]).to_csv(
        TIMING, mode="a", header=not TIMING.exists(), index=False)


def metrics(y, p):
    return da.metrics(y, p)


# ----------------------------------------------------------------------------- copied from Step1 r1_common
def assign_block_folds(grid_block: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    owner = (grid_block.groupby(["block_id", "city_code"]).size().rename("n").reset_index()
             .sort_values(["block_id", "n", "city_code"], ascending=[True, False, True])
             .drop_duplicates("block_id").set_index("block_id")["city_code"])
    rng = np.random.default_rng(seed)
    fold_of = {}
    for city in sorted(owner.unique()):
        blocks = np.array(sorted(owner.index[owner == city]))
        rng.shuffle(blocks)
        start = int(rng.integers(0, n_folds))
        for i, b in enumerate(blocks):
            fold_of[b] = (start + i) % n_folds
    return grid_block["block_id"].map(fold_of).astype(int)


def cv_oof(data, target, feats, algo, scheme, fold_col, tag, predict_all=True, only_first=False):
    """Step1 cv_oof: random = KFold(5, shuffle, SEED) on labelled rows; fold = given column; loco = city_code."""
    folder = CKPT / "cv" / tag / f"{target}_{algo}"
    folder.mkdir(parents=True, exist_ok=True)
    labelled = data.dropna(subset=[target]).reset_index(drop=True)
    if scheme == "random":
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
        splits = [(i, labelled.index[tr], labelled.index[te]) for i, (tr, te) in enumerate(kf.split(np.arange(len(labelled))))]
        frame = labelled
    else:
        key = "city_code" if scheme == "loco" else fold_col
        frame = data.reset_index(drop=True) if predict_all else labelled
        splits = [(k, None, frame.index[frame[key] == k]) for k in sorted(frame[key].dropna().unique())]
    parts = []
    for k, tr_idx, te_idx in splits:
        path = folder / f"fold_{k}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path)); continue
        t = time.time()
        key = "city_code" if scheme == "loco" else fold_col
        train = labelled.loc[tr_idx] if scheme == "random" else labelled[labelled[key] != k]
        test = frame.loc[te_idx]
        model = ALGOS[algo](feats).fit(train[feats], train[target])
        out = pd.DataFrame({"grid_id": test.grid_id.to_numpy(), "city_code": test.city_code.to_numpy(), "fold": str(k),
                            "y": test[target].to_numpy(), "pred": model.predict(test[feats])})
        out.to_parquet(path, index=False)
        log_timing(f"{tag} {target} {algo} fold {k}", time.time() - t, f"{len(feats)} feats ntrain={len(train)}")
        parts.append(out)
        if only_first:
            return out
    oof = pd.concat(parts, ignore_index=True)
    assert oof.grid_id.is_unique
    return oof


def summarize(oof):
    d = oof.dropna(subset=["y"])
    m = metrics(d.y, d.pred)
    fm = [metrics(g.y, g.pred) for _, g in d.groupby("fold") if len(g) > 1]
    return {**m, "FoldR2_min": min(x["R2"] for x in fm), "FoldR2_max": max(x["R2"] for x in fm)}


# ----------------------------------------------------------------------------- B.1 - B.6
LADDER = [(1, "Random 5-fold", "random", None, "ladder_random_28"), (2, "10 km block 5-fold", "fold", "fold_10km", "ladder_block10_28"),
          (3, "20 km block 5-fold", "fold", "fold_20km", "ladder_block20_28"), (4, "Leave-one-city-out", "loco", None, "ladder_loco_28")]


def b1_ladder(t):
    rows = []
    for row, label, scheme, fcol, tag in LADDER:
        for outcome, tn in OUTCOMES.items():
            for algo in (["HGB", "RF"] if fcol == "fold_20km" else ["HGB"]):
                oof = cv_oof(t, da.target(tn), F28, algo, scheme, fcol, tag)
                rows.append({"Row": row, "Validation": label, "Outcome": outcome, "Algorithm": algo, **summarize(oof)})
                print(f"  ladder {label} {outcome} {algo}: R2 {rows[-1]['R2']:.4f}", flush=True)
    return pd.DataFrame(rows)


def b2_nested(t):
    sel = []
    for outcome, tn in OUTCOMES.items():
        target = da.target(tn)
        for k in sorted(t.fold_20km.unique()):
            outer = t[(t.fold_20km != k) & t[target].notna()].copy()
            gb = outer[["grid_id", "city_code", "block20_id"]].rename(columns={"block20_id": "block_id"})
            outer["inner_fold"] = assign_block_folds(gb, 4, SEED + 1000 + 20 + int(k)).to_numpy()
            scores = {}
            for algo in ALGOS:
                oof = cv_oof(outer, target, F28, algo, "fold", "inner_fold", f"nested20_outer{k}", predict_all=False)
                scores[algo] = metrics(oof.y, oof.pred)
                sel.append({"Outcome": outcome, "OuterFold": int(k), "Algorithm": algo, "InnerR2": scores[algo]["R2"],
                            "InnerRMSE": scores[algo]["RMSE"], "InnerN": scores[algo]["N"]})
            best = sorted(ALGOS, key=lambda a: (-scores[a]["R2"], scores[a]["RMSE"]))[0]
            for r in sel[-2:]:
                r["Selected"] = r["Algorithm"] == best
            print(f"  nested {outcome} outer {k}: {best}", flush=True)
    sel = pd.DataFrame(sel)
    final, summ = {}, []
    for outcome, tn in OUTCOMES.items():
        s = sel[(sel.Outcome == outcome) & sel.Selected]
        votes = s.Algorithm.value_counts()
        final[outcome] = votes.index[0]
        parts = []
        for _, r in s.iterrows():
            oof = cv_oof(t, da.target(tn), F28, r.Algorithm, "fold", "fold_20km", "ladder_block20_28")
            parts.append(oof[oof.fold == str(r.OuterFold)])
        summ.append({"Outcome": outcome, "Votes": json.dumps(votes.to_dict()), "FinalAlgorithm": final[outcome],
                     **summarize(pd.concat(parts))})
    return sel, pd.DataFrame(summ), final


def b3_blockwise(t, final):
    rows = []
    for outcome, tn in OUTCOMES.items():
        algo = final[outcome]
        for order, groups in ORDERS.items():
            prev = None
            for step in range(1, len(groups) + 1):
                used = groups[:step]
                feats = [f for f in F28 if any(f in GROUPS[g] for g in used)]
                tag = "ladder_block20_28" if len(feats) == 28 else "blockwise20_" + "-".join(sorted(ABBR[g] for g in used))
                s = summarize(cv_oof(t, da.target(tn), feats, algo, "fold", "fold_20km", tag))
                rows.append({"Outcome": outcome, "Algorithm": algo, "Order": order, "Step": step, "AddedGroup": groups[step - 1],
                             "Groups": " + ".join(used), "NFeat": len(feats), "R2": s["R2"],
                             "DeltaR2": s["R2"] - prev if prev is not None else np.nan, "MAE": s["MAE"], "RMSE": s["RMSE"], "N": s["N"]})
                prev = s["R2"]
    return pd.DataFrame(rows)


def b4_loco(t, final):
    rows = []
    for outcome, tn in OUTCOMES.items():
        oof = cv_oof(t, da.target(tn), F28, final[outcome], "loco", None, "ladder_loco_28").dropna(subset=["y"])
        for city, g in list(oof.groupby("city_code")) + [("ALL (pooled OOF)", oof)]:
            m = metrics(g.y, g.pred)
            res = (g.y - g.pred).to_numpy()
            bias = float(-res.mean())
            mse = float(np.mean(res ** 2))
            rows.append({"Outcome": outcome, "Algorithm": final[outcome], "City": city, "N": m["N"], "R2": m["R2"], "MAE": m["MAE"],
                         "RMSE": m["RMSE"], "Bias": bias, "MSE": mse, "Bias2": bias ** 2, "Bias2Share": bias ** 2 / mse if mse > 0 else np.nan,
                         "R2_after_bias_removal": 1 - float(np.var(res)) / float(np.var(g.y)) if np.var(g.y) > 0 else np.nan})
    return pd.DataFrame(rows)


def b5_calibration(t):
    folder = CKPT / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for outcome, tn in OUTCOMES.items():
        target = da.target(tn)
        loco = cv_oof(t, target, F28, "HGB", "loco", None, "ladder_loco_28").set_index("grid_id")
        lab = t.dropna(subset=[target])
        cities = sorted(lab.city_code.unique())
        for city in cities:
            cg = lab[lab.city_code == city]
            blocks = np.array(sorted(cg.block10_id.unique()))
            nb = len(blocks)
            m0 = metrics(loco.loc[cg.grid_id, "y"], loco.loc[cg.grid_id, "pred"])
            for meth in ["a_local_retrain", "b_offset_only"]:
                rows.append({"Outcome": outcome, "City": city, "Method": meth, "k": 0, "rep": -1, "NBlocks": nb, "NCalBlocks": 0,
                             "NTest": m0["N"], "R2": m0["R2"], "MAE": m0["MAE"], "R2_k0_same_test": m0["R2"], "MAE_k0_same_test": m0["MAE"], "Note": ""})
            if city == "macau":
                for meth in ["a_local_retrain", "b_offset_only"]:
                    for k in KS:
                        rows.append({"Outcome": outcome, "City": city, "Method": meth, "k": k, "rep": -1, "NBlocks": nb,
                                     "Note": "N/A: too few blocks (Step1 补充答复 ③)"})
                continue
            for k in KS:
                m = min(max(1, math.ceil(k / 100 * nb)), nb // 2)
                for rep in range(REPS):
                    path = folder / f"{target}_{city}_k{k}_rep{rep}.json"
                    if path.exists():
                        rows.extend(json.loads(path.read_text(encoding="utf-8"))); continue
                    rng = np.random.default_rng(SEED + 7919 * k + rep + 104729 * cities.index(city))  # = Step1
                    cal = set(rng.choice(blocks, size=m, replace=False))
                    is_cal = cg.block10_id.isin(cal)
                    train = pd.concat([lab[lab.city_code != city], cg[is_cal]])
                    test = cg[~is_cal]
                    tt = time.time()
                    ma = metrics(test[target], da.make_hgb(F28).fit(train[F28], train[target]).predict(test[F28]))
                    # (b) offset only: LOCO model unchanged; subtract its mean residual (pred - obs) on the k% blocks
                    calg = cg[is_cal].grid_id
                    offset = float((loco.loc[calg, "pred"] - loco.loc[calg, "y"]).mean())
                    mb = metrics(loco.loc[test.grid_id, "y"], loco.loc[test.grid_id, "pred"] - offset)
                    m0s = metrics(loco.loc[test.grid_id, "y"], loco.loc[test.grid_id, "pred"])
                    rr = []
                    for meth, mm in [("a_local_retrain", ma), ("b_offset_only", mb)]:
                        rr.append({"Outcome": outcome, "City": city, "Method": meth, "k": k, "rep": rep, "NBlocks": nb, "NCalBlocks": m,
                                   "NTest": mm["N"], "R2": mm["R2"], "MAE": mm["MAE"], "R2_k0_same_test": m0s["R2"],
                                   "MAE_k0_same_test": m0s["MAE"], "Offset": offset if meth == "b_offset_only" else np.nan, "Note": ""})
                    path.write_text(json.dumps(rr), encoding="utf-8")
                    log_timing(f"calibration {target} {city} k{k} rep{rep}", time.time() - tt, "HGB")
                    rows.extend(rr)
            print(f"  calibration {outcome} {city} done", flush=True)
    raw = pd.DataFrame(rows)
    summ = (raw.groupby(["Outcome", "City", "Method", "k"], as_index=False)
            .agg(NBlocks=("NBlocks", "first"), NCalBlocks=("NCalBlocks", "first"), NTest_mean=("NTest", "mean"),
                 R2_mean=("R2", "mean"), R2_sd=("R2", "std"), MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"),
                 R2_k0_same_test=("R2_k0_same_test", "mean"), MAE_k0_same_test=("MAE_k0_same_test", "mean"), Note=("Note", "first")))
    summ["Algorithm"] = "HGB"
    return raw, summ


def b6_domain(t, final):
    dom = da.read_table("registry.r1_appdomain", ["GridID", "DomainPct", "DomainClass"], table="r1_appdomain").rename(columns={"GridID": "grid_id"})
    err, cor = [], []
    for outcome, tn in OUTCOMES.items():
        for source, tag, scheme, fcol in [("LOCO", "ladder_loco_28", "loco", None), ("Block20km_CV", "ladder_block20_28", "fold", "fold_20km")]:
            oof = cv_oof(t, da.target(tn), F28, final[outcome], scheme, fcol, tag).dropna(subset=["y"])
            m = oof.merge(dom, on="grid_id")
            m["AbsErr"] = (m.y - m.pred).abs()
            cor.append({"Outcome": outcome, "ErrorSource": source, "Algorithm": final[outcome], "N": len(m),
                        "Spearman_DomainPct_AbsErr": float(m[["DomainPct", "AbsErr"]].corr(method="spearman").iloc[0, 1])})
            for cls in ["Core", "Edge", "Out"]:
                g = m[m.DomainClass == cls]
                err.append({"Outcome": outcome, "ErrorSource": source, "DomainClass": cls, "N": len(g), "MAE": float(g.AbsErr.mean()),
                            "RMSE": float(np.sqrt((g.AbsErr ** 2).mean()))})
    return pd.DataFrame(err), pd.DataFrame(cor)


# ----------------------------------------------------------------------------- B.7 comparison with Step1 (current)
def compare(ladder, nsel, nsum, bw, loco, cal, derr, dcor):
    r1 = da.path_of("registry.r1_results_dir")
    rd = lambda n: pd.read_csv(r1 / f"{n}.csv", encoding="utf-8-sig")
    rows = []

    def add(section, outcome, metric, key, cur, q2, note=""):
        rows.append({"Section": section, "Outcome": outcome, "Item": key, "Metric": metric, "Current_Step1": cur, "Q2_S02": q2,
                     "Diff_Q2_minus_current": (q2 - cur) if isinstance(cur, (int, float, np.floating)) and isinstance(q2, (int, float, np.floating))
                     and not (pd.isna(cur) or pd.isna(q2)) else np.nan, "Note": note})

    L1 = rd("A2_validation_ladder")
    rowmap = {"Random 5-fold": 2, "10 km block 5-fold": 3, "20 km block 5-fold": 4, "Leave-one-city-out": 5}
    for r in ladder.itertuples():
        c = L1[(L1.Row == rowmap[r.Validation]) & (L1.Outcome == r.Outcome) & (L1.Algorithm == r.Algorithm)].iloc[0]
        for met in ["R2", "MAE", "RMSE", "N"]:
            add("B.1 validation ladder", r.Outcome, met, f"{r.Validation} | {r.Algorithm}", float(c[met]), float(getattr(r, met)))
    S1 = rd("A2_nested_selection")
    for r in nsel[nsel.Selected].itertuples():
        c = S1[(S1.Outcome == r.Outcome) & (S1.OuterFold == r.OuterFold) & S1.Selected].iloc[0]
        add("B.2 nested selection", r.Outcome, "selected algorithm", f"outer fold {r.OuterFold}", c.Algorithm, r.Algorithm)
    for r in nsel.itertuples():
        c = S1[(S1.Outcome == r.Outcome) & (S1.OuterFold == r.OuterFold) & (S1.Algorithm == r.Algorithm)].iloc[0]
        add("B.2 nested selection", r.Outcome, "inner R2", f"outer fold {r.OuterFold} | {r.Algorithm}", float(c.InnerR2), float(r.InnerR2))
    N1 = rd("A2_nested_summary")
    for r in nsum.itertuples():
        c = N1[N1.Outcome == r.Outcome].iloc[0]
        add("B.2 nested selection", r.Outcome, "final algorithm (votes)", "final", f"{c.FinalAlgorithm} {c.Votes}", f"{r.FinalAlgorithm} {r.Votes}")
        add("B.2 nested selection", r.Outcome, "R2", "nested outer performance", float(c.R2), float(r.R2))
    B1 = rd("A3_blockwise")
    for r in bw.itertuples():
        c = B1[(B1.Outcome == r.Outcome) & (B1.Order == r.Order) & (B1.Step == r.Step)].iloc[0]
        for met in ["R2", "DeltaR2"]:
            add("B.3 blockwise", r.Outcome, met, f"{r.Order} step {r.Step} (+{r.AddedGroup})", float(c[met]) if pd.notna(c[met]) else np.nan,
                float(getattr(r, met)), f"algorithm current {c.Algorithm} / Q2 {r.Algorithm}")
    LO = rd("A4_loco_final_by_city"); BD = rd("A4_bias_decomposition")
    for r in loco.itertuples():
        c = LO[(LO.Outcome == r.Outcome) & (LO.City == r.City)].iloc[0]
        cb = BD[(BD.Outcome == r.Outcome) & (BD.City == r.City)].iloc[0]
        for met in ["N", "R2", "MAE", "RMSE", "Bias"]:
            add("B.4 LOCO", r.Outcome, met, r.City, float(c[met]), float(getattr(r, met)))
        add("B.4 LOCO", r.Outcome, "Bias2Share", r.City, float(cb.Bias2Share), float(r.Bias2Share))
    C1 = rd("A4_local_calibration_summary")
    for r in cal.itertuples():
        if r.Method == "a_local_retrain":
            c = C1[(C1.Outcome == r.Outcome) & (C1.City == r.City) & (C1.k == r.k)]
            cR2, cMAE = (float(c.R2_mean.iloc[0]), float(c.MAE_mean.iloc[0])) if len(c) else (np.nan, np.nan)
        else:
            cR2 = cMAE = np.nan  # (b) offset-only did not exist in Step1
        note = r.Note if isinstance(r.Note, str) and r.Note else ("not run in Step1" if r.Method == "b_offset_only" and r.k > 0 else "")
        add("B.5 calibration", r.Outcome, "R2", f"{r.City} | {r.Method} | k={r.k}", cR2, float(r.R2_mean) if pd.notna(r.R2_mean) else np.nan, note)
        add("B.5 calibration", r.Outcome, "MAE", f"{r.City} | {r.Method} | k={r.k}", cMAE, float(r.MAE_mean) if pd.notna(r.MAE_mean) else np.nan, note)
    E1 = rd("A5_domain_error_by_class"); S5 = rd("A5_domain_error_spearman")
    src = {"LOCO": "LOCO", "Block20km_CV": "Block20km_CV"}
    for r in derr.itertuples():
        c = E1[(E1.Outcome == r.Outcome) & (E1.ErrorSource == src[r.ErrorSource]) & (E1.DomainClass == r.DomainClass)].iloc[0]
        add("B.6 applicability domain", r.Outcome, "MAE", f"{r.ErrorSource} | {r.DomainClass}", float(c.MAE), float(r.MAE))
    for r in dcor.itertuples():
        c = S5[(S5.Outcome == r.Outcome) & (S5.ErrorSource == src[r.ErrorSource])].iloc[0]
        add("B.6 applicability domain", r.Outcome, "Spearman(DomainPct, |err|)", r.ErrorSource, float(c.Spearman_DomainPct_AbsErr),
            float(r.Spearman_DomainPct_AbsErr))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    CKPT.mkdir(parents=True, exist_ok=True)
    t = da.load_analysis_table()
    tab = RES / "tables"
    # timing probe: first fold of each algorithm on the 20 km main folds, logged before the full run
    probe = []
    for algo in ["HGB", "RF"]:
        tt = time.time()
        cv_oof(t, da.target("day"), F28, algo, "fold", "fold_20km", "ladder_block20_28", only_first=True)
        probe.append(f"{algo} {time.time() - tt:.1f}s")
    est = "estimate: RF ~2 outcomes x (5 ladder + 20 nested) folds, HGB ~600 fits incl. calibration"
    da.log_run("S02-B timing", Path(__file__).name, t0, time.time(), "one fold (20 km, DayHeat Q2): " + "; ".join(probe) + "; " + est)
    print(probe, flush=True)

    ladder = b1_ladder(t); ladder.to_csv(tab / "S02_B1_validation_ladder.csv", index=False, encoding="utf-8-sig")
    nsel, nsum, final = b2_nested(t)
    nsel.to_csv(tab / "S02_B2_nested_selection.csv", index=False, encoding="utf-8-sig")
    nsum.to_csv(tab / "S02_B2_nested_summary.csv", index=False, encoding="utf-8-sig")
    bw = b3_blockwise(t, final); bw.to_csv(tab / "S02_B3_blockwise.csv", index=False, encoding="utf-8-sig")
    loco = b4_loco(t, final); loco.to_csv(tab / "S02_B4_loco_by_city.csv", index=False, encoding="utf-8-sig")
    raw, cal = b5_calibration(t)
    cal.to_csv(tab / "S02_B5_calibration_summary.csv", index=False, encoding="utf-8-sig")
    derr, dcor = b6_domain(t, final)
    derr.to_csv(tab / "S02_B6_domain_error_by_class.csv", index=False, encoding="utf-8-sig")
    dcor.to_csv(tab / "S02_B6_domain_error_spearman.csv", index=False, encoding="utf-8-sig")
    comp = compare(ladder, nsel, nsum, bw, loco, cal, derr, dcor)
    comp.to_csv(tab / "S02_reliability_q2_vs_current.csv", index=False, encoding="utf-8-sig")
    tm = pd.read_csv(TIMING)
    da.log_run("S02-B", Path(__file__).name, t0, time.time(),
               f"final algorithm {final}; fits {len(tm)}, fit seconds {tm.seconds.sum():.0f}",
               [str(da.path_of("shared.analysis_table_r2")), str(da.path_of("registry.r1_appdomain")), str(da.path_of("registry.r1_results_dir"))])
    print(nsum.to_string()); print(ladder.to_string())


if __name__ == "__main__":
    main()
