"""A4: LOCO full table (final algorithm), local calibration (HGB only), bias decomposition.

Local calibration (补充答复 ③ + 执行补充): for each held-out city except Macau, add ceil(k% x n_blocks) of its
10 km blocks (min 1; remaining test blocks >= 50% of the city's blocks) to the training set, k = 5/10/20,
5 random repeats, evaluate on the remaining blocks. HGB for every outcome (RF final algorithms are replaced
by HGB here and flagged). k = 0 is plain LOCO HGB on the whole city; the same LOCO HGB predictions are also
scored on each repeat's remaining blocks (k0_same_test) for a like-for-like comparison.
Blocks: geometric 10 km blocks restricted to the held-out city's grids.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

import sys as _s07_sys  # S07: helper modules live in src/00_common
from pathlib import Path as _S07Path  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "00_common"))  # S07
from r1_common import *
from a2_validation_ladder import with_folds, main_fold_km

KS = [5, 10, 20]
REPS = 5
CAL_ALGO = "hist_gradient_boosting"


def loco_table(final):
    algo_full = {v: k for k, v in ALGO_SHORT.items()}
    data = load_frame()
    f28 = features28(data)
    rows, dec = [], []
    for outcome in OUTCOMES:
        oof = cv_oof(data, outcome, f28, algo_full[final[outcome]], "loco", None, "ladder_loco_28").dropna(subset=["y"])
        s = unit_scale(outcome)
        groups = list(oof.groupby("city_code")) + [("ALL (pooled OOF)", oof)]
        for city, g in groups:
            m = metrics(g.y, g.pred)
            res = (g.y - g.pred).to_numpy() * s
            bias = float(-res.mean())  # mean(pred - y)
            mse = float(np.mean(res ** 2))
            var_res = float(np.var(res))
            vary = float(np.var(g.y)) * s * s
            rho = float(pd.Series(g.pred.to_numpy()).corr(pd.Series(g.y.to_numpy()), method="spearman"))
            rows.append({"Outcome": outcome, "Algorithm": final[outcome], "City": city, "N": m["N"], "R2": m["R2"],
                         "MAE": m["MAE"] * s, "RMSE": m["RMSE"] * s, "TargetVar": vary, "Bias": bias})
            dec.append({"Outcome": outcome, "City": city, "N": m["N"], "MSE": mse, "Bias2": bias ** 2, "ResidualVar": var_res,
                        "Bias2Share": bias ** 2 / mse if mse > 0 else np.nan, "R2": m["R2"],
                        "R2_after_bias_removal": 1 - var_res / vary if vary > 0 else np.nan, "Spearman_pred_obs": rho,
                        "Dominant": "overall shift (bias)" if bias ** 2 >= 0.5 * mse else "ranking/dispersion error"})
    return pd.DataFrame(rows), pd.DataFrame(dec)


def local_calibration():
    data = with_folds(load_frame())
    f28 = features28(data)
    folder = CKPT / "local_calibration"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for outcome in OUTCOMES:
        target = TARGETS[outcome]
        s = unit_scale(outcome)
        loco = cv_oof(data, outcome, f28, CAL_ALGO, "loco", None, "ladder_loco_28").set_index("grid_id")
        lab = data.dropna(subset=[target])
        for city in sorted(lab.city_code.unique()):
            cg = lab[lab.city_code == city]
            blocks = np.array(sorted(cg.block10.unique()))
            nb = len(blocks)
            m0 = metrics(loco.loc[cg.grid_id, "y"], loco.loc[cg.grid_id, "pred"])
            rows.append({"Outcome": outcome, "City": city, "k": 0, "rep": -1, "NBlocks": nb, "NCalBlocks": 0,
                         "NTest": m0["N"], "R2": m0["R2"], "MAE": m0["MAE"] * s, "R2_k0_same_test": m0["R2"],
                         "MAE_k0_same_test": m0["MAE"] * s, "Note": ""})
            if city == "macau":
                for k in KS:
                    rows.append({"Outcome": outcome, "City": city, "k": k, "rep": -1, "NBlocks": nb, "NCalBlocks": np.nan,
                                 "NTest": np.nan, "R2": np.nan, "MAE": np.nan, "Note": "N/A: too few blocks (补充答复 ③)"})
                continue
            for k in KS:
                m = max(1, math.ceil(k / 100 * nb))
                m = min(m, nb // 2)
                for rep in range(REPS):
                    path = folder / f"{outcome}_{city}_k{k}_rep{rep}.json"
                    if path.exists():
                        rows.append(json.loads(path.read_text(encoding="utf-8"))); continue
                    rng = np.random.default_rng(SEED + 7919 * k + rep + 104729 * (sorted(lab.city_code.unique()).index(city)))
                    cal = set(rng.choice(blocks, size=m, replace=False))
                    is_cal = cg.block10.isin(cal)
                    train = pd.concat([lab[lab.city_code != city], cg[is_cal]])
                    test = cg[~is_cal]
                    t = time.time()
                    model = make_model(CAL_ALGO, f28)
                    model.fit(train[f28], train[target])
                    mm = metrics(test[target], model.predict(test[f28]))
                    m0s = metrics(loco.loc[test.grid_id, "y"], loco.loc[test.grid_id, "pred"])
                    r = {"Outcome": outcome, "City": city, "k": k, "rep": rep, "NBlocks": nb, "NCalBlocks": m,
                         "NTest": mm["N"], "R2": mm["R2"], "MAE": mm["MAE"] * s, "R2_k0_same_test": m0s["R2"],
                         "MAE_k0_same_test": m0s["MAE"] * s, "Note": ""}
                    write_json(r, path)
                    log_timing(f"localcal {outcome} {city} k{k} rep{rep}", time.time() - t, "HGB")
                    rows.append(r)
            print(f"  local calibration {outcome} {city} done", flush=True)
    raw = pd.DataFrame(rows)
    summ = (raw.groupby(["Outcome", "City", "k"], as_index=False)
            .agg(NBlocks=("NBlocks", "first"), NCalBlocks=("NCalBlocks", "first"), NTest_mean=("NTest", "mean"),
                 R2_mean=("R2", "mean"), R2_sd=("R2", "std"), MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"),
                 R2_k0_same_test=("R2_k0_same_test", "mean"), MAE_k0_same_test=("MAE_k0_same_test", "mean"),
                 Note=("Note", "first")))
    summ["Algorithm"] = "HGB"
    return raw, summ


def main() -> None:
    t0 = time.time()
    info = json.loads((OUT / "A2_final_algorithm.json").read_text(encoding="utf-8"))
    loco, dec = loco_table(info["final_algorithm"])
    save(loco, "A4_loco_final_by_city")
    save(dec, "A4_bias_decomposition")
    raw, summ = local_calibration()
    save(raw, "A4_local_calibration_raw")
    save(summ, "A4_local_calibration_summary")
    note = "local calibration HGB for all outcomes; final algorithms " + json.dumps(info["final_algorithm"])
    log_run("a4_loco_calibration.py", t0, time.time(), note)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
