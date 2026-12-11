"""A2: validation ladder (rows 1-5, HGB and RF), nested 5x4 block CV algorithm selection on the main fold.

Row 1 random 5-fold, 34 predictors | Row 2 random 5-fold, 28 | Row 3 10 km block 5-fold, 28
Row 4 20 km block 5-fold, 28       | Row 5 LOCO, 28 (per city + pooled 11-city OOF)
Nested: outer = main block folds; inner = 4 block folds built inside each outer training set with the same
block size and city-stratified rule. Selection criterion = pooled inner OOF R2 (tie: RMSE). Final = majority.
Stop rule: final-algorithm main-fold R2 < 0.5 for any outcome, or reproduction failure -> STOP_PartA.md.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import sys as _s07_sys  # S07: helper modules live in src/00_common
from pathlib import Path as _S07Path  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "00_common"))  # S07
from r1_common import *


def with_folds(data: pd.DataFrame) -> pd.DataFrame:
    for km in [10, 20]:
        f = pd.read_parquet(OUT / f"folds_block{km}km.parquet")[["grid_id", "block_id", "fold"]]
        data = data.merge(f.rename(columns={"block_id": f"block{km}", "fold": f"fold{km}"}), on="grid_id", validate="one_to_one")
    return data


def main_fold_km() -> int:
    return int(json.loads((OUT / "A1_main_fold_selection.json").read_text(encoding="utf-8"))["main_fold_km"])


ROWS = [
    (1, "Random 5-fold", "random", None, "34", "ladder_random_34"),
    (2, "Random 5-fold", "random", None, "28", "ladder_random_28"),
    (3, "10 km block 5-fold", "fold", "fold10", "28", "ladder_block10_28"),
    (4, "20 km block 5-fold", "fold", "fold20", "28", "ladder_block20_28"),
    (5, "Leave-one-city-out", "loco", None, "28", "ladder_loco_28"),
]


def run_ladder(data, feats):
    rows, loco_rows = [], []
    for row, label, scheme, fcol, fs, tag in ROWS:
        for outcome in OUTCOMES:
            for algo in ALGOS:
                oof = cv_oof(data, outcome, feats[fs], algo, scheme, fcol, tag)
                rows.append({"Row": row, "Validation": label, "PredictorSet": int(fs), "Outcome": outcome,
                             "Algorithm": ALGO_SHORT[algo], **summarize_oof(oof, outcome)})
                if scheme == "loco":
                    s = unit_scale(outcome)
                    for city, g in oof.dropna(subset=["y"]).groupby("city_code"):
                        m = metrics(g.y, g.pred)
                        loco_rows.append({"Outcome": outcome, "Algorithm": ALGO_SHORT[algo], "City": city, "N": m["N"],
                                          "R2": m["R2"], "MAE": m["MAE"] * s, "RMSE": m["RMSE"] * s,
                                          "TargetVar": float(np.var(g.y)) * s * s, "Bias": float((g.pred - g.y).mean()) * s})
                save(pd.DataFrame(rows), "A2_validation_ladder")
    if loco_rows:
        save(pd.DataFrame(loco_rows), "A2_loco_by_city_both_algorithms")
    return pd.DataFrame(rows)


def nested(data, f28, km):
    fcol, bcol = f"fold{km}", f"block{km}"
    sel_rows = []
    for outcome in OUTCOMES:
        target = TARGETS[outcome]
        for k in sorted(data[fcol].unique()):
            outer_train = data[(data[fcol] != k) & data[target].notna()].copy()
            gb = outer_train[["grid_id", "city_code", bcol]].rename(columns={bcol: "block_id"})
            outer_train["inner_fold"], _ = assign_block_folds(gb, 4, SEED + 1000 + km + int(k))
            scores = {}
            for algo in ALGOS:
                oof = cv_oof(outer_train, outcome, f28, algo, "fold", "inner_fold", f"nested{km}_outer{k}", predict_all=False)
                m = metrics(oof.y, oof.pred)
                scores[algo] = m
                sel_rows.append({"Outcome": outcome, "OuterFold": int(k), "Algorithm": ALGO_SHORT[algo],
                                 "InnerR2": m["R2"], "InnerRMSE": m["RMSE"] * unit_scale(outcome), "InnerN": m["N"]})
            best = sorted(ALGOS, key=lambda a: (-scores[a]["R2"], scores[a]["RMSE"]))[0]
            for r in sel_rows[-2:]:
                r["Selected"] = r["Algorithm"] == ALGO_SHORT[best]
            save(pd.DataFrame(sel_rows), "A2_nested_selection")
    return pd.DataFrame(sel_rows)


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    km = main_fold_km()
    data = with_folds(load_frame())
    f34, f28 = features34(data), features28(data)
    ladder = run_ladder(data, {"34": f34, "28": f28})

    # reproduction check vs Step0 D5 (random 5-fold, 34 predictors, manuscript algorithms)
    d5 = pd.read_csv(DIAG / "D5_cv_comparison.csv")
    rep = {}
    for outcome in OUTCOMES:
        ref = d5[(d5.Run == "random_all34") & (d5.Outcome == outcome)].iloc[0]
        mine = ladder[(ladder.Row == 1) & (ladder.Outcome == outcome) & (ladder.Algorithm == ALGO_SHORT[MANUSCRIPT_ALGORITHM[outcome]])].iloc[0]
        rep[outcome] = {"D5_R2": float(ref.R2), "Step1_R2": float(mine.R2), "abs_diff": abs(float(ref.R2) - float(mine.R2))}
    rep_ok = all(v["abs_diff"] < 1e-9 for v in rep.values())
    write_json({"reproduces_Step0_D5_random_all34": rep_ok, "detail": rep}, OUT / "A2_reproduction_check.json")

    sel = nested(data, f28, km)
    final, nested_rows = {}, []
    for outcome in OUTCOMES:
        s = sel[(sel.Outcome == outcome) & sel.Selected]
        votes = s.Algorithm.value_counts()
        final[outcome] = votes.index[0]
        # nested outer performance: selected algorithm's main-fold OOF in each outer fold
        parts = []
        for _, r in s.iterrows():
            algo = {v: k for k, v in ALGO_SHORT.items()}[r.Algorithm]
            oof = cv_oof(data, outcome, f28, algo, "fold", f"fold{km}", f"ladder_block{km}_28")
            parts.append(oof[oof.fold == str(r.OuterFold)])
        nest = pd.concat(parts)
        nested_rows.append({"Outcome": outcome, "Votes": votes.to_dict(), "FinalAlgorithm": final[outcome],
                            **summarize_oof(nest, outcome)})
    nested_df = pd.DataFrame(nested_rows)
    nested_df["Votes"] = nested_df["Votes"].astype(str)
    save(nested_df, "A2_nested_summary")

    # final-algorithm OOF surfaces on the main fold (used by A3-A5 and B1)
    algo_full = {v: k for k, v in ALGO_SHORT.items()}
    surf = []
    for outcome in OUTCOMES:
        oof = cv_oof(data, outcome, f28, algo_full[final[outcome]], "fold", f"fold{km}", f"ladder_block{km}_28")
        surf.append(oof.assign(outcome=outcome, algorithm=final[outcome]))
    pd.concat(surf, ignore_index=True).to_parquet(OUT / "oof_mainfold_final.parquet", index=False)

    main_r2 = {o: float(ladder[(ladder.Row == (3 if km == 10 else 4)) & (ladder.Outcome == o) & (ladder.Algorithm == final[o])].R2.iloc[0]) for o in OUTCOMES}
    stop = [o for o, v in main_r2.items() if v < 0.5]
    info = {"main_fold_km": km, "final_algorithm": final, "main_fold_R2_final": main_r2, "stop_low_R2": stop,
            "reproduction_ok": rep_ok}
    write_json(info, OUT / "A2_final_algorithm.json")
    log_run("a2_validation_ladder.py", t0, time.time(), json.dumps(info))
    print(json.dumps(info, indent=1))
    if stop or not rep_ok:
        (OUT / "STOP_PartA.md").write_text(f"# STOP\n\n{json.dumps(info, indent=1)}\n", encoding="utf-8")
        sys.exit(3)


if __name__ == "__main__":
    main()
