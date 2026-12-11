"""A3: blockwise increments on the main block folds with the final algorithm.
Order 1 (main): terrain -> blue-green -> built morphology -> LCZ -> nightlight
Order 2 (sensitivity): terrain -> built morphology -> LCZ -> nightlight -> blue-green (blue-green last)
"""
from __future__ import annotations

import time

import pandas as pd

import sys as _s07_sys  # S07: helper modules live in src/00_common
from pathlib import Path as _S07Path  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "00_common"))  # S07
from r1_common import *
from a2_validation_ladder import with_folds, main_fold_km

ORDERS = {
    "Order1_main": ["terrain", "blue_green", "built_morphology", "lcz", "nightlight"],
    "Order2_bluegreen_last": ["terrain", "built_morphology", "lcz", "nightlight", "blue_green"],
}
ABBR = {"terrain": "T", "blue_green": "BG", "built_morphology": "BM", "lcz": "LCZ", "nightlight": "NL"}


def main() -> None:
    t0 = time.time()
    km = main_fold_km()
    info = json.loads((OUT / "A2_final_algorithm.json").read_text(encoding="utf-8"))
    algo_full = {v: k for k, v in ALGO_SHORT.items()}
    data = with_folds(load_frame())
    f28 = features28(data)
    rows = []
    for outcome in OUTCOMES:
        algo = algo_full[info["final_algorithm"][outcome]]
        for order, groups in ORDERS.items():
            prev = None
            for step in range(1, len(groups) + 1):
                used = groups[:step]
                feats = [f for f in f28 if any(f in GROUPS[g] for g in used)]
                tag = f"ladder_block{km}_28" if len(feats) == 28 else f"blockwise{km}_" + "-".join(sorted(ABBR[g] for g in used))
                oof = cv_oof(data, outcome, feats, algo, "fold", f"fold{km}", tag)
                s = summarize_oof(oof, outcome)
                rows.append({"Outcome": outcome, "Algorithm": ALGO_SHORT[algo], "Order": order, "Step": step,
                             "AddedGroup": groups[step - 1], "Groups": " + ".join(used), "NFeat": len(feats),
                             "R2": s["R2"], "DeltaR2": s["R2"] - prev if prev is not None else None,
                             "MAE": s["MAE"], "RMSE": s["RMSE"], "N": s["N"]})
                prev = s["R2"]
                save(pd.DataFrame(rows), "A3_blockwise")
    log_run("a3_blockwise.py", t0, time.time(), f"main fold {km} km")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
