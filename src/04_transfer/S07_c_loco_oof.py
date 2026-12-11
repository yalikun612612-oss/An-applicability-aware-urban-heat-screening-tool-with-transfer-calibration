"""S07 C2/C3: build data/loco_oof_predictions.parquet for the release repository.

Why: S03-A kept its LOCO predictions only in the checkpoint folder 03_Results/S03_transfer_screening/data/_ckpt/a/, which was
cleared at the end of S03 (S03 task book). The task book (C2) asks for LOCO and 20 km fold OOF predictions in the repository.
How: the LOCO predictions are regenerated with the unchanged loco_preds() logic of 02_Code/S03_transfer_screening/
s03_a_transfer_protocols.py (same data, same 28 predictors, same make_hgb() settings, seed 20260719); nothing else is fitted.
Check (stop on failure): for each outcome and city, R2/MAE/Bias of P0 (k = 0, whole city) and the P3 k = 5 per-city means
recomputed from these predictions with the S03-A protocol code must equal S03_A_protocol_by_city.csv within 1e-6.
20 km fold OOF: the Step1 main-fold OOF of CmpFreq (registry r1_oof_mainfold) that S03-C uses for demand imputation is
copied unchanged (DayHeat/NightHeat 20 km OOF were checkpoint-only in S02 and are not used by any registered number).
Output: 08_Release/repo/data/loco_oof_predictions.parquet (written only if every check passes).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "00_common"))  # S07 repo layout
import data_access as da  # noqa: E402

ROOT = da.REBUILD  # S07 repo: project folder from config/paths.yaml
OUT = ROOT / "08_Release/repo/data/loco_oof_predictions.parquet"
REG = ROOT / "03_Results/S03_transfer_screening/tables/S03_A_protocol_by_city.csv"
SEED = da.SEED
F28 = da.FEATURES28
OUTCOMES = {"DayHeat": "day", "NightHeat": "night", "CmpFreq": "cmp"}
SCALE = {"DayHeat": 1.0, "NightHeat": 1.0, "CmpFreq": 100.0}


def metrics(y, p, s):  # verbatim from s03_a
    y = np.asarray(y, float); p = np.asarray(p, float)
    r = p - y
    return {"R2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), "MAE": float(np.abs(r).mean() * s), "Bias": float(r.mean() * s),
            "N": int(len(y))}


def loco_preds(t, target):  # s03_a loco_preds() without the checkpoint cache
    lab = t.dropna(subset=[target])
    out = []
    for c in sorted(lab.city_code.unique()):
        m = da.make_hgb(F28).fit(lab.loc[lab.city_code != c, F28], lab.loc[lab.city_code != c, target])
        g = lab[lab.city_code == c]
        out.append(pd.DataFrame({"grid_id": g.grid_id.values, "city_code": c, "block10_id": g.block10_id.values, "y": g[target].values,
                                 "pred": m.predict(g[F28])}))
    return pd.concat(out, ignore_index=True)


def p3_k5(t, target, loco, s):
    """P0 (k = 0) and P3 at k = 5 (5 reps) per city, protocol code of s03_a run_outcome() (P4 not needed, not fitted)."""
    loco = loco.copy(); loco["res"] = loco.pred - loco.y
    lab = t.dropna(subset=[target]); cities = sorted(lab.city_code.unique())
    city_mean_res = loco.groupby("city_code").res.mean()
    block_var = loco.groupby(["city_code", "block10_id"]).res.mean().groupby("city_code").var(ddof=1)
    rows = []
    for c in cities:
        lc = loco[loco.city_code == c].set_index("grid_id"); cg = lab[lab.city_code == c]
        blocks = np.array(sorted(cg.block10_id.unique())); nb = len(blocks)
        rows.append({"City": c, "Protocol": "P0", "k": 0, **metrics(lc.y, lc.pred, s)})
        if c == "macau":
            continue
        others = [x for x in city_mean_res.index if x != c]
        tau2 = float(city_mean_res[others].var(ddof=1))
        s2_fallback = float(block_var[[x for x in others if x in block_var.index]].median())
        k = 5
        m = min(max(1, math.ceil(k / 100 * nb)), nb // 2)
        for rep in range(5):
            rng = np.random.default_rng(SEED + 7919 * k + rep + 104729 * cities.index(c))
            cal = set(rng.choice(blocks, size=m, replace=False))
            is_cal = cg.block10_id.isin(cal)
            calg, test = cg[is_cal], cg[~is_cal]
            rc = lc.loc[calg.grid_id]
            off1 = float(rc.res.mean())
            bm = rc.groupby("block10_id").res.mean()
            s2 = float(bm.var(ddof=1)) if len(bm) >= 2 else s2_fallback
            off3 = off1 * tau2 / (tau2 + s2 / len(bm))
            base = lc.loc[test.grid_id, "pred"].to_numpy()
            rows.append({"City": c, "Protocol": "P3", "k": 5, "rep": rep, **metrics(test[target].values, base - off3, s)})
    r = pd.DataFrame(rows)
    return r.groupby(["City", "Protocol", "k"])[["R2", "MAE", "Bias"]].mean().reset_index()


def main() -> None:
    t0 = time.time()
    t = da.load_analysis_table()
    reg = pd.read_csv(REG, encoding="utf-8-sig")
    parts = []
    for outcome, key in OUTCOMES.items():
        target = da.target(key)
        lp = loco_preds(t, target)
        got = p3_k5(t, target, lp, SCALE[outcome])
        ref = reg[(reg.Outcome == outcome) & (((reg.Protocol == "P0") & (reg.k == 0)) | ((reg.Protocol == "P3") & (reg.k == 5)))]
        ref = ref.dropna(subset=["R2_mean"])
        mm = got.merge(ref, on=["City", "Protocol", "k"], validate="one_to_one")
        assert len(mm) == len(ref) == len(got), (outcome, len(mm), len(ref), len(got))
        diff = max((mm.R2 - mm.R2_mean).abs().max(), (mm.MAE - mm.MAE_mean).abs().max(), (mm.Bias - mm.Bias_mean).abs().max())
        print(f"{outcome}: {len(lp)} LOCO rows; max |diff| vs S03_A_protocol_by_city = {diff:.2e}", flush=True)
        assert diff < 1e-6, f"{outcome}: regenerated LOCO predictions do not reproduce S03-A ({diff})"
        parts.append(lp.assign(outcome=outcome, scheme="LOCO"))
    oof = da.read_table("registry.r1_oof_mainfold", ["grid_id", "outcome", "pred"], table="r1_oof")
    oof = oof[oof.outcome == "CmpFreq"].merge(t[["grid_id", "city_code", "block10_id", da.target("cmp")]], on="grid_id", validate="one_to_one")
    parts.append(pd.DataFrame({"grid_id": oof.grid_id, "city_code": oof.city_code, "block10_id": oof.block10_id,
                               "y": oof[da.target("cmp")], "pred": oof.pred, "outcome": "CmpFreq", "scheme": "20km_mainfold_step1"}))
    d = pd.concat(parts, ignore_index=True)[["outcome", "scheme", "grid_id", "city_code", "block10_id", "y", "pred"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    assert not OUT.exists()
    d.to_parquet(OUT, index=False, compression="zstd")
    print(f"wrote {OUT.name}: {len(d)} rows, {OUT.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
