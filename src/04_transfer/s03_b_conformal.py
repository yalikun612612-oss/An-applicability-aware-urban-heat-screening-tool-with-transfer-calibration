"""S03-B: transfer-layer 90% prediction intervals by city-wise cross-conformal (evaluation only).

For each outcome, the protocol selected in S03-A on all 10 cities is used ("LOCO + selected protocol").
For each k (5, 10, 20), repeat and held-out city c:
  (1) absolute: scores = |obs - pred| on the test grids of the OTHER cities (same k and repeat); half-width = the
      ceil((n + 1) x 0.9)-th smallest score (finite-sample correction); coverage on c's test grids.
  (2) normalised: local scale = HGB (28 predictors, 06.make_model settings) fitted to |residual| of the other cities' test grids
      (per grid mean over the repeats in which the grid is a test grid; fitted without c); scale floored at its 1st percentile;
      scores = |residual| / scale on the other cities; half-width_i = q x scale_i on c.
Reported: coverage and mean half-width per city and pooled (mean over the 5 repeats, with min-max); cities with coverage < 0.85 flagged.
Output: tables/S03_B_conformal_coverage.csv.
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
RES = da.results_dir()
CK = RES / "data" / "_ckpt" / "a"
SCALE = {"DayHeat": 1.0, "NightHeat": 1.0, "CmpFreq": 100.0}
KS, REPS, ALPHA = [5, 10, 20], 5, 0.10


def qhat(scores: np.ndarray) -> float:
    n = len(scores)
    k = min(n, math.ceil((n + 1) * (1 - ALPHA)))
    return float(np.sort(scores)[k - 1])


def main():
    t0 = time.time()
    t = da.load_analysis_table(["grid_id"] + da.FEATURES28).set_index("grid_id")
    sel = pd.read_csv(RES / "tables" / "S03_A_protocol_selection.csv", encoding="utf-8-sig")
    chosen = {r.Outcome: r.Detail for r in sel[sel.Step == "SELECTED (all 10 cities)"].itertuples()}
    rows = []
    for outcome, pr in chosen.items():
        s = SCALE[outcome]
        p = pd.read_parquet(CK / f"preds_{outcome}.parquet")
        p["res"] = (p.y - p[pr]).abs()
        cities = sorted(p.city_code.unique())
        for k in KS:
            pk = p[p.k == k]
            for c in cities:
                tr = pk[pk.city_code != c].groupby("grid_id").res.mean()
                tt = time.time()
                mdl = da.make_hgb(da.FEATURES28).fit(t.loc[tr.index, da.FEATURES28], tr.values)
                floor = float(np.quantile(mdl.predict(t.loc[tr.index, da.FEATURES28]), 0.01))
                sc_all = pd.Series(np.maximum(mdl.predict(t.loc[pk.grid_id.unique(), da.FEATURES28]), floor), index=pk.grid_id.unique())
                for rep in range(REPS):
                    pr_ = pk[pk.rep == rep]
                    oth, te = pr_[pr_.city_code != c], pr_[pr_.city_code == c]
                    q = qhat(oth.res.to_numpy())
                    qn = qhat((oth.res / sc_all.loc[oth.grid_id].to_numpy()).to_numpy())
                    hw_n = qn * sc_all.loc[te.grid_id].to_numpy()
                    rows += [{"Outcome": outcome, "Protocol": pr, "k": k, "City": c, "rep": rep, "Method": "absolute", "N_test": len(te),
                              "covered": int((te.res <= q).sum()), "halfwidth_sum": q * len(te) * s},
                             {"Outcome": outcome, "Protocol": pr, "k": k, "City": c, "rep": rep, "Method": "normalised", "N_test": len(te),
                              "covered": int((te.res.to_numpy() <= hw_n).sum()), "halfwidth_sum": float(hw_n.sum()) * s}]
                print(f"  {outcome} k{k} {c} ({time.time() - tt:.0f}s)", flush=True)
    r = pd.DataFrame(rows)
    pooled = r.groupby(["Outcome", "Protocol", "k", "rep", "Method"], as_index=False)[["N_test", "covered", "halfwidth_sum"]].sum().assign(City="ALL (pooled)")
    r = pd.concat([r, pooled], ignore_index=True)
    r["coverage"] = r.covered / r.N_test
    r["mean_halfwidth"] = r.halfwidth_sum / r.N_test
    out = (r.groupby(["Outcome", "Protocol", "k", "Method", "City"]).agg(N_test_mean=("N_test", "mean"), coverage_mean=("coverage", "mean"),
           coverage_min=("coverage", "min"), coverage_max=("coverage", "max"), mean_halfwidth=("mean_halfwidth", "mean")).reset_index())
    out["halfwidth_unit"] = np.where(out.Outcome == "CmpFreq", "pp", "degC")
    out["coverage_below_0.85"] = out.coverage_mean < 0.85
    out.to_csv(RES / "tables" / "S03_B_conformal_coverage.csv", index=False, encoding="utf-8-sig")
    print(out[out.City == "ALL (pooled)"].to_string())
    da.log_run("S03-B", Path(__file__).name, t0, time.time(), f"protocols {json.dumps(chosen)}; target coverage 0.90",
               [str(RES / "tables" / "S03_A_protocol_selection.csv")])


if __name__ == "__main__":
    main()
