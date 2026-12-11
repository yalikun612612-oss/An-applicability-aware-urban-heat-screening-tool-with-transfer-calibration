"""S03-D (R4#8): common screening workflows vs the layered reason codes, same data, same number of grids N (= main-setting A).

W1 hotspots only          : top N by D-main demand
W2 demand-supply mismatch : top N by D-main demand - blue-green index (the manuscript's mismatch value)
W3 demand-feasibility      : top N by the equal-weight mean of GBA-wide percentiles of demand, 1 - index, cap_main_share
W4 this paper             : main-setting A grids
Ties broken by grid_id ascending. Aggregates only: pairwise Jaccard; per workflow share with cap_main_share = 0, share with any
observation support false, share with response support Out, mean demand, total capacity (km2), city distribution;
grids selected by W1-W3 but not W4 counted by their W4 reason code.
Input: data/S03_reason_codes_grid.parquet (grid level, read by code only). Output: tables/S03_D_workflow_comparison.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

da.set_stage("s03")
RES = da.results_dir()


def topn(d: pd.DataFrame, col: str, n: int) -> set:
    return set(d.sort_values([col, "grid_id"], ascending=[False, True]).grid_id.iloc[:n])


def main():
    t0 = time.time()
    g = pd.read_parquet(RES / "data" / "S03_reason_codes_grid.parquet")
    t = da.load_analysis_table(["grid_id", "area_m2"])
    g = g.merge(t, on="grid_id", validate="one_to_one")
    n = int((g.code_main == "A").sum())
    g["mismatch"] = g.demand_main - g.bluegreen_index
    g["w3"] = pd.concat([g.demand_main.rank(pct=True), (1 - g.bluegreen_index).rank(pct=True), g.cap_main_share.rank(pct=True)], axis=1).mean(axis=1)
    W = {"W1 hotspots": topn(g, "demand_main", n), "W2 demand-supply mismatch": topn(g, "mismatch", n),
         "W3 demand-feasibility composite": topn(g, "w3", n), "W4 reason codes (A)": set(g.grid_id[g.code_main == "A"])}
    rows = []
    names = list(W)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rows.append({"section": "pairwise Jaccard", "workflow": a, "key": b, "value": len(W[a] & W[b]) / len(W[a] | W[b])})
    gi = g.set_index("grid_id")
    for w, s in W.items():
        d = gi.loc[sorted(s)]
        for k, v in [("N", len(d)), ("share cap_main_share = 0", float((d.cap_main_share <= 0).mean())),
                     ("share any observation support false", float(d.fail_support.mean())),
                     ("share response support Out", float((~d.response_class.isin(["Core", "Edge"])).mean())),
                     ("mean D-main demand", float(d.demand_main.mean())), ("total capacity cap_main (km2)", float((d.area_m2 * d.cap_main_share).sum() / 1e6)),
                     ("share CmpFreq model-imputed", float(d.cmp_imputed.mean()))]:
            rows.append({"section": "selected-set profile", "workflow": w, "key": k, "value": v})
        for c, v in d.city_code.value_counts().sort_index().items():
            rows.append({"section": "city distribution (grids)", "workflow": w, "key": c, "value": int(v)})
        if not w.startswith("W4"):
            for c, v in d.loc[~d.index.isin(W["W4 reason codes (A)"])].code_main.value_counts().items():
                rows.append({"section": "selected by this workflow but not W4: W4 reason code", "workflow": w, "key": c, "value": int(v)})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "tables" / "S03_D_workflow_comparison.csv", index=False, encoding="utf-8-sig")
    print(out[out.section != "city distribution (grids)"].to_string())
    da.log_run("S03-D", Path(__file__).name, t0, time.time(), f"N = {n}", [str(RES / "data" / "S03_reason_codes_grid.parquet")])


if __name__ == "__main__":
    main()
