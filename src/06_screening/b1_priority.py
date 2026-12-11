"""B1: demand (three versions), blue-green composition index, priority zones.

* CmpFreq surface = main-fold OOF prediction of the final algorithm (Q2-P20), every grid predicted by the model of
  the fold it belongs to. DayHeat / NightHeat use observed values (as before).
* Blue-green composition index = formula of 12_reviewer_defense/07.build_priority_data, renamed (NOT model-implied):
  z_k = (x_k - regional median) / (P75 - P25 + 1e-9), k in {tree, vegetation, blue_green, water};
  raw = mean_k z_k; index = within-city percentile of raw.
* Demand: D-main = mean of within-city percentiles of DayHeat, NightHeat, CmpFreq, population;
  D-nopop = mean of the three heat terms; D-gba = mean of regional (GBA-wide) percentiles of the four terms.
* Priority: demand >= 0.75 & index <= 0.25 & P20 observation support & AppDomain Core/Edge (A5) & capacity > 0,
  capacity = min(OSM realistic convertible share, built_cover_share + bare_share).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import sys as _s07_sys  # S07: helper modules live in src/00_common
from pathlib import Path as _S07Path  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "00_common"))  # S07
from r1_common import *

BG_COLS = ["tree_share", "vegetation_share", "blue_green_share", "water_share"]


def build() -> pd.DataFrame:
    data = load_frame()
    oof = pd.read_parquet(OUT / "oof_mainfold_final.parquet")
    cmp_pred = oof[oof.outcome == "CmpFreq"][["grid_id", "pred"]].rename(columns={"pred": "cmpfreq_oof_pred"})
    dom = pd.read_parquet(OUT / "appdomain_grid_r1.parquet").rename(columns={"GridID": "grid_id"})
    d = (data.merge(cmp_pred, on="grid_id", how="left", validate="one_to_one")
         .merge(dom[["grid_id", "DomainClass", "DomainPct"]], on="grid_id", how="left", validate="one_to_one"))
    assert d.cmpfreq_oof_pred.notna().all() and d.DomainClass.notna().all()

    z = pd.DataFrame({c: (d[c] - d[c].median()) / (d[c].quantile(0.75) - d[c].quantile(0.25) + 1e-9) for c in BG_COLS})
    d["bluegreen_raw"] = z.mean(axis=1)
    d["bluegreen_index"] = d.groupby("city_code")["bluegreen_raw"].rank(pct=True)

    terms = {"day": TARGETS["DayHeat"], "night": TARGETS["NightHeat"], "cmp": "cmpfreq_oof_pred", "pop": "total_population"}
    for k, col in terms.items():
        d[f"{k}_pct_city"] = d.groupby("city_code")[col].rank(pct=True)
        d[f"{k}_pct_gba"] = d[col].rank(pct=True)
    d["demand_main"] = d[[f"{k}_pct_city" for k in terms]].mean(axis=1)
    d["demand_nopop"] = d[[f"{k}_pct_city" for k in ["day", "night", "cmp"]]].mean(axis=1)
    d["demand_gba"] = d[[f"{k}_pct_gba" for k in terms]].mean(axis=1)

    d["osm_share"] = d["osm_realistic_convertible_share"].fillna(0).clip(0, 1)
    d["cap"] = np.minimum(d["osm_share"], (d["built_cover_share"].fillna(0) + d["bare_share"].fillna(0)).clip(0, 1))
    d["supported_domain"] = d.DomainClass.isin(["Core", "Edge"])
    d["mismatch_main"] = d["demand_main"] - d["bluegreen_index"]
    for v in ["main", "nopop", "gba"]:
        hd = d[f"demand_{v}"] >= 0.75
        d[f"priority_{v}"] = hd & (d.bluegreen_index <= 0.25) & d.P20Supported & d.supported_domain & (d.cap > 0)
    # scenario ranking classes (D-main)
    d["priority_class"] = "other"
    d.loc[(d.demand_main >= 0.75) & (d.bluegreen_index <= 0.25), "priority_class"] = "high_demand_low_service"
    d.loc[(d.demand_main >= 0.75) & (d.bluegreen_index > 0.25), "priority_class"] = "high_demand_other"
    return d


def main() -> None:
    t0 = time.time()
    d = build()
    # check: renamed index equals the frozen 'model_implied_cooling_service' (land cover only)
    frozen = pd.read_parquet(RESULTS / "deploy_model_downstream" / "01_Cooling_Priority_Zones_Deploy.parquet").drop_duplicates("grid_id")
    chk = d[["grid_id", "bluegreen_index"]].merge(frozen[["grid_id", "model_implied_cooling_service"]], on="grid_id")
    maxdiff = float((chk.bluegreen_index - chk.model_implied_cooling_service).abs().max())
    keep = ["grid_id", "city_code", "x_6933", "y_6933", "P20Supported", "DomainClass", "DomainPct", "cap", "osm_share",
            "bluegreen_raw", "bluegreen_index", "cmpfreq_oof_pred", "demand_main", "demand_nopop", "demand_gba",
            "mismatch_main", "priority_class", "priority_main", "priority_nopop", "priority_gba", "total_population"]
    d[keep].to_parquet(OUT / "B1_priority_grid.parquet", index=False)

    base = set(d.grid_id[d.priority_main])
    rows, city_rows = [], []
    for v in ["main", "nopop", "gba"]:
        s = set(d.grid_id[d[f"priority_{v}"]])
        rows.append({"DemandVersion": f"D-{v}", "PriorityGrids": len(s), "HighDemandGrids": int((d[f"demand_{v}"] >= 0.75).sum()),
                     "JaccardVsDmain": len(s & base) / len(s | base) if s | base else np.nan,
                     "IntersectionWithDmain": len(s & base)})
        for city, g in d.groupby("city_code"):
            city_rows.append({"DemandVersion": f"D-{v}", "City": city, "Grids": len(g), "PriorityGrids": int(g[f"priority_{v}"].sum()),
                              "PriorityShareOfCity": float(g[f"priority_{v}"].mean()),
                              "ShareOfAllPriority": float(g[f"priority_{v}"].sum() / max(len(s), 1))})
    save(pd.DataFrame(rows), "B1_priority_versions")
    save(pd.DataFrame(city_rows), "B1_priority_by_city")
    write_json({"bluegreen_index_vs_frozen_model_implied_cooling_service_maxabsdiff": maxdiff,
                "note": "same land-cover-only formula, renamed; DayHeat/NightHeat observed; CmpFreq = main-fold OOF prediction"},
               OUT / "B1_checks.json")
    log_run("b1_priority.py", t0, time.time(), f"bluegreen index maxdiff vs frozen = {maxdiff:.3g}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
