"""S02-C (D-17): three capacity tiers, priority zones, layering value with the new capacity main definition.

Method = Step1 B1/B2 (Submission_Package/1_Analysis_Codes/17_revision_r1/01_reanalysis/b1_priority.py, b2_layering_value.py),
only the inputs are replaced:
  DayHeat / NightHeat  = Q2 observed (target("day"), target("night"));  CmpFreq = Step1 20 km main-fold OOF prediction (HGB)
  capacity condition   = cap_main_share > 0
  observation support  = day_support_flag & night_support_flag & p20_flag (low-support grids never enter priority; counted)
  AppDomain classes    = Step1 A5 (28 predictors, main folds), used unchanged (classes depend on predictors only)
Reproduction check: the same code with the Step1 inputs (current Day/Night, cap_min_share, P20 only) must reproduce
Step1 B1 D-main = 1,157 priority grids and B2 Jaccard 0.3676.
B3 scenarios are NOT rerun; only the eligible set (Core/Edge + support + capacity > 0) is reported.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

da.set_stage("s02")
BG_COLS = ["tree_share", "vegetation_share", "blue_green_share", "water_share"]
VERSIONS = ["main", "nopop", "gba"]


def frame() -> pd.DataFrame:
    t = da.load_analysis_table()
    oof = da.read_table("registry.r1_oof_mainfold", ["grid_id", "outcome", "pred", "algorithm"], table="r1_oof")
    oof = oof[oof.outcome == "CmpFreq"]
    assert (oof.algorithm == "HGB").all() and len(oof) == 58202
    dom = da.read_table("registry.r1_appdomain", ["GridID", "DomainClass", "DomainPct"], table="r1_appdomain").rename(columns={"GridID": "grid_id"})
    d = (t.merge(oof[["grid_id", "pred"]].rename(columns={"pred": "cmpfreq_oof_pred"}), on="grid_id", how="left", validate="one_to_one")
         .merge(dom, on="grid_id", how="left", validate="one_to_one"))
    assert d.cmpfreq_oof_pred.notna().all() and d.DomainClass.notna().all()
    z = pd.DataFrame({c: (d[c] - d[c].median()) / (d[c].quantile(0.75) - d[c].quantile(0.25) + 1e-9) for c in BG_COLS})
    d["bluegreen_raw"] = z.mean(axis=1)
    d["bluegreen_index"] = d.groupby("city_code")["bluegreen_raw"].rank(pct=True)
    d["supported_domain"] = d.DomainClass.isin(["Core", "Edge"])
    return d


def priority(d: pd.DataFrame, day: str, night: str, cap: str, support: pd.Series, prefix: str) -> pd.DataFrame:
    """Step1 B1 demand / priority with the given inputs. Adds columns <prefix>demand_<v>, <prefix>priority_<v>."""
    terms = {"day": day, "night": night, "cmp": "cmpfreq_oof_pred", "pop": "population_total"}
    pc, pg = {}, {}
    for k, col in terms.items():
        pc[k] = d.groupby("city_code")[col].rank(pct=True)
        pg[k] = d[col].rank(pct=True)
    out = pd.DataFrame(index=d.index)
    out[f"{prefix}demand_main"] = pd.concat([pc[k] for k in terms], axis=1).mean(axis=1)
    out[f"{prefix}demand_nopop"] = pd.concat([pc[k] for k in ["day", "night", "cmp"]], axis=1).mean(axis=1)
    out[f"{prefix}demand_gba"] = pd.concat([pg[k] for k in terms], axis=1).mean(axis=1)
    capv = d[cap].fillna(0).clip(0, 1)
    for v in VERSIONS:
        hd = out[f"{prefix}demand_{v}"] >= 0.75
        base = hd & (d.bluegreen_index <= 0.25) & d.supported_domain & (capv > 0)
        out[f"{prefix}priority_{v}"] = base & support
        out[f"{prefix}lowsupport_excluded_{v}"] = base & ~support
    out[f"{prefix}support"] = support
    out[f"{prefix}cap"] = capv
    return out


def first_fail(d: pd.DataFrame, layers) -> pd.Series:
    reason = pd.Series("passes all layers", index=d.index, dtype=object)
    undecided = pd.Series(True, index=d.index)
    for name, ok in layers:
        fail = undecided & ~ok(d)
        reason[fail] = name
        undecided &= ~fail
    return reason


def layering(d: pd.DataFrame, demand: str, prio: str, cap: str, support: str):
    """Step1 B2: composite vs layered; high-demand decomposition by first failing layer."""
    LAY = [("observation support", lambda x: x[support]), ("AppDomain Out", lambda x: x.DomainClass.isin(["Core", "Edge"])),
           ("no feasible capacity", lambda x: x[cap] > 0), ("demand < 0.75", lambda x: x[demand] >= 0.75),
           ("blue-green index > 0.25", lambda x: x.bluegreen_index <= 0.25)]
    n = int(d[prio].sum())
    comp = pd.DataFrame({"demand": d[demand].rank(pct=True), "low_bluegreen": (1 - d.bluegreen_index).rank(pct=True),
                         "domain_score": (1 - (d.DomainPct / 100).clip(0, 1)).rank(pct=True), "capacity": d[cap].rank(pct=True)})
    composite = comp.mean(axis=1, skipna=False)
    ranked = d.assign(composite=composite)[composite.notna()].sort_values(["composite", "grid_id"], ascending=[False, True])
    sel = d.grid_id.isin(ranked.grid_id.iloc[:n])
    A, B = set(d.grid_id[sel]), set(d.grid_id[d[prio]])
    ff = first_fail(d, LAY)
    only_comp = ff[sel & ~d[prio]].value_counts().rename_axis("Reason").reset_index(name="Grids")
    only_comp.insert(0, "Direction", "selected by composite, excluded by layered (first failing layer)")
    only_lay = comp[~sel & d[prio]].idxmin(axis=1).map(lambda c: f"lowest component: {c}").value_counts().rename_axis("Reason").reset_index(name="Grids")
    only_lay.insert(0, "Direction", "selected by layered, below composite cut-off")
    hd = d[d[demand] >= 0.75]
    dec_reason = first_fail(hd, [LAY[0], LAY[1], LAY[2], LAY[4]])
    dec = dec_reason.value_counts().rename_axis("FirstFailedLayer").reset_index(name="Grids")
    dec["Share"] = dec.Grids / len(hd)
    summ = {"N_layered": n, "N_composite": len(A), "Jaccard": len(A & B) / len(A | B) if A | B else np.nan, "Intersection": len(A & B),
            "composite_only": len(A - B), "layered_only": len(B - A), "high_demand_grids": len(hd)}
    return summ, pd.concat([only_comp, only_lay], ignore_index=True), dec, dec_reason


def main():
    t0 = time.time()
    res = da.results_dir()
    d = frame()
    sup_new = d.day_support_flag & d.night_support_flag & d.p20_flag
    new = priority(d, da.target("day"), da.target("night"), "cap_main_share", sup_new, "")
    old = priority(d, da.target("day_current"), da.target("night_current"), "cap_min_share", d.p20_flag, "s1_")
    d = pd.concat([d, new, old], axis=1)

    # ---------------- reproduction check vs Step1 B1/B2
    r1dir = da.path_of("registry.r1_results_dir")
    step1 = pd.read_csv(r1dir / "B1_priority_versions.csv", encoding="utf-8-sig")
    s1_summ, _, s1_dec, _ = layering(d, "s1_demand_main", "s1_priority_main", "s1_cap", "s1_support")
    step1_b2 = json.loads((r1dir / "B2_summary.json").read_text(encoding="utf-8"))
    rep = [{"check": f"Step1 B1 D-{v} priority grids reproduced", "value": int(d[f"s1_priority_{v}"].sum()),
            "expected": int(step1.loc[step1.DemandVersion == f"D-{v}", "PriorityGrids"].iloc[0])} for v in VERSIONS]
    rep.append({"check": "Step1 B2 Jaccard reproduced", "value": s1_summ["Jaccard"], "expected": step1_b2["Jaccard"]})
    rep = pd.DataFrame(rep)
    rep["pass"] = (rep.value - rep.expected).abs() < 1e-9
    print(rep.to_string())
    if not rep["pass"].all():
        rep.to_csv(res / "tables" / "S02_priority_reproduction_check.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("STOP: cannot reproduce Step1 B1/B2 with Step1 inputs")

    # ---------------- C.1 three capacity tiers
    s01 = da.read_table("s01.capacity_tiers", None, table="s01_capacity_tiers").rename(columns={"city": "city_code"})
    rows = []
    for city, g in list(d.groupby("city_code")) + [("GBA total", d)]:
        km2 = lambda c: float((g.area_m2 * g[c].fillna(0)).sum() / 1e6)
        ref = s01[s01.city_code == city].iloc[0]
        rows.append({"city": city, "grids": len(g),
                     "theoretical_envelope_wc_builtbare_km2": km2("wc_nongreen_share"),
                     "osm_proxy_upper_dedup_km2": km2("cap_osm_dedup_share"),
                     "capacity_main_km2": km2("cap_main_share"),
                     "ref_manuscript_envelope_dw2024_km2": float(ref.tier0_theoretical_envelope_km2),
                     "ref_manuscript_osm_proxy_km2": km2("cap_osm_share"),
                     "ref_S01_min_osm_original_builtbare_km2": km2("cap_min_share"),
                     "grids_capacity_main_gt0": int((g.cap_main_share > 0).sum()),
                     "grids_conflict_dedup_gt_builtbare": int((g.cap_osm_dedup_share > g.wc_nongreen_share).sum())})
    tiers = pd.DataFrame(rows)
    tot = tiers.iloc[-1]
    assert abs(tot.ref_manuscript_osm_proxy_km2 - 884.0496) < 0.01 and abs(tot.ref_S01_min_osm_original_builtbare_km2 - 281.8931) < 0.01
    assert abs(tot.ref_manuscript_envelope_dw2024_km2 - 26137.62) < 0.01
    tiers.to_csv(res / "tables" / "S02_capacity_tiers_main.csv", index=False, encoding="utf-8-sig")

    # ---------------- C.2 priority zones (three demand versions)
    base = set(d.grid_id[d.priority_main])
    prow, crow = [], []
    for v in VERSIONS:
        s = set(d.grid_id[d[f"priority_{v}"]])
        hd = d[f"demand_{v}"] >= 0.75
        prow.append({"DemandVersion": f"D-{v}", "PriorityGrids": len(s), "HighDemandGrids": int(hd.sum()),
                     "JaccardVsDmain": len(s & base) / len(s | base) if s | base else np.nan, "IntersectionWithDmain": len(s & base),
                     "LowSupportGridsAll": int((~d.support).sum()), "LowSupportHighDemand": int((hd & ~d.support).sum()),
                     "LowSupportExcludedOtherwisePriority": int(d[f"lowsupport_excluded_{v}"].sum()),
                     "PriorityCapacityMain_km2": float((d.area_m2 * d.cap_main_share)[d[f"priority_{v}"]].sum() / 1e6),
                     "Step1PriorityGrids": int(d[f"s1_priority_{v}"].sum())})
        for city, g in d.groupby("city_code"):
            crow.append({"DemandVersion": f"D-{v}", "City": city, "Grids": len(g), "PriorityGrids": int(g[f"priority_{v}"].sum()),
                         "PriorityShareOfCity": float(g[f"priority_{v}"].mean()), "ShareOfAllPriority": float(g[f"priority_{v}"].sum() / max(len(s), 1)),
                         "LowSupportExcludedOtherwisePriority": int(g[f"lowsupport_excluded_{v}"].sum()),
                         "Step1PriorityGrids": int(g[f"s1_priority_{v}"].sum())})
    pd.DataFrame(prow).to_csv(res / "tables" / "S02_priority_versions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(crow).to_csv(res / "tables" / "S02_priority_by_city.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(prow).to_string())

    # ---------------- C.3 layering value (new capacity) + decomposition with S01 original capacity (281.89) as reference
    summ, excl, dec, dec_reason = layering(d, "demand_main", "priority_main", "cap", "support")
    d["cap_s01_original"] = d.cap_min_share.fillna(0).clip(0, 1)
    d["priority_main_s01cap"] = (d.demand_main >= 0.75) & (d.bluegreen_index <= 0.25) & d.supported_domain & (d.cap_s01_original > 0) & d.support
    summ_o, _, dec_o, _ = layering(d, "demand_main", "priority_main_s01cap", "cap_s01_original", "support")
    dec = dec.assign(CapacityDefinition="main: min(dedup OSM, built+bare)")
    dec_o = dec_o.assign(CapacityDefinition="reference: S01 original min(OSM, built+bare) (281.89 km2)")
    s1_dec = s1_dec.assign(CapacityDefinition="reference: Step1 B2 inputs (current Day/Night, P20 only, 281.89 km2)")
    pd.concat([dec, dec_o, s1_dec], ignore_index=True).to_csv(res / "tables" / "S02_layering_decomposition.csv", index=False, encoding="utf-8-sig")
    excl.to_csv(res / "tables" / "S02_layering_exclusion_reasons.csv", index=False, encoding="utf-8-sig")
    lsum = pd.DataFrame([{"Comparison": "layered vs composite (S02 inputs, capacity main)", **summ},
                         {"Comparison": "layered vs composite (S02 inputs, S01 original capacity, reference)", **summ_o},
                         {"Comparison": "layered vs composite (Step1 inputs, reproduction)", **s1_summ}])
    lsum.to_csv(res / "tables" / "S02_layering_vs_composite.csv", index=False, encoding="utf-8-sig")
    print(lsum.to_string()); print(dec.to_string()); print(dec_o.to_string())

    # ---------------- C.4 eligible set for later scenario design (no scenario run)
    elig = d.supported_domain & d.support & (d.cap_main_share > 0)
    erows = [{"city": c, "eligible_grids": int(elig[g.index].sum()), "eligible_capacity_main_km2": float((g.area_m2 * g.cap_main_share)[elig[g.index]].sum() / 1e6)}
             for c, g in list(d.groupby("city_code")) + [("GBA total", d)]]
    pd.DataFrame(erows).to_csv(res / "tables" / "S02_scenario_eligible_grids.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(erows).iloc[-1])

    keep = ["grid_id", "city_code", "support", "DomainClass", "DomainPct", "cap", "bluegreen_raw", "bluegreen_index", "cmpfreq_oof_pred",
            "demand_main", "demand_nopop", "demand_gba", "priority_main", "priority_nopop", "priority_gba"]
    g = d[keep].rename(columns={"support": "support_day_night_p20", "cap": "cap_main_share"})
    g["first_failed_layer_high_demand"] = dec_reason.reindex(d.index)
    g.to_parquet(res / "data" / "S02_priority_grid.parquet", index=False)
    da.log_run("S02-C", Path(__file__).name, t0, time.time(),
               f"priority D-main {int(d.priority_main.sum())}; Jaccard composite {summ['Jaccard']:.4f}; Step1 reproduction pass",
               [str(da.path_of(k)) for k in ["shared.analysis_table_r2", "registry.r1_oof_mainfold", "registry.r1_appdomain", "s01.capacity_tiers"]])


if __name__ == "__main__":
    main()
