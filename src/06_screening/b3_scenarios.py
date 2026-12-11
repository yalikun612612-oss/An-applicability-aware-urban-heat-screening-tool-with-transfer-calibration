"""B3: preregistered greening scenarios (PREREGISTRATION_scenarios.md; SHA-256 checked before running).

Variants (risk-priority vs uniform, same eligible set and exactly matched area):
  main eligible set (Core/Edge):  S-main x {T, G} x budget {25, 50, 100, 200 % of common, full capacity}
                                   S-builtfirst / S-barefirst x {T, G} at 100 %;  S-legacy at 100 %
  include-Out eligible set:        S-main x {T, G} at 100 % (budget recomputed on that set)
Cross-fitting on the main block folds with the final algorithm and 28 predictors.
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd

import sys as _s07_sys  # S07: helper modules live in src/00_common
from pathlib import Path as _S07Path  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "00_common"))  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "03_validation"))  # S07: a2_validation_ladder.py
from r1_common import *
from a2_validation_ladder import with_folds, main_fold_km

PREREG = OUT / "PREREGISTRATION_scenarios.md"
PREREG_SHA = "e2fed1070f75f27a8e6abf39b3e9d94892a22f81812175e837ed0c71f2ed4794"
INTENSITY = 0.05
N_BOOT = 5000
PERTURB_COLS = ["tree_share", "vegetation_share", "blue_green_share", "grass_share", "built_cover_share", "bare_share"]
GREEN = {"T": ["tree_share", "vegetation_share", "blue_green_share"],
         "G": ["vegetation_share", "blue_green_share", "grass_share"]}


# ----------------------------------------------------------------------------- eligibility, budget, allocation
def eligible_frame(d: pd.DataFrame, include_out: bool) -> pd.DataFrame:
    dom_ok = d.DomainClass.isin(["Core", "Edge", "Out"] if include_out else ["Core", "Edge"])
    complete = d[PERTURB_COLS].notna().all(axis=1) & d.grid_area_km2.gt(0)
    e = d[dom_ok & d.P20Supported & complete & d.cap.gt(0)].copy().reset_index(drop=True)
    e["feasible_share"] = e["cap"]
    e["demand_service_mismatch"] = e["mismatch_main"]
    return e


def budgets(e: pd.DataFrame) -> dict:
    area, cap = e.grid_area_km2, e.cap
    risk_raw = min(float((area * INTENSITY).sum()), float((area * cap).sum()))
    uniform_raw = float((area * cap.clip(upper=INTENSITY)).sum())
    return {"eligible_grids": len(e), "capacity_km2": float((area * cap).sum()), "risk_raw_km2": risk_raw,
            "uniform_raw_km2": uniform_raw, "common_km2": min(risk_raw, uniform_raw)}


def allocate(e: pd.DataFrame, budget: float, scen) -> tuple[np.ndarray, np.ndarray]:
    full = float((e.grid_area_km2 * e.cap).sum())
    if budget >= full - 1e-9:
        a = e.cap.to_numpy(float).copy()
        return a, a.copy()
    risk = scen.priority_allocate(e, budget)
    uni = scen.uniform_allocate(e, budget)
    area = e.grid_area_km2.to_numpy(float)
    for a in (risk, uni):
        assert (a >= -1e-12).all() and (a <= e.cap.to_numpy() + 1e-9).all()
        assert abs(float((a * area).sum()) - budget) / budget < 1e-6
    return np.clip(risk, 0, None), np.clip(uni, 0, None)


# ----------------------------------------------------------------------------- perturbation rules
def perturb(e: pd.DataFrame, a: np.ndarray, rule: str, gtype: str) -> pd.DataFrame:
    out = e.copy()
    b = e.built_cover_share.to_numpy(float); r = e.bare_share.to_numpy(float)
    if rule == "S-legacy":
        for c in GREEN["T"]:
            out[c] = np.clip(e[c].to_numpy(float) + a, 0, 1)
        out["built_cover_share"] = np.clip(b - a, 0, 1)
        return out
    if rule == "S-main":
        tot = b + r
        with np.errstate(invalid="ignore", divide="ignore"):
            db = np.where(tot > 0, a * b / tot, 0.0)
        dr = a - db
    elif rule == "S-builtfirst":
        db = np.minimum(a, b); dr = a - db
    elif rule == "S-barefirst":
        dr = np.minimum(a, r); db = a - dr
    else:
        raise ValueError(rule)
    out["built_cover_share"] = b - db
    out["bare_share"] = r - dr
    for c in GREEN[gtype]:
        out[c] = e[c].to_numpy(float) + a
    # assertions (preregistration §4.4)
    shares = out[PERTURB_COLS + ["water_share"]].to_numpy(float)
    assert (shares >= -1e-9).all() and (shares <= 1 + 1e-9).all(), f"{rule}/{gtype}: share outside [0,1]"
    s_after = out[WORLDCOVER].sum(axis=1).to_numpy(); s_before = e[WORLDCOVER].sum(axis=1).to_numpy()
    assert (s_after <= np.maximum(1.0, s_before) + 1e-9).all(), f"{rule}/{gtype}: WorldCover sum > 1"
    for c in PERTURB_COLS:
        out[c] = out[c].clip(0, 1)
    return out


def variants():
    v = []
    for g in ["T", "G"]:
        for lab, mult in [("25%", 0.25), ("50%", 0.5), ("100%", 1.0), ("200%", 2.0), ("full capacity", None)]:
            v.append({"set": "main", "rule": "S-main", "type": g, "budget": lab, "mult": mult})
        for rule in ["S-builtfirst", "S-barefirst"]:
            v.append({"set": "main", "rule": rule, "type": g, "budget": "100%", "mult": 1.0})
        v.append({"set": "with_out", "rule": "S-main", "type": g, "budget": "100%", "mult": 1.0})
    v.append({"set": "main", "rule": "S-legacy", "type": "T(legacy)", "budget": "100%", "mult": 1.0})
    for x in v:
        x["id"] = f"{x['set']}|{x['rule']}|{x['type']}|{x['budget']}"
    return v


# ----------------------------------------------------------------------------- bootstrap
def block_bootstrap(df: pd.DataFrame, value_cols: list[str], seed: int) -> dict:
    """10 km blocks resampled within city; returns draws of grid-mean for each value col."""
    rng = np.random.default_rng(seed)
    g = df.groupby(["city_code", "block10"])[value_cols].agg(["sum", "count"])
    total = np.zeros((N_BOOT, len(value_cols))); n = np.zeros(N_BOOT)
    for city, sub in g.groupby(level=0):
        sums = np.column_stack([sub[(c, "sum")].to_numpy() for c in value_cols])
        cnt = sub[(value_cols[0], "count")].to_numpy()
        idx = rng.integers(0, len(sub), (N_BOOT, len(sub)))
        total += sums[idx].sum(axis=1)
        n += cnt[idx].sum(axis=1)
    return {c: total[:, i] / n for i, c in enumerate(value_cols)}


def city_bootstrap(df: pd.DataFrame, cities: list[str], col: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = df.groupby("city_code")[col].agg(["sum", "count"]).reindex(cities).fillna(0)
    idx = rng.integers(0, len(cities), (N_BOOT, len(cities)))
    s = g["sum"].to_numpy()[idx].sum(axis=1); c = g["count"].to_numpy()[idx].sum(axis=1)
    ok = c > 0
    return s[ok] / c[ok]


# ----------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    actual = sha256(PREREG)
    assert actual == PREREG_SHA, f"preregistration changed: {actual}"
    km = main_fold_km()
    info = json.loads((OUT / "A2_final_algorithm.json").read_text(encoding="utf-8"))
    algo_full = {v: k for k, v in ALGO_SHORT.items()}
    scen = scenario_module()

    data = with_folds(load_frame())
    f28 = features28(data)
    pri = pd.read_parquet(OUT / "B1_priority_grid.parquet")[["grid_id", "DomainClass", "cap", "mismatch_main", "priority_class"]]
    osm_area = pd.read_parquet(OSM_GRID).drop_duplicates("grid_id")[["grid_id", "grid_area_m2"]].rename(columns={"grid_area_m2": "osm_grid_area_m2"})
    d = data.merge(pri, on="grid_id", validate="one_to_one").merge(osm_area, on="grid_id", validate="one_to_one")
    d["grid_area_km2"] = d.osm_grid_area_m2 / 1e6
    fcol = f"fold{km}"

    sets = {"main": eligible_frame(d, False), "with_out": eligible_frame(d, True)}
    stats = {k: budgets(e) for k, e in sets.items()}
    V = variants()
    alloc = {}
    for v in V:
        e = sets[v["set"]]; st = stats[v["set"]]
        budget = st["capacity_km2"] if v["mult"] is None else st["common_km2"] * v["mult"]
        v["budget_km2"] = budget
        alloc[v["id"]] = allocate(e, budget, scen)
    write_json({"budgets": stats, "variants": [{k: x[k] for k in ["id", "budget_km2"]} for x in V],
                "with_out_cities": sets["with_out"].city_code.value_counts().to_dict(),
                "main_cities": sets["main"].city_code.value_counts().to_dict()}, OUT / "B3_budget_stats.json")

    # perturbed frames and checks
    frames, legacy_viol = {}, {}
    for v in V:
        e = sets[v["set"]]
        for scheme, a in zip(["risk", "uniform"], alloc[v["id"]]):
            gtype = "T" if v["type"].startswith("T") else "G"
            p = perturb(e, a, v["rule"], gtype)
            if v["rule"] == "S-legacy":
                legacy_viol[scheme] = {"worldcover_sum_gt1": int((p[WORLDCOVER].sum(axis=1) > 1 + 1e-9).sum()),
                                       "built_truncated": int((e.built_cover_share.to_numpy() < a).sum())}
            frames[(v["id"], scheme)] = p
    write_json(legacy_viol, OUT / "B3_legacy_rule_violations.json")

    # cross-fitting
    union = sets["with_out"]
    folder = CKPT / "b3_crossfit"; folder.mkdir(parents=True, exist_ok=True)
    preds = []
    for outcome in OUTCOMES:
        target = TARGETS[outcome]; algo = algo_full[info["final_algorithm"][outcome]]
        lab = d.dropna(subset=[target])
        for k in sorted(d[fcol].unique()):
            path = folder / f"{outcome}_fold{k}.parquet"
            if path.exists():
                preds.append(pd.read_parquet(path)); continue
            ts = time.time()
            model = make_model(algo, f28)
            model.fit(lab.loc[lab[fcol] != k, f28], lab.loc[lab[fcol] != k, target])
            parts = []
            um = union[fcol] == k
            parts.append(pd.DataFrame({"grid_id": union.grid_id[um].to_numpy(), "variant": "baseline", "scheme": "baseline",
                                       "pred": model.predict(union.loc[um, f28])}))
            for (vid, scheme), p in frames.items():
                m = p[fcol] == k
                if m.any():
                    parts.append(pd.DataFrame({"grid_id": p.grid_id[m].to_numpy(), "variant": vid, "scheme": scheme,
                                               "pred": model.predict(p.loc[m, f28])}))
            out = pd.concat(parts, ignore_index=True); out["outcome"] = outcome
            out.to_parquet(path, index=False); preds.append(out)
            log_timing(f"B3 crossfit {outcome} fold {k}", time.time() - ts, ALGO_SHORT[algo])
            print(f"  B3 crossfit {outcome} fold {k}: {time.time() - ts:.0f}s", flush=True)
    P = pd.concat(preds, ignore_index=True)
    base = P[P.variant == "baseline"][["outcome", "grid_id", "pred"]].rename(columns={"pred": "base"})

    # benefits and summaries
    cities = sorted(d.city_code.unique())
    rows, city_rows, grid_out = [], [], []
    for v in V:
        e = sets[v["set"]][["grid_id", "city_code", "block10", "total_population", "grid_area_km2"]].copy()
        e["a_risk"], e["a_uniform"] = alloc[v["id"]]
        for outcome in OUTCOMES:
            s = unit_scale(outcome)
            q = e.copy()
            for scheme in ["risk", "uniform"]:
                pp = P[(P.variant == v["id"]) & (P.scheme == scheme) & (P.outcome == outcome)][["grid_id", "pred"]]
                q = q.merge(pp.rename(columns={"pred": f"pred_{scheme}"}), on="grid_id", validate="one_to_one")
            q = q.merge(base[base.outcome == outcome][["grid_id", "base"]], on="grid_id", validate="one_to_one")
            q["risk_benefit"] = (q.base - q.pred_risk) * s
            q["uniform_benefit"] = (q.base - q.pred_uniform) * s
            q["paired_difference"] = q.risk_benefit - q.uniform_benefit
            assert len(q) == len(e)
            seed = SEED + OUTCOMES.index(outcome)
            bb = block_bootstrap(q, ["risk_benefit", "uniform_benefit", "paired_difference"], seed)
            cb = city_bootstrap(q, cities, "paired_difference", seed + 11)
            tr_r, tr_u = q.a_risk > 0, q.a_uniform > 0
            w = q.total_population.fillna(0).clip(lower=0)
            rows.append({"Variant": v["id"], "EligibleSet": v["set"], "Rule": v["rule"], "Type": v["type"], "Budget": v["budget"],
                         "BudgetKm2": v["budget_km2"], "Outcome": outcome, "Unit": "pp" if outcome == "CmpFreq" else "degC",
                         "EligibleGrids": len(q), "TreatedRisk": int(tr_r.sum()), "TreatedUniform": int(tr_u.sum()),
                         "RiskMean": q.risk_benefit.mean(), "UniformMean": q.uniform_benefit.mean(),
                         "RiskTreatedMean": q.risk_benefit[tr_r].mean(), "UniformTreatedMean": q.uniform_benefit[tr_u].mean(),
                         "Difference": q.paired_difference.mean(),
                         "BlockCILow": np.quantile(bb["paired_difference"], 0.025), "BlockCIHigh": np.quantile(bb["paired_difference"], 0.975),
                         "BlockSupportProb": float((bb["paired_difference"] > 0).mean()),
                         "RiskMeanCILow": np.quantile(bb["risk_benefit"], 0.025), "RiskMeanCIHigh": np.quantile(bb["risk_benefit"], 0.975),
                         "UniformMeanCILow": np.quantile(bb["uniform_benefit"], 0.025), "UniformMeanCIHigh": np.quantile(bb["uniform_benefit"], 0.975),
                         "CityCILow": np.quantile(cb, 0.025), "CityCIHigh": np.quantile(cb, 0.975), "CitySupportProb": float((cb > 0).mean()),
                         "NegShareRiskTreated": float((q.risk_benefit[tr_r] < 0).mean()) if tr_r.any() else np.nan,
                         "NegShareUniformTreated": float((q.uniform_benefit[tr_u] < 0).mean()) if tr_u.any() else np.nan,
                         "PopWeightedDifference": float(np.average(q.paired_difference, weights=w)) if w.sum() else np.nan})
            for city, g in q.groupby("city_code"):
                city_rows.append({"Variant": v["id"], "Outcome": outcome, "City": city, "EligibleGrids": len(g),
                                  "TreatedRisk": int((g.a_risk > 0).sum()), "RiskMean": g.risk_benefit.mean(),
                                  "UniformMean": g.uniform_benefit.mean(), "Difference": g.paired_difference.mean()})
            grid_out.append(q.assign(Variant=v["id"], Outcome=outcome).drop(columns=["block10"]))
        save(pd.DataFrame(rows), "B3_scenario_summary")
    save(pd.DataFrame(city_rows), "B3_city_means")
    pd.concat(grid_out, ignore_index=True).to_parquet(OUT / "B3_grid_benefits.parquet", index=False)

    # perturbed-state support (A5 domain models of each grid's city)
    with open(CKPT / "appdomain_models.pkl", "rb") as fh:
        dm = pickle.load(fh)
    models = dm["models"]
    sup_rows = []
    base_check = []
    for v in V:
        if v["budget"] != "100%":
            continue
        e = sets[v["set"]]
        for scheme, a in zip(["risk", "uniform"], alloc[v["id"]]):
            p = frames[(v["id"], scheme)]
            treated = a > 0
            cls = pd.Series(index=p.index, dtype=object)
            for city, idx in p[treated].groupby("city_code").groups.items():
                _, _, c = models[city].score(p.loc[idx, dm["features"]])
                cls.loc[idx] = c
                if v["id"] == V[2]["id"] and scheme == "risk":
                    _, _, c0 = models[city].score(e.loc[idx, dm["features"]])
                    base_check.append(bool((c0 == e.loc[idx, "DomainClass"].to_numpy()).all()))
            ct = cls[treated]
            sup_rows.append({"Variant": v["id"], "Scheme": scheme, "TreatedGrids": int(treated.sum()),
                             "PerturbedCoreShare": float((ct == "Core").mean()), "PerturbedEdgeShare": float((ct == "Edge").mean()),
                             "PerturbedOutShare": float((ct == "Out").mean()),
                             "PerturbedCoreOrEdgeShare": float(ct.isin(["Core", "Edge"]).mean()),
                             "BaselineOutAmongTreated": int((e.DomainClass[treated] == "Out").sum())})
    save(pd.DataFrame(sup_rows), "B3_perturbed_support")
    write_json({"baseline_rescoring_reproduces_A5_classes": all(base_check), "prereg_sha256": actual}, OUT / "B3_checks.json")
    log_run("b3_scenarios.py", t0, time.time(), f"PREREGISTRATION_scenarios.md SHA-256={actual}; final algorithms {info['final_algorithm']}")
    S = pd.DataFrame(rows)
    print(S[S.Budget == "100%"][["Variant", "Outcome", "RiskMean", "UniformMean", "Difference", "BlockCILow", "BlockCIHigh"]].to_string(index=False))


if __name__ == "__main__":
    main()
