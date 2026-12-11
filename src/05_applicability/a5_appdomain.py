"""A5: applicability domain recomputed with 28 predictors; reference distances from main block folds.

Same procedure as 06.appdomain_primary (outer leave-one-city-out; median impute + standardise + PCA(0.95) fitted
on training cities; reference = validation->training nearest-neighbour distances over the inner folds of the
training cities; Core <= P95 < Edge <= P99 < Out), except: 28 predictors and main block folds.
The fitted per-city transformers are pickled (checkpoints/appdomain_models.pkl) for B3's perturbed-state check.
Reproduction check: same code with the frozen hash folds and 28 predictors must reproduce Step0 D2 set (c).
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


def appdomain(data: pd.DataFrame, features: list[str], fold_col: str):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    rows, models = [], {}
    for city in sorted(data.city_code.unique()):
        tr = data[data.city_code != city]; te = data[data.city_code == city]
        imp = SimpleImputer(strategy="median"); sc = StandardScaler()
        xtr = sc.fit_transform(imp.fit_transform(tr[features]))
        pca = PCA(n_components=0.95, random_state=SEED)
        xtr = pca.fit_transform(xtr)
        folds = tr[fold_col].astype(int).to_numpy()
        ref = []
        for f in sorted(np.unique(folds)):
            nn = NearestNeighbors(n_neighbors=1).fit(xtr[folds != f])
            ref.extend(nn.kneighbors(xtr[folds == f], return_distance=True)[0].ravel())
        ref = np.sort(np.asarray(ref))
        p95, p99 = float(np.quantile(ref, 0.95)), float(np.quantile(ref, 0.99))
        dm = DomainModel(imp, sc, pca, xtr, ref, p95, p99)
        dist, pct, cls = dm.score(te[features])
        rows.append(pd.DataFrame({"GridID": te.grid_id.to_numpy(), "City": city, "Distance": dist, "DomainPct": pct,
                                  "DomainClass": cls, "P95Ref": p95, "P99Ref": p99, "NComp": int(pca.n_components_)}))
        dm._nn = None
        models[city] = dm
        print(f"  appdomain {city}: NComp={pca.n_components_} P95={p95:.3f} P99={p99:.3f}", flush=True)
    return pd.concat(rows, ignore_index=True), models


def class_summary(grid: pd.DataFrame) -> pd.DataFrame:
    out = []
    for city, g in list(grid.groupby("City")) + [("ALL", grid)]:
        c = g.DomainClass.value_counts()
        n = len(g)
        out.append({"City": city, "N": n, **{f"{k}N": int(c.get(k, 0)) for k in ["Core", "Edge", "Out"]},
                    **{f"{k}Share": float(c.get(k, 0) / n) for k in ["Core", "Edge", "Out"]}})
    return pd.DataFrame(out)


def main() -> None:
    t0 = time.time()
    km = main_fold_km()
    info = json.loads((OUT / "A2_final_algorithm.json").read_text(encoding="utf-8"))
    algo_full = {v: k for k, v in ALGO_SHORT.items()}
    data = with_folds(load_frame())
    f28 = features28(data)

    # reproduction check with frozen hash folds (Step0 D2 set c: 54,650 / 2,763 / 789)
    rep_grid, _ = appdomain(data, f28, "spatial_fold")
    d2 = pd.read_parquet(DIAG / "D2_appdomain_grid_all_sets.parquet")
    rep_tot = rep_grid.DomainClass.value_counts().to_dict()
    ref = d2[d2.Set.str.startswith("c")][["GridID", "DomainClass", "Distance"]]
    j = rep_grid.merge(ref, on="GridID", suffixes=("", "_D2"))
    check = {"Step1_hashfold_28_totals": rep_tot, "D2_set": sorted(d2.Set.unique()),
             "D2_c_totals": ref.DomainClass.value_counts().to_dict(), "n_matched": len(j),
             "class_identical_share": float((j.DomainClass == j.DomainClass_D2).mean()),
             "max_abs_distance_diff": float((j.Distance - j.Distance_D2).abs().max())}
    check["reproduces"] = bool(check["class_identical_share"] == 1.0 and check["max_abs_distance_diff"] < 1e-9)
    write_json(check, OUT / "A5_reproduction_check.json")
    if not check["reproduces"]:
        (OUT / "STOP_PartA.md").write_text(f"# STOP: A5 cannot reproduce Step0 D2 (c)\n\n{json.dumps(check, indent=1)}\n", encoding="utf-8")
        raise SystemExit(3)

    grid, models = appdomain(data, f28, f"fold{km}")
    grid.to_parquet(OUT / "appdomain_grid_r1.parquet", index=False)
    with open(CKPT / "appdomain_models.pkl", "wb") as fh:
        pickle.dump({"features": f28, "fold_col": f"fold{km}", "models": models}, fh)
    save(class_summary(grid), "A5_appdomain_city_summary")

    err_rows, corr_rows = [], []
    for outcome in OUTCOMES:
        s = unit_scale(outcome)
        algo = algo_full[info["final_algorithm"][outcome]]
        for source, tag, scheme, fcol in [("LOCO", "ladder_loco_28", "loco", None),
                                          (f"Block{km}km_CV", f"ladder_block{km}_28", "fold", f"fold{km}")]:
            oof = cv_oof(data, outcome, f28, algo, scheme, fcol, tag).dropna(subset=["y"])
            m = oof.merge(grid[["GridID", "DomainPct", "DomainClass"]], left_on="grid_id", right_on="GridID")
            m["AbsErr"] = (m.y - m.pred).abs() * s
            corr_rows.append({"Outcome": outcome, "ErrorSource": source, "Algorithm": ALGO_SHORT[algo], "N": len(m),
                              "Spearman_DomainPct_AbsErr": float(m[["DomainPct", "AbsErr"]].corr(method="spearman").iloc[0, 1])})
            for cls in ["Core", "Edge", "Out"]:
                g = m[m.DomainClass == cls]
                err_rows.append({"Outcome": outcome, "ErrorSource": source, "DomainClass": cls, "N": len(g),
                                 "MAE": float(g.AbsErr.mean()), "RMSE": float(np.sqrt((g.AbsErr ** 2).mean()))})
    save(pd.DataFrame(err_rows), "A5_domain_error_by_class")
    save(pd.DataFrame(corr_rows), "A5_domain_error_spearman")
    log_run("a5_appdomain.py", t0, time.time(), f"28 predictors, reference folds fold{km}; reproduction={rep_tot}")
    print(class_summary(grid).to_string(index=False)); print(pd.DataFrame(corr_rows).to_string(index=False))


if __name__ == "__main__":
    main()
