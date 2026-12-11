"""S02-D (D-18): historical back-test - redesign and power assessment ONLY. No outcome data after 2018 is computed or read.

Frozen design (task book S02-D, not adjusted during execution):
 1 periods  pre 2017-2018, post 2022-2024 (signals only); placebo 2013-2015 vs 2016-2018 (heat only).
 2 urban    round(lcz_mode) in 1..10, or WorldCover built_cover_share >= 0.20.
 3 exclude  (a) DwBare in any year 2016-2021 >= pre-mean(2017-18) + 0.10; (b) DwBuilt post-mean - pre-mean >= +0.05
            (repaired DW, missing years ignored). Same rule for treated and controls.
 4 treated  urban, dDW green (post - pre) in the top 5% (main) / 2% (secondary) of urban grids, and dNDVI > 0; exclusions applied.
 5 controls urban, |dDW - median| <= 0.25 SD and |dNDVI - median| <= 0.25 SD (median, SD over urban grids); exclusions applied.
 6 matching within city, Mahalanobis (covariance of treated + control pool, all cities), 4 nearest controls with replacement,
            variables built_cover_share, tree_share, vegetation_share, building_height_mean, lcz_built_type, pre DayHeat (2016-18),
            pre NightHeat (2016-18). SMD before / after matching.
 7 cluster  40 km square blocks (EPSG:6933); block bootstrap over treated grids' 40 km blocks, 2,000 draws, seed.
 8 MDE      2.8 x bootstrap SE of mean(treated - matched control) computed on the PLACEBO change (2016-18 minus 2013-15).
 9 expected S01 conversion (2021 cross-section, DW 8 classes -> WorldCover shares; NDVI+EVI also reported) applied to the
            post-pre signal change, through the Q2 main-target 20 km cross-fitted HGB models; mean(treated - matched control).
            Judgement uses the DW conversion.
10 placebo  mean(treated - matched control) of the placebo change with its 95% percentile bootstrap interval.
Criteria (DayHeat; all four within the main or the secondary tier): (i) matched treated >= 200; (ii) all |SMD| < 0.10;
(iii) placebo 95% CI contains 0 and |placebo| <= MDE; (iv) |expected| / MDE >= 1. NightHeat reported only.
Heat data: D-16 makes Q2 the main version, so annual Q2 DayHeat/NightHeat 2013-2018 are rebuilt from the native daily Q2 LST with
the S01 E0 definition (city x date reference = median of built grids, same drop rule), per grid-year. Years after 2018 are NOT built.
Outputs: tables/S02_backtest_design_power.csv, tables/S02_backtest_smd.csv, data/S02_backtest_design_cells.parquet.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

da.set_stage("s02")
PRE = [2017, 2018]
POST_YEARS = [2022, 2023, 2024]
PLAC_A, PLAC_B = [2013, 2014, 2015], [2016, 2017, 2018]
DW_CLASSES = ["DwTrees", "DwGrass", "DwFloodedVegetation", "DwShrubAndScrub", "DwCrops", "DwBuilt", "DwBare", "DwWater"]
WC_TARGETS = ["tree_share", "vegetation_share", "built_cover_share", "bare_share"]
MATCH_VARS = ["built_cover_share", "tree_share", "vegetation_share", "building_height_mean", "lcz_built_type", "preDay", "preNight"]
TIERS = {"main (top 5%)": 0.05, "secondary (top 2%)": 0.02}
K, B = 4, 2000


def q2_annual_heat(t: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """S01 E0 definition per grid-year (only the listed years)."""
    con = duckdb.connect(); con.execute("SET threads=8")
    built = t[["grid_id", "city_code"]].assign(built=(t.built_cover_share >= 0.10))
    nb = built.groupby("city_code").built.sum().rename("n_built").reset_index()
    nb["min_required"] = np.minimum(30, 0.5 * nb.n_built)
    con.register("built", built); con.register("nbuilt", nb)
    files = [(da.path_of("registry.native_daily_dir") / f"area_weighted_native_daily_{y}.parquet").as_posix() for y in years]
    lookup = da.path_of("shared.grid_lookup_native").as_posix()
    con.execute(f"""CREATE TEMP TABLE base AS
      SELECT l.grid_id, l.city_code, d.date, d.year, d.Q2_day AS day_lst, d.Q2_night AS night_lst, b.built
      FROM read_parquet({files}) d JOIN read_parquet('{lookup}') l USING(grid_index) JOIN built b USING(grid_id, city_code)
      WHERE month(d.date) BETWEEN 5 AND 9""")
    out = None
    for period in ["day", "night"]:
        col = f"{period}_lst"
        g = con.execute(f"""
          WITH refd AS (SELECT city_code, date, count({col}) FILTER (WHERE built) AS nb, median({col}) FILTER (WHERE built) AS refv FROM base GROUP BY 1, 2),
          ok AS (SELECT r.city_code, r.date, r.refv FROM refd r JOIN nbuilt n USING(city_code) WHERE r.nb >= n.min_required AND r.nb > 0)
          SELECT b.grid_id, b.year, avg(b.{col} - ok.refv) AS {period}heat_q2_year, count(*) AS n_{period}
          FROM base b JOIN ok USING(city_code, date) WHERE b.{col} IS NOT NULL GROUP BY 1, 2""").fetch_df()
        out = g if out is None else out.merge(g, on=["grid_id", "year"], how="outer")
    con.close()
    return out


def smd(a: pd.Series, b: pd.Series, wb=None, sd_ref=None) -> float:
    ma = a.mean()
    mb = np.average(b, weights=wb) if wb is not None else b.mean()
    sd = sd_ref if sd_ref is not None else np.sqrt((a.var() + b.var()) / 2)
    return float((ma - mb) / sd) if sd > 0 else 0.0


def main():
    t0 = time.time()
    res = da.results_dir()
    rng = np.random.default_rng(da.SEED)
    t = da.load_analysis_table()
    import geopandas as gpd
    g = gpd.read_file(da.path_of("shared.grid_gpkg"), columns=["grid_id"])
    c = g.geometry.centroid
    t = t.merge(pd.DataFrame({"grid_id": g.grid_id, "x": c.x.values, "y": c.y.values}), on="grid_id", validate="one_to_one")
    t["block40_id"] = (np.floor(t.x / 40000).astype(int).astype(str) + "_" + np.floor(t.y / 40000).astype(int).astype(str))

    # ---------------- signals (repaired DW; DwTrees requested so that missing rows are restored to NaN)
    dw = da.load_dw_probabilities(["grid_id", "year", "DwGreen"] + DW_CLASSES)
    pm = lambda df, col, yrs: df[df.year.isin(yrs)].groupby("grid_id")[col].mean()
    nd = da.read_table("registry.modis_ndvi_evi", ["grid_id", "year", "ndvi_summer_mean", "evi_summer_mean"], table="modis_ndvi")
    t["dDW"] = t.grid_id.map(pm(dw, "DwGreen", POST_YEARS) - pm(dw, "DwGreen", PRE))
    t["dNDVI"] = t.grid_id.map(pm(nd, "ndvi_summer_mean", POST_YEARS) - pm(nd, "ndvi_summer_mean", PRE))
    t["dEVI"] = t.grid_id.map(pm(nd, "evi_summer_mean", POST_YEARS) - pm(nd, "evi_summer_mean", PRE))
    for cl in DW_CLASSES:
        t[f"d_{cl}"] = t.grid_id.map(pm(dw, cl, POST_YEARS) - pm(dw, cl, PRE))
    bare_pre = pm(dw, "DwBare", PRE)
    bare_max = dw[dw.year.between(2016, 2021)].groupby("grid_id").DwBare.max()
    t["excl_bare"] = t.grid_id.map(bare_max - bare_pre) >= 0.10
    t["excl_built"] = t.grid_id.map(pm(dw, "DwBuilt", POST_YEARS) - pm(dw, "DwBuilt", PRE)) >= 0.05
    t["excluded"] = t.excl_bare | t.excl_built

    # ---------------- urban, treated, controls
    t["urban"] = t.lcz_mode.round().between(1, 10) | (t.built_cover_share >= 0.20)
    u = t[t.urban & t.dDW.notna() & t.dNDVI.notna()]
    med_dw, sd_dw, med_nd, sd_nd = u.dDW.median(), u.dDW.std(), u.dNDVI.median(), u.dNDVI.std()
    t["control_pool"] = (t.urban & t.dDW.notna() & t.dNDVI.notna() & ((t.dDW - med_dw).abs() <= 0.25 * sd_dw)
                         & ((t.dNDVI - med_nd).abs() <= 0.25 * sd_nd) & ~t.excluded)

    # ---------------- Q2 annual heat 2013-2018 only (placebo + pre levels); post-period heat is never built
    heat = q2_annual_heat(t, list(range(2013, 2019)))
    assert heat.year.max() <= 2018
    for lab, col in [("Day", "dayheat_q2_year"), ("Night", "nightheat_q2_year")]:
        t[f"pre{lab}"] = t.grid_id.map(pm(heat, col, PLAC_B))
        t[f"plac{lab}"] = t.grid_id.map(pm(heat, col, PLAC_B) - pm(heat, col, PLAC_A))

    # ---------------- expected-effect machinery (S01 conversion, refitted identically; Q2 20 km cross-fitted HGB)
    from sklearn.linear_model import LinearRegression
    dw21 = dw[dw.year == 2021].set_index("grid_id")[DW_CLASSES]
    nd21 = nd[nd.year == 2021].set_index("grid_id")[["ndvi_summer_mean", "evi_summer_mean"]]
    conv, conv_r2 = {}, {}
    for src, X in [("DW", dw21), ("NDVI", nd21)]:
        d = t.set_index("grid_id")[WC_TARGETS].join(X, how="inner").dropna()
        for yv in WC_TARGETS:
            lr = LinearRegression().fit(d[X.columns], d[yv]); conv[(src, yv)] = lr; conv_r2[(src, yv)] = lr.score(d[X.columns], d[yv])
    s01conv = da.read_table("s01.dw_signal_conversion", ["source", "worldcover_share", "R2"], table="s01_conv")
    for r in s01conv.itertuples():
        assert abs(conv_r2[(r.source, r.worldcover_share)] - r.R2) < 1e-9, "conversion differs from S01"
    models = {}
    for lab, tn in [("Day", "day"), ("Night", "night")]:
        col = da.target(tn)
        lab_rows = t.dropna(subset=[col])
        for k in sorted(t.fold_20km.unique()):
            tr = lab_rows[lab_rows.fold_20km != k]
            models[(lab, k)] = da.make_hgb(da.FEATURES28).fit(tr[da.FEATURES28], tr[col])

    def expected(d: pd.DataFrame, src: str, lab: str) -> pd.Series:
        Xc = d[[f"d_{cl}" for cl in DW_CLASSES]].values if src == "DW" else d[["dNDVI", "dEVI"]].values
        f0 = d[da.FEATURES28].copy(); f1 = f0.copy()
        for yv in WC_TARGETS:
            f1[yv] = (f0[yv] + conv[(src, yv)].coef_ @ Xc.T).clip(0, 1)
        f1["blue_green_share"] = (f0.blue_green_share + (f1.vegetation_share - f0.vegetation_share)).clip(0, 1)
        out = pd.Series(np.nan, index=d.index)
        for k, idx in d.groupby("fold_20km").groups.items():
            out.loc[idx] = models[(lab, k)].predict(f1.loc[idx]) - models[(lab, k)].predict(f0.loc[idx])
        return out

    rows, smd_rows, cell_rows = [], [], []
    for tier, q in TIERS.items():
        thr = u.dDW.quantile(1 - q)
        treated0 = t[t.urban & t.dDW.notna() & (t.dDW >= thr) & (t.dNDVI > 0)]
        treated = treated0[~treated0.excluded].dropna(subset=MATCH_VARS + ["placDay", "placNight"])
        pool = t[t.control_pool].dropna(subset=MATCH_VARS + ["placDay", "placNight"])
        Z = pd.concat([treated[MATCH_VARS], pool[MATCH_VARS]])
        VI = np.linalg.pinv(np.cov(Z.values, rowvar=False))
        pairs = []
        for city, tc in treated.groupby("city_code"):
            pc = pool[pool.city_code == city]
            if len(pc) < K:
                continue
            A, Bm = tc[MATCH_VARS].values, pc[MATCH_VARS].values
            diff = A[:, None, :] - Bm[None, :, :]
            dist = np.sqrt(np.einsum("ijk,kl,ijl->ij", diff, VI, diff))
            nn = np.argsort(dist, axis=1, kind="stable")[:, :K]
            for i, gid in enumerate(tc.grid_id.values):
                for r_, j in enumerate(nn[i]):
                    pairs.append({"tier": tier, "treated_grid_id": gid, "control_grid_id": pc.grid_id.values[j], "match_rank": r_ + 1,
                                  "mahalanobis": float(dist[i, j]), "city_code": city})
        P = pd.DataFrame(pairs)
        mt = treated[treated.grid_id.isin(P.treated_grid_id)].set_index("grid_id")
        pc_all = pool.set_index("grid_id")
        wts = P.control_grid_id.value_counts()
        mc = pc_all.loc[wts.index]
        # SMD before / after (denominator = pooled SD of treated and full pool before matching)
        for v in MATCH_VARS:
            sdr = np.sqrt((treated[v].var() + pool[v].var()) / 2)
            smd_rows.append({"tier": tier, "variable": v, "SMD_before": smd(treated[v], pool[v], sd_ref=sdr),
                             "SMD_after": smd(mt[v], mc[v], wb=wts.values, sd_ref=sdr),
                             "mean_treated": float(mt[v].mean()), "mean_matched_control_weighted": float(np.average(mc[v], weights=wts.values)),
                             "mean_control_pool": float(pool[v].mean())})
        smd_t = pd.DataFrame([r for r in smd_rows if r["tier"] == tier])
        P = P.merge(t[["grid_id", "block40_id"]].rename(columns={"grid_id": "treated_grid_id", "block40_id": "treated_block40_id"}),
                    on="treated_grid_id")
        cell_rows.append(P)
        blocks = mt.block40_id
        ub = np.array(sorted(blocks.unique()))
        bidx = {b: np.where(blocks.values == b)[0] for b in ub}
        draws = [np.concatenate([bidx[b] for b in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(B)]
        for lab in ["Day", "Night"]:
            ctrl_mean = P.assign(v=P.control_grid_id.map(pc_all[f"plac{lab}"])).groupby("treated_grid_id").v.mean()
            dpl = (mt[f"plac{lab}"] - ctrl_mean.reindex(mt.index)).values
            boot = np.array([dpl[ix].mean() for ix in draws])
            se = float(boot.std(ddof=1)); mde = 2.8 * se
            pl, lo, hi = float(dpl.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
            exp = {}
            for src in ["DW", "NDVI"]:
                et = expected(mt.reset_index(), src, lab).values
                ec_g = expected(pc_all.loc[P.control_grid_id.unique()].reset_index(), src, lab)
                ec_g.index = P.control_grid_id.unique()
                ec = P.assign(v=P.control_grid_id.map(ec_g)).groupby("treated_grid_id").v.mean().reindex(mt.index).values
                exp[src] = float(np.mean(et - ec))
            n_m = len(mt)
            c1, c2 = n_m >= 200, bool((smd_t.SMD_after.abs() < 0.10).all())
            c3, c4 = (lo <= 0 <= hi) and abs(pl) <= mde, abs(exp["DW"]) / mde >= 1
            rows.append({"outcome": f"{lab}Heat", "tier": tier, "dDW_threshold": float(thr), "n_treated_candidates": len(treated0),
                         "n_excluded_construction": int(treated0.excluded.sum()), "n_treated_matched": n_m,
                         "n_control_pool": len(pool), "n_unique_matched_controls": int(P.control_grid_id.nunique()),
                         "n_blocks40_treated": len(ub), "max_abs_SMD_after": float(smd_t.SMD_after.abs().max()),
                         "max_abs_SMD_before": float(smd_t.SMD_before.abs().max()),
                         "placebo_diff_degC": pl, "placebo_ci95_low": lo, "placebo_ci95_high": hi, "bootstrap_SE_degC": se, "MDE_degC": mde,
                         "expected_effect_DW_degC": exp["DW"], "expected_effect_NDVI_degC": exp["NDVI"],
                         "ratio_expected_DW_over_MDE": abs(exp["DW"]) / mde, "ratio_expected_NDVI_over_MDE": abs(exp["NDVI"]) / mde,
                         "c1_n_ge_200": c1, "c2_all_abs_SMD_lt_0.10": c2, "c3_placebo_ci_has_0_and_le_MDE": c3, "c4_ratio_DW_ge_1": c4,
                         "all_four_met": bool(c1 and c2 and c3 and c4),
                         "role": "decision (DayHeat)" if lab == "Day" else "report only (NightHeat)"})
    out = pd.DataFrame(rows)
    day = out[out.outcome == "DayHeat"]
    verdict = "PASS: back-test can go ahead" if day.all_four_met.any() else "FAIL: back-test abandoned (D-18)"
    out["overall_judgement"] = verdict
    out.to_csv(res / "tables" / "S02_backtest_design_power.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(smd_rows).to_csv(res / "tables" / "S02_backtest_smd.csv", index=False, encoding="utf-8-sig")
    cells = pd.concat(cell_rows, ignore_index=True)
    cells.to_parquet(res / "data" / "S02_backtest_design_cells.parquet", index=False)
    print(out.T.to_string()); print(pd.DataFrame(smd_rows).to_string())
    da.log_run("S02-D", Path(__file__).name, t0, time.time(), f"{verdict}; no post-period heat built or read",
               [str(da.path_of(k)) for k in ["shared.analysis_table_r2", "registry.dw_landcover", "registry.modis_ndvi_evi",
                                             "registry.native_daily_dir", "s01.dw_signal_conversion"]])


if __name__ == "__main__":
    main()
