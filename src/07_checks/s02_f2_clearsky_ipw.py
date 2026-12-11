"""S02-F.2-F.5 (D-20): are valid day-night pairs warmer than all days? IPW-corrected compound frequency.

Grid-day universe: 58,202 grids x May-Sep 2018-2022. Valid pair = Q2_day and Q2_night both non-missing (the definition of
valid_paired_observations in 15_compfreq_final_rescue_redefinition/03). Compound hot = day > P90 and night > P90 (Q2 city x DOY thresholds).
ERA5-Land background temperature through read_unrestricted (not a predictor; D-04 not affected).
 F.2 per city: mean ERA5 daily max over valid grid-days minus mean over all grid-days; per-grid difference distribution.
 F.3 per city logistic regression: valid ~ Tmax anomaly + month (anomaly = Tmax - mean Tmax of the same ERA5 cell over
     2018-2022 days within DOY +-15). Fitted on (ERA5 cell, date) aggregates as binomial counts (identical likelihood).
 F.4 IPW: weight 1/p_hat on valid grid-days, truncated at the 99th percentile of all valid grid-day weights;
     weighted CmpFreq = sum(w * hot) / sum(w) for P20 grids. Report means (GBA, city), Spearman, top-10% Jaccard,
     HGB 20 km main-fold R2 of the IPW target vs the original (same code).
 F.5 data/S02_cmpfreq_ipw.parquet (not written into the main table).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: shared modules in src/00_common
import data_access as da  # noqa: E402

da.set_stage("s02")
REASON = ("S02-F (D-20)：ERA5-Land 逐日 2 m 气温只作为背景气温，用于检验晴空选择偏差与估计观测概率，"
          "不是预测变量，不违反 D-04")


def main():
    t0 = time.time()
    res = da.results_dir()
    tab = res / "tables"
    era = da.read_unrestricted("s02.era5land_daily", None, reason=REASON)
    lk = da.read_unrestricted("s02.era5land_grid_lookup", ["grid_id", "cell_id"], reason=REASON)
    # climatology: same cell, 2018-2022, DOY within +-15 days
    era["doy"] = era.date.dt.dayofyear
    clim = []
    for cid, g in era.groupby("cell_id"):
        doy, tx = g.doy.to_numpy(), g.t2m_max_c.to_numpy()
        d = np.abs(doy[:, None] - doy[None, :]) <= 15
        clim.append(pd.Series((d * tx[None, :]).sum(1) / d.sum(1), index=g.index))
    era["tmax_clim"] = pd.concat(clim)
    era["tmax_anom"] = era.t2m_max_c - era.tmax_clim
    assert abs(era.loc[era.date.dt.month.between(5, 9), "tmax_anom"].mean()) < 0.5, "anomaly should be centred near 0"
    era = era[era.date.dt.month.between(5, 9)][["cell_id", "date", "t2m_max_c", "t2m_mean_c", "tmax_anom"]]

    t = da.load_analysis_table(["grid_id", "city_code", "p20_flag", "n_pairs_q2", da.target("cmp"), "fold_20km"] + da.FEATURES28)
    con = duckdb.connect(); con.execute("SET threads=8")
    con.register("era", era); con.register("lk", lk); con.register("grid", t[["grid_id", "city_code"]])
    thr = da.path_of("shared.thresholds_q2").as_posix()
    daily = (da.path_of("registry.native_daily_dir") / "area_weighted_native_daily_*.parquet").as_posix()
    lookup = da.path_of("shared.grid_lookup_native").as_posix()
    # complete grid x date universe (the native daily files store only grid-days with at least one observation)
    dts = pd.DataFrame({"date": pd.concat([pd.Series(pd.date_range(f"{y}-05-01", f"{y}-09-30")) for y in range(2018, 2023)], ignore_index=True)})
    dts["doy"] = dts.date.dt.dayofyear
    con.register("dts", dts)
    con.execute(f"""CREATE TEMP TABLE gd AS
      SELECT l.grid_id, l.city_code, dt.date, month(dt.date) AS month, k.cell_id,
             (d.Q2_day IS NOT NULL AND d.Q2_night IS NOT NULL)::INT AS valid,
             coalesce(d.Q2_day > th.day_threshold_p90 AND d.Q2_night > th.night_threshold_p90, false)::INT AS hot
      FROM read_parquet('{lookup}') l CROSS JOIN dts dt JOIN lk k ON k.grid_id = l.grid_id
      LEFT JOIN read_parquet('{daily}') d ON d.grid_index = l.grid_index AND d.date = dt.date
      LEFT JOIN read_parquet('{thr}') th ON th.specification = 'Q2' AND th.city_code = l.city_code AND th.day_of_year = dt.doy""")
    n_gd = con.execute("SELECT count(*), sum(valid), sum(hot) FROM gd").fetchone()
    assert n_gd[0] == 58202 * len(dts), n_gd
    # check against the main table: per-grid valid pairs and CmpFreq must reproduce n_pairs_q2 / cmpfreq_q2_frac
    chk = con.execute("SELECT grid_id, sum(valid) n, sum(hot*valid) h FROM gd GROUP BY 1").fetch_df().merge(t, on="grid_id", how="right")
    chk["n"] = chk.n.fillna(0)
    assert (chk.n == chk.n_pairs_q2).all(), "valid pairs do not reproduce n_pairs_q2"
    cm = chk[chk.p20_flag]
    assert np.allclose(cm.h / cm.n, cm[da.target("cmp")]), "CmpFreq not reproduced"

    # ---------------- F.2 clear-sky warm bias
    city = con.execute("""SELECT g.city_code, count(*) n_all, sum(valid) n_valid,
        avg(e.t2m_max_c) tmax_all, sum(e.t2m_max_c*valid)/sum(valid) tmax_valid,
        avg(e.t2m_mean_c) tmean_all, sum(e.t2m_mean_c*valid)/sum(valid) tmean_valid,
        avg(e.tmax_anom) anom_all, sum(e.tmax_anom*valid)/sum(valid) anom_valid
        FROM gd g JOIN era e USING(cell_id, date) GROUP BY 1 ORDER BY 1""").fetch_df()
    tot = con.execute("""SELECT 'GBA total' city_code, count(*) n_all, sum(valid) n_valid, avg(e.t2m_max_c) tmax_all,
        sum(e.t2m_max_c*valid)/sum(valid) tmax_valid, avg(e.t2m_mean_c) tmean_all, sum(e.t2m_mean_c*valid)/sum(valid) tmean_valid,
        avg(e.tmax_anom) anom_all, sum(e.tmax_anom*valid)/sum(valid) anom_valid FROM gd g JOIN era e USING(cell_id, date)""").fetch_df()
    city = pd.concat([city, tot], ignore_index=True)
    city["valid_share"] = city.n_valid / city.n_all
    city["tmax_valid_minus_all_degC"] = city.tmax_valid - city.tmax_all
    city["tmean_valid_minus_all_degC"] = city.tmean_valid - city.tmean_all
    city["anom_valid_minus_all_degC"] = city.anom_valid - city.anom_all
    pg = con.execute("""SELECT g.grid_id, g.city_code, sum(valid) n_valid,
        sum(e.t2m_max_c*valid)/nullif(sum(valid),0) - avg(e.t2m_max_c) diff FROM gd g JOIN era e USING(cell_id, date) GROUP BY 1, 2""").fetch_df()
    dist = []
    for c_, g in list(pg.dropna(subset=["diff"]).groupby("city_code")) + [("GBA total", pg.dropna(subset=["diff"]))]:
        q = g["diff"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        dist.append({"city_code": c_, "n_grids": len(g), "mean": g["diff"].mean(), "p05": q[0.05], "p25": q[0.25], "median": q[0.5],
                     "p75": q[0.75], "p95": q[0.95], "share_grids_positive": float((g["diff"] > 0).mean())})
    city.to_csv(tab / "S02_F_clearsky_bias_by_city.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dist).to_csv(tab / "S02_F_clearsky_bias_grid_distribution.csv", index=False, encoding="utf-8-sig")
    print(city[["city_code", "valid_share", "tmax_valid_minus_all_degC", "anom_valid_minus_all_degC"]].to_string())

    # ---------------- F.3 observation probability model per city (binomial on cell-date aggregates)
    agg = con.execute("""SELECT g.city_code, g.cell_id, g.date, any_value(g.month) AS month, count(*) AS n, sum(valid) AS k
                         FROM gd g GROUP BY 1, 2, 3""").fetch_df().merge(era[["cell_id", "date", "tmax_anom"]], on=["cell_id", "date"])
    import statsmodels.api as sm
    coefs, preds = [], []
    for c_, g in agg.groupby("city_code"):
        X = pd.get_dummies(g.month.astype(int), prefix="m", drop_first=True, dtype=float)
        X.insert(0, "tmax_anom", g.tmax_anom.values); X = sm.add_constant(X)
        y = np.c_[g.k, g.n - g.k]
        fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
        for name in fit.params.index:
            coefs.append({"city_code": c_, "term": name, "coef": fit.params[name], "se": fit.bse[name], "p": fit.pvalues[name]})
        coefs.append({"city_code": c_, "term": "_n_cell_days", "coef": len(g)})
        coefs.append({"city_code": c_, "term": "_odds_ratio_per_1degC_anom", "coef": float(np.exp(fit.params["tmax_anom"]))})
        preds.append(g[["cell_id", "date"]].assign(city_code=c_, p_hat=fit.predict(X)))
    pd.DataFrame(coefs).to_csv(tab / "S02_F_obs_probability_model.csv", index=False, encoding="utf-8-sig")
    ph = pd.concat(preds, ignore_index=True)
    con.register("ph", ph)

    # ---------------- F.4 IPW CmpFreq
    w99 = con.execute("SELECT quantile_cont(1.0/p.p_hat, 0.99) FROM gd g JOIN ph p USING(city_code, cell_id, date) WHERE g.valid = 1").fetchone()[0]
    ipw = con.execute(f"""SELECT g.grid_id, sum(valid) n_pairs, sum(hot*valid) n_hot,
          sum(least(1.0/p.p_hat, {w99}) * hot * valid) / sum(least(1.0/p.p_hat, {w99}) * valid) cmpfreq_ipw,
          avg(least(1.0/p.p_hat, {w99})) FILTER (WHERE valid = 1) mean_weight,
          sum((1.0/p.p_hat > {w99})::INT * valid) n_truncated
        FROM gd g JOIN ph p USING(city_code, cell_id, date) GROUP BY 1""").fetch_df()
    con.close()
    d = t.merge(ipw, on="grid_id", how="left")
    d["cmpfreq_ipw"] = d.cmpfreq_ipw.where(d.p20_flag)
    cmpc = da.target("cmp")
    out = d[["grid_id", "city_code", "p20_flag", "n_pairs_q2", cmpc, "cmpfreq_ipw", "mean_weight", "n_truncated"]].copy()
    out.to_parquet(res / "data" / "S02_cmpfreq_ipw.parquet", index=False)

    p = d[d.p20_flag]
    rows = []
    for c_, g in list(p.groupby("city_code")) + [("GBA total", p)]:
        rows.append({"city_code": c_, "n_grids": len(g), "mean_cmpfreq_original_pct": 100 * g[cmpc].mean(),
                     "mean_cmpfreq_ipw_pct": 100 * g.cmpfreq_ipw.mean(), "diff_pp": 100 * (g.cmpfreq_ipw.mean() - g[cmpc].mean()),
                     "spearman": float(spearmanr(g[cmpc], g.cmpfreq_ipw).correlation)})
    summ = pd.DataFrame(rows)
    top = lambda s: set(s.index[s >= s.quantile(0.9)])
    a, b = top(p.set_index("grid_id")[cmpc]), top(p.set_index("grid_id").cmpfreq_ipw)
    perf = []
    for name, col in [("original", cmpc), ("IPW", "cmpfreq_ipw")]:
        dd = d.assign(_y=d[col])
        oof = da.block_cv(dd, "_y", da.FEATURES28, "fold_20km")
        perf.append({"target": name, **da.metrics(oof.y, oof.pred)})
    perf = pd.DataFrame(perf)
    extra = pd.DataFrame([{"city_code": "GBA total", "metric": "top10_jaccard", "value": len(a & b) / len(a | b)},
                          {"city_code": "GBA total", "metric": "weight_truncation_p99", "value": w99},
                          {"city_code": "GBA total", "metric": "HGB20km_R2_original", "value": perf.R2[0]},
                          {"city_code": "GBA total", "metric": "HGB20km_R2_IPW", "value": perf.R2[1]},
                          {"city_code": "GBA total", "metric": "HGB20km_MAE_pp_original", "value": 100 * perf.MAE[0]},
                          {"city_code": "GBA total", "metric": "HGB20km_MAE_pp_IPW", "value": 100 * perf.MAE[1]},
                          {"city_code": "GBA total", "metric": "grid_days_total", "value": n_gd[0]},
                          {"city_code": "GBA total", "metric": "grid_days_valid_pairs", "value": n_gd[1]}])
    summ.to_csv(tab / "S02_F_ipw_summary_by_city.csv", index=False, encoding="utf-8-sig")
    extra.to_csv(tab / "S02_F_ipw_summary.csv", index=False, encoding="utf-8-sig")
    print(summ.to_string()); print(extra.to_string())
    da.log_run("S02-F", Path(__file__).name, t0, time.time(),
               f"read_unrestricted reason: {REASON}; R2 original {perf.R2[0]:.4f} IPW {perf.R2[1]:.4f}",
               [str(da.path_of(k)) for k in ["s02.era5land_daily", "s02.era5land_grid_lookup", "registry.native_daily_dir", "shared.thresholds_q2"]])


if __name__ == "__main__":
    main()
