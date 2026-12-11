"""S03-E (D-24): IPW truncation-point sensitivity for CmpFreq (95th, 99th = S02 baseline, 99.5th percentile of the weights).

The S02 F observation-probability model is refitted with identical code (copied from 02_Code/S02_foundation_update/s02_f2_clearsky_ipw.py:
complete 58,202 x 765 grid-day universe, per-city binomial GLM on ERA5-Land cell-date counts, valid ~ Tmax anomaly + month).
Check: the 99th-percentile version must reproduce S02 data/S02_cmpfreq_ipw.parquet.
For each truncation: GBA and city IPW means, grid-wise Spearman with the original, top-10% Jaccard, 20 km main-fold HGB R2.
ERA5 is background temperature only (read_unrestricted). Output: tables/S03_E_ipw_truncation.csv.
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

da.set_stage("s03")
REASON = ("S03-E (D-24)：ERA5-Land 逐日 2 m 气温只作为背景气温，用于估计晴空观测概率（IPW 截断点敏感性），"
          "不是预测变量，不违反 D-04")
TRUNC = [0.95, 0.99, 0.995]


def main():
    t0 = time.time()
    res = da.results_dir()
    era = da.read_unrestricted("s02.era5land_daily", None, reason=REASON)
    lk = da.read_unrestricted("s02.era5land_grid_lookup", ["grid_id", "cell_id"], reason=REASON)
    era["doy"] = era.date.dt.dayofyear
    clim = []
    for cid, g in era.groupby("cell_id"):
        doy, tx = g.doy.to_numpy(), g.t2m_max_c.to_numpy()
        d = np.abs(doy[:, None] - doy[None, :]) <= 15
        clim.append(pd.Series((d * tx[None, :]).sum(1) / d.sum(1), index=g.index))
    era["tmax_anom"] = era.t2m_max_c - pd.concat(clim)
    era = era[era.date.dt.month.between(5, 9)][["cell_id", "date", "tmax_anom"]]
    cmpc = da.target("cmp")
    t = da.load_analysis_table(["grid_id", "city_code", "p20_flag", cmpc, "fold_20km"] + da.FEATURES28)
    con = duckdb.connect(); con.execute("SET threads=8")
    con.register("era", era); con.register("lk", lk)
    thr = da.path_of("shared.thresholds_q2").as_posix()
    daily = (da.path_of("registry.native_daily_dir") / "area_weighted_native_daily_*.parquet").as_posix()
    lookup = da.path_of("shared.grid_lookup_native").as_posix()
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
    assert con.execute("SELECT count(*) FROM gd").fetchone()[0] == 58202 * len(dts)
    agg = con.execute("""SELECT g.city_code, g.cell_id, g.date, any_value(g.month) AS month, count(*) AS n, sum(valid) AS k
                         FROM gd g GROUP BY 1, 2, 3""").fetch_df().merge(era, on=["cell_id", "date"])
    import statsmodels.api as sm
    preds = []
    for c_, g in agg.groupby("city_code"):
        X = pd.get_dummies(g.month.astype(int), prefix="m", drop_first=True, dtype=float)
        X.insert(0, "tmax_anom", g.tmax_anom.values); X = sm.add_constant(X)
        fit = sm.GLM(np.c_[g.k, g.n - g.k], X, family=sm.families.Binomial()).fit()
        preds.append(g[["cell_id", "date"]].assign(city_code=c_, p_hat=fit.predict(X)))
    con.register("ph", pd.concat(preds, ignore_index=True))
    con.execute("CREATE TEMP TABLE v AS SELECT g.grid_id, g.hot, 1.0/p.p_hat AS w FROM gd g JOIN ph p USING(city_code, cell_id, date) WHERE g.valid = 1")
    s02 = da.read_table("s02.cmpfreq_ipw", ["grid_id", "cmpfreq_ipw"], table="s02_ipw").rename(columns={"cmpfreq_ipw": "s02_ipw"})
    rows = []
    for q in TRUNC:
        wq = con.execute(f"SELECT quantile_cont(w, {q}) FROM v").fetchone()[0]
        ipw = con.execute(f"""SELECT grid_id, sum(least(w, {wq}) * hot) / sum(least(w, {wq})) AS ipw,
                              sum((w > {wq})::INT) AS n_trunc, count(*) AS n FROM v GROUP BY 1""").fetch_df()
        d = t.merge(ipw, on="grid_id", how="left")
        d["ipw"] = d.ipw.where(d.p20_flag)
        p = d[d.p20_flag]
        if q == 0.99:
            m = p.merge(s02, on="grid_id")
            mx = float((m.ipw - m.s02_ipw).abs().max())
            assert mx < 1e-9, f"99th percentile does not reproduce S02 ({mx})"
        top = lambda s: set(s.index[s >= s.quantile(0.9)])
        pi = p.set_index("grid_id")
        jac = len(top(pi[cmpc]) & top(pi.ipw)) / len(top(pi[cmpc]) | top(pi.ipw))
        oof = da.block_cv(d.assign(_y=d.ipw), "_y", da.FEATURES28, "fold_20km")
        mm = da.metrics(oof.y, oof.pred)
        base = {"truncation_percentile": q * 100, "weight_cap": wq, "share_valid_griddays_truncated": float(ipw.n_trunc.sum() / ipw.n.sum())}
        for c_, g in list(p.groupby("city_code")) + [("GBA total", p)]:
            r = {**base, "city_code": c_, "n_grids": len(g), "mean_original_pct": 100 * g[cmpc].mean(), "mean_ipw_pct": 100 * g.ipw.mean(),
                 "diff_pp": 100 * (g.ipw.mean() - g[cmpc].mean()), "spearman_vs_original": float(spearmanr(g[cmpc], g.ipw).correlation)}
            if c_ == "GBA total":
                r.update({"top10_jaccard_vs_original": jac, "HGB20km_R2": mm["R2"], "HGB20km_MAE_pp": 100 * mm["MAE"]})
            rows.append(r)
        print(q, wq, rows[-1], flush=True)
    con.close()
    oof0 = da.block_cv(t, cmpc, da.FEATURES28, "fold_20km")
    out = pd.DataFrame(rows)
    out["HGB20km_R2_original"] = np.where(out.city_code == "GBA total", da.metrics(oof0.y, oof0.pred)["R2"], np.nan)
    out.to_csv(res / "tables" / "S03_E_ipw_truncation.csv", index=False, encoding="utf-8-sig")
    da.log_run("S03-E", Path(__file__).name, t0, time.time(), f"read_unrestricted reason: {REASON}; 99th reproduces S02",
               [str(da.path_of(k)) for k in ["s02.era5land_daily", "s02.era5land_grid_lookup", "s02.cmpfreq_ipw", "registry.native_daily_dir"]])


if __name__ == "__main__":
    main()
