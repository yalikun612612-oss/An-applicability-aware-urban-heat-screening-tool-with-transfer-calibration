"""S01-E0 (D-11): rebuild DayHeat/NightHeat with Q2-screened native daily LST, same definition as the current version.

Definition (identical to 03_compound_heat/05_rebuild_day_night_anomalies.py, only the LST source changes):
  reference  = per city x date, median Q2 LST of grids with WorldCover 2021 built_cover_share >= 0.10
  anomaly    = grid Q2 LST - reference
  aggregate  = grid-year mean (May-Sep), then equal-weight mean over 2018-2022
Pre-set extra rule: a city-date (separately for day and night) is dropped when its number of Q2-valid built grids
  < min(30, 50% of the city's built grids); all records of that city on that date are then discarded.
Outputs: data/S01_dayheat_nightheat_q2.parquet; tables S01_E0_*.csv; figures S01_E0_q2_vs_current.png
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


def rebuild(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    con.execute("SET threads=8")
    built = t[["grid_id", "city_code"]].assign(built=(t.built_cover_share >= 0.10))
    nbuilt = built.groupby("city_code").built.sum().rename("n_built").reset_index()
    nbuilt["min_required"] = np.minimum(30, 0.5 * nbuilt.n_built)
    con.register("built", built)
    con.register("nbuilt", nbuilt)
    daily = (da.path_of("registry.native_daily_dir") / "area_weighted_native_daily_*.parquet").as_posix()
    lookup = da.path_of("shared.grid_lookup_native").as_posix()
    con.execute(f"""
      CREATE TEMP TABLE base AS
      SELECT l.grid_id, l.city_code, d.date, d.year, d.Q2_day AS day_lst, d.Q2_night AS night_lst, b.built
      FROM read_parquet('{daily}') d JOIN read_parquet('{lookup}') l USING(grid_index) JOIN built b USING(grid_id, city_code)
      WHERE d.year BETWEEN 2018 AND 2022 AND month(d.date) BETWEEN 5 AND 9""")
    parts, drops = [], []
    for period in ["day", "night"]:
        col = f"{period}_lst"
        con.execute(f"""
          CREATE OR REPLACE TEMP TABLE ref_{period} AS
          SELECT b.city_code, b.date, count({col}) FILTER (WHERE built) AS n_built_valid,
                 median({col}) FILTER (WHERE built) AS ref
          FROM base b GROUP BY b.city_code, b.date""")
        dr = con.execute(f"""
          SELECT r.city_code, n.n_built, n.min_required,
                 count(*) AS city_dates,
                 count(*) FILTER (WHERE r.n_built_valid >= 1) AS dates_with_any_built_obs,
                 count(*) FILTER (WHERE r.n_built_valid >= 1 AND r.n_built_valid < n.min_required) AS dates_dropped_by_rule
          FROM ref_{period} r JOIN nbuilt n USING(city_code) GROUP BY r.city_code, n.n_built, n.min_required""").fetch_df()
        dr["period"] = period
        drops.append(dr)
        g = con.execute(f"""
          WITH ok AS (SELECT r.city_code, r.date, r.ref FROM ref_{period} r JOIN nbuilt n USING(city_code)
                      WHERE r.n_built_valid >= n.min_required AND r.n_built_valid > 0),
          gd AS (SELECT b.grid_id, b.year, b.{col} - ok.ref AS anom FROM base b JOIN ok USING(city_code, date) WHERE b.{col} IS NOT NULL),
          gy AS (SELECT grid_id, year, avg(anom) a, count(*) n FROM gd GROUP BY grid_id, year)
          SELECT grid_id, avg(a) AS {period}heat_q2_c, count(*) AS valid_years_{period}, sum(n) AS valid_days_{period}
          FROM gy GROUP BY grid_id""").fetch_df()
        parts.append(g)
    con.close()
    out = t[["grid_id", "city_code"]].merge(parts[0], on="grid_id", how="left").merge(parts[1], on="grid_id", how="left")
    for c in ["valid_years_day", "valid_days_day", "valid_years_night", "valid_days_night"]:
        out[c] = out[c].fillna(0).astype(int)
    return out, pd.concat(drops, ignore_index=True)


def main():
    t0 = time.time()
    res = da.results_dir()
    t = da.load_analysis_table()
    q2, drops = rebuild(t)
    q2.to_parquet(res / "data" / "S01_dayheat_nightheat_q2.parquet", index=False)
    drops.to_csv(res / "tables" / "S01_E0_dropped_city_dates.csv", index=False, encoding="utf-8-sig")

    m = t.merge(q2, on=["grid_id", "city_code"])
    rows, dist = [], []
    for lab, cur, new, nd in [("DayHeat", "dayheat_c", "dayheat_q2_c", "valid_days_day"),
                              ("NightHeat", "nightheat_c", "nightheat_q2_c", "valid_days_night")]:
        v = m[cur].notna() & m[new].notna()
        d = m.loc[v, new] - m.loc[v, cur]
        rows.append({"outcome": lab, "n_current": int(m[cur].notna().sum()), "n_q2": int(m[new].notna().sum()), "n_both": int(v.sum()),
                     "spearman": float(spearmanr(m.loc[v, cur], m.loc[v, new]).correlation),
                     "pearson": float(np.corrcoef(m.loc[v, cur], m.loc[v, new])[0, 1]),
                     "mean_diff_q2_minus_current": float(d.mean()), "diff_p05": float(d.quantile(.05)), "diff_p95": float(d.quantile(.95)),
                     "sd_current": float(m.loc[v, cur].std()), "sd_q2": float(m.loc[v, new].std())})
        q = m.loc[m[new].notna(), nd]
        dist.append({"outcome": lab, "min": int(q.min()), "p05": float(q.quantile(.05)), "p25": float(q.quantile(.25)),
                     "median": float(q.median()), "p75": float(q.quantile(.75)), "p95": float(q.quantile(.95)), "max": int(q.max()),
                     "n_grids_lt_20_days": int((q < 20).sum())})
    comp = pd.DataFrame(rows)
    pd.DataFrame(dist).to_csv(res / "tables" / "S01_E0_valid_days_distribution.csv", index=False, encoding="utf-8-sig")

    # 20 km block CV, HGB, 28 predictors, both versions
    perf = []
    for lab, cur, new in [("DayHeat", "dayheat_c", "dayheat_q2_c"), ("NightHeat", "nightheat_c", "nightheat_q2_c")]:
        for version, col in [("current", cur), ("Q2", new)]:
            oof = da.block_cv(m, col, da.FEATURES28, "fold_20km")
            perf.append({"outcome": lab, "version": version, **da.metrics(oof.y, oof.pred)})
    perf = pd.DataFrame(perf)
    perf.to_csv(res / "tables" / "S01_E0_block_cv_performance.csv", index=False, encoding="utf-8-sig")
    dr2 = perf.pivot(index="outcome", columns="version", values="R2")
    comp["R2_current"] = comp.outcome.map(dr2["current"])
    comp["R2_q2"] = comp.outcome.map(dr2["Q2"])
    comp["abs_R2_diff"] = (comp.R2_q2 - comp.R2_current).abs()
    comp["rule_spearman_ge_0.95"] = comp.spearman >= 0.95
    comp["rule_R2_diff_lt_0.03"] = comp.abs_R2_diff < 0.03
    comp["D11_keep_current"] = comp["rule_spearman_ge_0.95"] & comp["rule_R2_diff_lt_0.03"]
    comp.to_csv(res / "tables" / "S01_E0_q2_vs_current.csv", index=False, encoding="utf-8-sig")
    print(comp.T.to_string()); print(perf.to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    for a, (lab, cur, new) in zip(ax, [("DayHeat", "dayheat_c", "dayheat_q2_c"), ("NightHeat", "nightheat_c", "nightheat_q2_c")]):
        v = m[cur].notna() & m[new].notna()
        a.hexbin(m.loc[v, cur], m.loc[v, new], gridsize=80, bins="log", cmap="viridis", mincnt=1)
        lo, hi = np.nanpercentile(np.r_[m.loc[v, cur], m.loc[v, new]], [0.1, 99.9])
        a.plot([lo, hi], [lo, hi], color="grey", lw=0.8)
        r = comp[comp.outcome == lab].iloc[0]
        a.set_title(f"{lab}: Spearman {r.spearman:.3f}")
        a.set_xlabel("current (no QA-bit screen), °C"); a.set_ylabel("Q2 rebuild, °C")
    fig.tight_layout()
    fig.savefig(res / "figures" / "S01_E0_q2_vs_current.png", dpi=200)
    da.log_run("S01-E0", Path(__file__).name, t0, time.time(),
               f"D11 keep current: {comp.D11_keep_current.to_dict()}", [str(da.path_of('registry.native_daily_dir'))])


if __name__ == "__main__":
    main()
