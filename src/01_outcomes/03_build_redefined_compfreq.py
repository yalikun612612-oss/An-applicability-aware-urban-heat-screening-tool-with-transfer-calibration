from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sys as _s07_sys  # S07: helper modules live in src/00_common
from pathlib import Path as _S07Path  # S07
_s07_sys.path.insert(0, str(_S07Path(__file__).resolve().parents[1] / "00_common"))  # S07
from rescue_common import *


THRESHOLDS = RESULT_ROOT / "03_Q0_Q3_city_DOY_thresholds.parquet"
CITY_YEAR = RESULT_ROOT / "03_temporal_city_year_compfreq.parquet"
ANNUAL = RESULT_ROOT / "03_temporal_GBA_annual_summary.parquet"
POOLED = RESULT_ROOT / "03_spatial_pooled_2018_2022_compfreq.parquet"
SUPPORT = RESULT_ROOT / "03_spatial_support_thresholds.parquet"


def build_thresholds(con):
    if THRESHOLDS.exists():
        print("reuse thresholds", flush=True)
        return
    daily = (DAILY_ROOT / "area_weighted_native_daily_*.parquet").as_posix()
    lookup = (PRIOR_QC_ROOT / "grid_lookup.parquet").as_posix()
    output = THRESHOLDS.as_posix()
    query = f"""
    COPY (
      WITH base AS (
        SELECT d.day_of_year,d.Q0_day,d.Q0_night,d.Q1_day,d.Q1_night,
               d.Q2_day,d.Q2_night,d.Q3_day,d.Q3_night,l.city_code
        FROM read_parquet('{daily}') d JOIN read_parquet('{lookup}') l USING(grid_index)
        WHERE d.year BETWEEN 2003 AND 2012
      ), long AS (
        SELECT city_code,day_of_year,'Q0' specification,Q0_day day_lst,Q0_night night_lst FROM base
        UNION ALL SELECT city_code,day_of_year,'Q1',Q1_day,Q1_night FROM base
        UNION ALL SELECT city_code,day_of_year,'Q2',Q2_day,Q2_night FROM base
        UNION ALL SELECT city_code,day_of_year,'Q3',Q3_day,Q3_night FROM base
      ), targets AS (SELECT range AS target_doy FROM range(121,275))
      SELECT specification,city_code,target_doy::SMALLINT day_of_year,
        quantile_cont(day_lst,0.90) FILTER(WHERE day_lst IS NOT NULL) day_threshold_p90,
        quantile_cont(night_lst,0.90) FILTER(WHERE night_lst IS NOT NULL) night_threshold_p90,
        count(day_lst)::BIGINT baseline_day_observations,
        count(night_lst)::BIGINT baseline_night_observations,
        count(*) FILTER(WHERE day_lst IS NOT NULL AND night_lst IS NOT NULL)::BIGINT baseline_paired_observations
      FROM long JOIN targets ON long.day_of_year BETWEEN target_doy-15 AND target_doy+15
      GROUP BY specification,city_code,target_doy
      ORDER BY specification,city_code,target_doy
    ) TO '{output}' (FORMAT PARQUET,COMPRESSION ZSTD)
    """
    con.execute(query)


def build_outcomes(con):
    daily = (DAILY_ROOT / "area_weighted_native_daily_*.parquet").as_posix()
    lookup = (PRIOR_QC_ROOT / "grid_lookup.parquet").as_posix()
    thresholds = THRESHOLDS.as_posix()
    if not CITY_YEAR.exists():
        output = CITY_YEAR.as_posix()
        con.execute(f"""
        COPY (
          WITH base AS (
            SELECT d.grid_index,d.date,d.year,d.day_of_year,l.grid_id,l.city_code,
                   d.Q0_day,d.Q0_night,d.Q1_day,d.Q1_night,d.Q2_day,d.Q2_night,d.Q3_day,d.Q3_night
            FROM read_parquet('{daily}') d JOIN read_parquet('{lookup}') l USING(grid_index)
            WHERE d.year BETWEEN 2013 AND 2024 AND month(d.date) BETWEEN 5 AND 9
          ), long AS (
            SELECT grid_id,city_code,date,year,day_of_year,'Q0' specification,Q0_day day_lst,Q0_night night_lst FROM base
            UNION ALL SELECT grid_id,city_code,date,year,day_of_year,'Q1',Q1_day,Q1_night FROM base
            UNION ALL SELECT grid_id,city_code,date,year,day_of_year,'Q2',Q2_day,Q2_night FROM base
            UNION ALL SELECT grid_id,city_code,date,year,day_of_year,'Q3',Q3_day,Q3_night FROM base
          ), counted AS (
            SELECT x.city_code,x.year,x.specification,
              count(x.day_lst)::BIGINT valid_day_grid_observations,
              count(x.night_lst)::BIGINT valid_night_grid_observations,
              count(*) FILTER(WHERE x.day_lst IS NOT NULL AND x.night_lst IS NOT NULL)::BIGINT valid_paired_grid_observations,
              count(*) FILTER(WHERE x.day_lst>t.day_threshold_p90 AND x.night_lst>t.night_threshold_p90)::BIGINT compound_hot_grid_observations
            FROM long x JOIN read_parquet('{thresholds}') t
              ON x.specification=t.specification AND x.city_code=t.city_code AND x.day_of_year=t.day_of_year
            GROUP BY x.city_code,x.year,x.specification
          ), complete AS (
            SELECT l.city_code,y.yr,s.specification
            FROM (SELECT DISTINCT city_code FROM read_parquet('{lookup}')) l
            CROSS JOIN range(2013,2025) y(yr)
            CROSS JOIN (VALUES ('Q0'),('Q1'),('Q2'),('Q3')) s(specification)
          )
          SELECT c.city_code,c.yr::SMALLINT AS "year",c.specification,
            coalesce(n.valid_day_grid_observations,0)::BIGINT valid_day_grid_observations,
            coalesce(n.valid_night_grid_observations,0)::BIGINT valid_night_grid_observations,
            coalesce(n.valid_paired_grid_observations,0)::BIGINT valid_paired_grid_observations,
            coalesce(n.compound_hot_grid_observations,0)::BIGINT compound_hot_grid_observations,
            CASE WHEN coalesce(n.valid_paired_grid_observations,0)>0
              THEN n.compound_hot_grid_observations::DOUBLE/n.valid_paired_grid_observations ELSE NULL END compound_frequency
          FROM complete c LEFT JOIN counted n
            ON c.city_code=n.city_code AND c.yr=n.year AND c.specification=n.specification
          ORDER BY c.specification,c.city_code,c.yr
        ) TO '{output}' (FORMAT PARQUET,COMPRESSION ZSTD)
        """)
    if not POOLED.exists():
        output = POOLED.as_posix()
        con.execute(f"""
        COPY (
          WITH base AS (
            SELECT d.grid_index,d.date,d.year,d.day_of_year,l.grid_id,l.city_code,
                   d.Q0_day,d.Q0_night,d.Q1_day,d.Q1_night,d.Q2_day,d.Q2_night,d.Q3_day,d.Q3_night
            FROM read_parquet('{daily}') d JOIN read_parquet('{lookup}') l USING(grid_index)
            WHERE d.year BETWEEN 2018 AND 2022 AND month(d.date) BETWEEN 5 AND 9
          ), long AS (
            SELECT grid_id,city_code,date,day_of_year,'Q0' specification,Q0_day day_lst,Q0_night night_lst FROM base
            UNION ALL SELECT grid_id,city_code,date,day_of_year,'Q1',Q1_day,Q1_night FROM base
            UNION ALL SELECT grid_id,city_code,date,day_of_year,'Q2',Q2_day,Q2_night FROM base
            UNION ALL SELECT grid_id,city_code,date,day_of_year,'Q3',Q3_day,Q3_night FROM base
          ), counted AS (
            SELECT x.grid_id,x.city_code,x.specification,
              count(x.day_lst)::INTEGER valid_day_observations,
              count(x.night_lst)::INTEGER valid_night_observations,
              count(*) FILTER(WHERE x.day_lst IS NOT NULL AND x.night_lst IS NOT NULL)::INTEGER valid_paired_observations,
              count(*) FILTER(WHERE x.day_lst>t.day_threshold_p90 AND x.night_lst>t.night_threshold_p90)::INTEGER compound_hot_observations
            FROM long x JOIN read_parquet('{thresholds}') t
              ON x.specification=t.specification AND x.city_code=t.city_code AND x.day_of_year=t.day_of_year
            GROUP BY x.grid_id,x.city_code,x.specification
          ), complete AS (
            SELECT l.grid_id,l.city_code,s.specification
            FROM read_parquet('{lookup}') l CROSS JOIN (VALUES ('Q0'),('Q1'),('Q2'),('Q3')) s(specification)
          )
          SELECT c.grid_id,c.city_code,c.specification,
            coalesce(n.valid_day_observations,0)::INTEGER valid_day_observations,
            coalesce(n.valid_night_observations,0)::INTEGER valid_night_observations,
            coalesce(n.valid_paired_observations,0)::INTEGER valid_paired_observations,
            coalesce(n.compound_hot_observations,0)::INTEGER compound_hot_observations,
            CASE WHEN coalesce(n.valid_paired_observations,0)>0
              THEN n.compound_hot_observations::DOUBLE/n.valid_paired_observations ELSE NULL END compound_frequency
          FROM complete c LEFT JOIN counted n
            ON c.grid_id=n.grid_id AND c.city_code=n.city_code AND c.specification=n.specification
          ORDER BY c.specification,c.grid_id
        ) TO '{output}' (FORMAT PARQUET,COMPRESSION ZSTD)
        """)


def jaccard_top(a, b, fraction=.10):
    na=max(1,int(np.ceil(len(a)*fraction))); nb=max(1,int(np.ceil(len(b)*fraction)))
    sa=set(a.nlargest(na).index); sb=set(b.nlargest(nb).index)
    return len(sa&sb)/len(sa|sb) if sa|sb else np.nan


def summarize():
    threshold = pd.read_parquet(THRESHOLDS)
    threshold_summary = threshold.groupby("specification",as_index=False).agg(
        city_DOY_thresholds=("day_of_year","size"),cities=("city_code","nunique"),
        insufficient_day=("day_threshold_p90",lambda x:x.isna().sum()),
        insufficient_night=("night_threshold_p90",lambda x:x.isna().sum()),
        median_day_sample=("baseline_day_observations","median"),
        p5_day_sample=("baseline_day_observations",lambda x:x.quantile(.05)),
        p95_day_sample=("baseline_day_observations",lambda x:x.quantile(.95)),
        median_night_sample=("baseline_night_observations","median"),
        p5_night_sample=("baseline_night_observations",lambda x:x.quantile(.05)),
        p95_night_sample=("baseline_night_observations",lambda x:x.quantile(.95)),
    )
    threshold_summary.to_parquet(RESULT_ROOT/"03_threshold_support_summary.parquet",index=False)

    city_year=pd.read_parquet(CITY_YEAR)
    annual=city_year.groupby(["specification","year"],as_index=False).agg(
        GBA_city_mean_frequency=("compound_frequency","mean"),
        GBA_city_median_frequency=("compound_frequency","median"),
        city_p25_frequency=("compound_frequency",lambda x:x.quantile(.25)),
        city_p75_frequency=("compound_frequency",lambda x:x.quantile(.75)),
        cities_estimable=("compound_frequency","count"),
        valid_paired_grid_observations=("valid_paired_grid_observations","sum"),
        compound_hot_grid_observations=("compound_hot_grid_observations","sum"),
    )
    annual.to_parquet(ANNUAL,index=False)
    q2=annual[annual.specification=="Q2"].set_index("year").GBA_city_mean_frequency
    temporal_rows=[]
    for spec,g in annual.groupby("specification"):
        values=g.set_index("year").GBA_city_mean_frequency
        pair=pd.concat([q2.rename("Q2"),values.rename("value")],axis=1).dropna()
        temporal_rows.append({
            "specification":spec,"annual_spearman_vs_Q2":pair.Q2.corr(pair.value,method="spearman"),
            "year_of_maximum":int(values.idxmax()),"value_2022":float(values.get(2022,np.nan)),
            "rank_2022":float(values.rank(ascending=False).get(2022,np.nan)),
            "value_2024":float(values.get(2024,np.nan)),"rank_2024":float(values.rank(ascending=False).get(2024,np.nan)),
        })
    pd.DataFrame(temporal_rows).to_parquet(RESULT_ROOT/"03_temporal_comparison_metrics.parquet",index=False)

    pooled=pd.read_parquet(POOLED)
    support_rows=[]; city_rows=[]; retained_frames=[]
    for spec in SPECS:
        base=pooled[pooled.specification==spec].copy()
        for label,minimum in SUPPORTS.items():
            retained=base.valid_paired_observations>=minimum
            values=base.loc[retained,"valid_paired_observations"]
            events=base.loc[retained,"compound_hot_observations"]
            support_rows.append({
                "specification":spec,"support_rule":label,"minimum_pairs":minimum,
                "retained_grids":int(retained.sum()),"retained_share_percent":100*retained.mean(),
                "cities_retained":int(base.loc[retained,"city_code"].nunique()),
                "median_pairs":values.median(),"p25_pairs":values.quantile(.25),"p75_pairs":values.quantile(.75),
                "p10_pairs":values.quantile(.10),"p90_pairs":values.quantile(.90),
                "median_compound_events":events.median(),"p90_compound_events":events.quantile(.90),
                "zero_event_share_percent":100*(events==0).mean() if len(events) else np.nan,
            })
            for city,cg in base.groupby("city_code"):
                keep=cg.valid_paired_observations>=minimum
                city_rows.append({"specification":spec,"support_rule":label,"city_code":city,
                                  "retained_grids":int(keep.sum()),"total_grids":len(cg),
                                  "retained_share_percent":100*keep.mean()})
            frame=base.loc[retained].copy(); frame["support_rule"]=label
            retained_frames.append(frame)
    support=pd.DataFrame(support_rows); support.to_parquet(SUPPORT,index=False)
    pd.DataFrame(city_rows).to_parquet(RESULT_ROOT/"03_spatial_support_by_city.parquet",index=False)
    pd.concat(retained_frames,ignore_index=True).to_parquet(RESULT_ROOT/"03_spatial_candidate_surfaces.parquet",index=False)

    q2_surfaces={label:pooled[(pooled.specification=="Q2")&(pooled.valid_paired_observations>=minimum)].set_index("grid_id").compound_frequency for label,minimum in SUPPORTS.items()}
    stability=[]
    for left,right in [("P20","P10"),("P20","P30"),("P10","P30")]:
        pair=pd.concat([q2_surfaces[left].rename("left"),q2_surfaces[right].rename("right")],axis=1).dropna()
        stability.append({"left":left,"right":right,"common_grids":len(pair),
                          "spatial_spearman_common":pair.left.corr(pair.right,method="spearman"),
                          "top_10_jaccard_full_sets":jaccard_top(q2_surfaces[left],q2_surfaces[right])})
    pd.DataFrame(stability).to_parquet(RESULT_ROOT/"03_Q2_support_stability.parquet",index=False)

    q2p20=pooled[(pooled.specification=="Q2")&(pooled.valid_paired_observations>=20)].copy()
    q2p20["binomial_standard_error"]=np.sqrt(q2p20.compound_frequency*(1-q2p20.compound_frequency)/q2p20.valid_paired_observations)
    q2p20.to_parquet(RESULT_ROOT/"03_Q2_P20_primary_surface.parquet",index=False)
    rho,p=spearmanr(q2p20.compound_frequency,q2p20.valid_paired_observations)
    static_cols=["grid_id","precipitation_sum_mm_mean_2018_2022","relative_humidity_mean_mean_2018_2022","elevation_mean","blue_green_share","nightlight_average_mean_mean_2018_2022","built_cover_share"]
    static=pd.read_parquet(MODEL_DATA,columns=static_cols)
    diagnostic=q2p20.merge(static,on="grid_id",validate="one_to_one")
    correlations=[{"variable":"valid paired observations","spearman_rho":rho,"p_value":p,"n":len(q2p20),"outcome":"compound frequency"}]
    for column in static_cols[1:]:
        z=diagnostic[["valid_paired_observations",column]].dropna()
        corr,pvalue=spearmanr(z.valid_paired_observations,z[column])
        correlations.append({"variable":column,"spearman_rho":corr,"p_value":pvalue,"n":len(z),"outcome":"pair count"})
    pd.DataFrame(correlations).to_parquet(RESULT_ROOT/"03_observation_process_correlations.parquet",index=False)
    diagnostic.to_parquet(RESULT_ROOT/"03_Q2_P20_precision_diagnostics.parquet",index=False)

    with pd.ExcelWriter(RESULT_ROOT/"03_CompFreq_Redefinition_Core_Results.xlsx") as writer:
        threshold_summary.to_excel(writer,sheet_name="Threshold support",index=False)
        city_year.to_excel(writer,sheet_name="City-year temporal",index=False)
        annual.to_excel(writer,sheet_name="GBA annual",index=False)
        support.to_excel(writer,sheet_name="Pooled support",index=False)
        pd.read_parquet(RESULT_ROOT/"03_Q2_support_stability.parquet").to_excel(writer,sheet_name="Q2 stability",index=False)
        pd.DataFrame(correlations).to_excel(writer,sheet_name="Observation process",index=False)
    print(threshold_summary.to_string(index=False)); print(support.to_string(index=False)); print(pd.DataFrame(stability).to_string(index=False))


def main():
    ensure_dirs()
    temp=RESULT_ROOT/"duckdb_temp"; temp.mkdir(exist_ok=True)
    con=duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='16GB'"); con.execute("SET preserve_insertion_order=false"); con.execute(f"SET temp_directory='{temp.as_posix()}'")
    build_thresholds(con); build_outcomes(con); con.close(); summarize()


if __name__=="__main__":
    main()
