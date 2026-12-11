from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: V1 00_utils modules in src/00_common
from data_helpers import linear_slope, write_table
from io_helpers import append_audit_trail, logged_stage, write_markdown
from package_io import read_raw_group
from paths import project_path
from quality_rules import EXPECTED_GRID_COUNTS


def main() -> None:
    with logged_stage("static_merge", "04_prepare_worldpop.py"):
        import pandas as pd

        out_path = project_path("data", "intermediate", "static_prepared", "worldpop_2020_age_trend_grid.parquet")
        long_path = project_path("data", "intermediate", "static_prepared", "worldpop_total_2000_2020_grid.parquet")
        if out_path.exists() and long_path.exists():
            print("[static_merge] skip existing WorldPop prepared tables", flush=True)
            append_audit_trail(
                "static_merge",
                "整理 WorldPop 总人口、年龄结构和人口趋势",
                ["0_Raw_Data/WorldPop_Total/WorldPop_Total_all.parquet", "0_Raw_Data/WorldPop_AgeSex/WorldPop_AgeSex_all.parquet"],
                "检测到已存在整理输出，断点续跑跳过本步骤。",
                "WorldPop 整理表已存在。",
                [str(out_path), str(long_path)],
            )
            return

        total = read_raw_group("WorldPop_Total")
        age = read_raw_group("WorldPop_AgeSex")
        if "city_code" not in total.columns:
            total["city_code"] = total["city_code_from_file"]
        if "city_code" not in age.columns:
            if "city_code_from_file" in age.columns:
                age["city_code"] = age["city_code_from_file"]
            else:
                city_lookup = total[["city_name", "city_code"]].drop_duplicates()
                age = age.merge(city_lookup, on="city_name", how="left", validate="many_to_one")
                if age["city_code"].isna().any():
                    missing = sorted(age.loc[age["city_code"].isna(), "city_name"].dropna().unique())
                    raise ValueError(f"Cannot infer city_code for WorldPop age-sex rows: {missing}")
        if "year" not in total.columns:
            total["year"] = total["source_year"]
        if "year" not in age.columns:
            age["year"] = age["source_year"].fillna(2020)
        total = total.loc[:, ~total.columns.duplicated()].copy()
        age = age.loc[:, ~age.columns.duplicated()].copy()
        if "total_population" not in total.columns:
            raise ValueError(
                "Cannot identify WorldPop total population column. Expected `total_population` "
                "from code/gee/export_worldpop_grid.py."
            )
        total["total_population"] = pd.to_numeric(total["total_population"], errors="coerce")
        if total["total_population"].isna().all():
            raise ValueError("WorldPop total_population is entirely missing/non-numeric.")
        pop2020 = total[total["year"] == 2020].copy()
        trend_rows = []
        for (grid_id, city_code), g in total.groupby(["grid_id", "city_code"]):
            trend_rows.append(
                {
                    "grid_id": grid_id,
                    "city_code": city_code,
                    "population_slope_2000_2020": linear_slope(g["year"], g["total_population"]),
                }
            )
        trend = pd.DataFrame(trend_rows)
        age = age.drop(columns=["year", "worldpop_year", "grid_area_m2"], errors="ignore")
        out = pop2020.merge(age, on=["grid_id", "city_name", "city_code"], how="left", validate="one_to_one")
        out = out.merge(trend, on=["grid_id", "city_code"], how="left")
        out_path = write_table(out, out_path)
        write_table(total, long_path)
        write_markdown(
            project_path("outputs", "reports", "10_worldpop_prepare_report.md"),
            "WorldPop Exposure Variable Report",
            [
                ("任务对应", "对应 static_merge 与 cooling_service/scenarios 阶段：整理人口暴露和敏感人群需求变量。"),
                ("红线说明", "人口变量不得进入热危害机制模型特征；仅用于暴露、需求、服务错配和优先区识别。"),
                ("输出规模", f"2020 年人口年龄结构表：{len(out):,} 条；2000-2020 长表：{len(total):,} 条。"),
            ],
        )
        append_audit_trail("static_merge", "整理 WorldPop 总人口、年龄结构和人口趋势", ["0_Raw_Data/WorldPop_Total/WorldPop_Total_all.parquet", "0_Raw_Data/WorldPop_AgeSex/WorldPop_AgeSex_all.parquet"], "读取整理后的 Parquet，合并 2020 暴露表并估计 2000-2020 人口线性趋势。", "WorldPop 整理完成。", [str(out_path)])


if __name__ == "__main__":
    main()
