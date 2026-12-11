from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: V1 00_utils modules in src/00_common
from data_helpers import read_table, to_markdown_table, write_table
from io_helpers import append_audit_trail, logged_stage, write_markdown
from model_helpers import feature_columns
from paths import project_path
from quality_rules import FORBIDDEN_HEAT_MODEL_FEATURES


def add_module(base, module, name, on):
    before = len(base)
    indicator = f"__merge_{name}"
    merged = base.merge(module, on=on, how="left", indicator=indicator, suffixes=("", f"_{name}"))
    rate = float((merged[indicator] == "both").mean())
    merged = merged.drop(columns=[indicator])
    if len(merged) != before:
        raise ValueError(f"Merge with {name} changed row count from {before} to {len(merged)}")
    return merged, {"module": name, "base_rows": before, "merge_rate": rate, "merge_keys": ",".join(on)}


def main() -> None:
    with logged_stage("final_tables", "08_merge_final_tables.py"):
        import pandas as pd

        heat = read_table(project_path("data", "final", "grid_mechanism_heat_2018_2022.parquet"))
        modules = {
            "worldcover": read_table(project_path("data", "intermediate", "static_prepared", "worldcover_2021_grid.parquet")),
            "ghsl": read_table(project_path("data", "intermediate", "static_prepared", "ghsl_2020_grid.parquet")),
            "lcz": read_table(project_path("data", "intermediate", "static_prepared", "lcz_grid.parquet")),
            "worldpop": read_table(project_path("data", "intermediate", "static_prepared", "worldpop_2020_age_trend_grid.parquet")),
            "viirs": read_table(project_path("data", "intermediate", "static_prepared", "viirs_2018_2022_grid.parquet")),
            "dem": read_table(project_path("data", "intermediate", "static_prepared", "dem_grid.parquet")),
        }
        era5 = read_table(project_path("data", "intermediate", "static_prepared", "era5_land_city_mean_2018_2022.parquet"))

        base = heat.copy()
        merge_rows = []
        for name, df in modules.items():
            keep = [c for c in df.columns if c not in {"city_name"} or c in {"city_name"}]
            df = df[keep].drop_duplicates(subset=["grid_id", "city_code"])
            base, row = add_module(base, df, name, ["grid_id", "city_code"])
            merge_rows.append(row)
        base, row = add_module(base, era5.drop_duplicates(subset=["city_code"]), "era5_land", ["city_code"])
        merge_rows.append(row)

        merge_rate = pd.DataFrame(merge_rows)
        write_table(merge_rate, project_path("outputs", "tables", "grid_merge_rate_by_module.xlsx"))
        low = merge_rate[merge_rate["merge_rate"] < 0.90]
        if not low.empty:
            write_markdown(
                project_path("outputs", "reports", "14_final_merge_failed_report.md"),
                "Final Merge Failed",
                [("阻塞项", to_markdown_table(low, 50))],
            )
            raise SystemExit("Merge rates below 90%. See outputs/reports/14_final_merge_failed_report.md")

        forbidden_present = sorted([c for c in base.columns if c in FORBIDDEN_HEAT_MODEL_FEATURES])
        heat_model_feature_candidates = feature_columns(base)
        redline_terms = ["population", "worldpop", "elderly", "children", "sensitive", "demand", "service", "mismatch", "age_total"]
        redline_feature_violations = [
            c for c in heat_model_feature_candidates
            if any(term in c.lower() for term in redline_terms)
            or c in {"year", "worldpop_year", "grid_area_m2_worldpop"}
        ]
        if redline_feature_violations:
            raise SystemExit(
                "Heat model feature red-line violation: "
                + ", ".join(redline_feature_violations)
            )
        base.attrs["heat_model_feature_candidates"] = heat_model_feature_candidates
        out_main = write_table(base, project_path("data", "final", "model_data_mechanism_2018_2022.parquet"))
        write_table(pd.DataFrame({"feature": heat_model_feature_candidates}), project_path("outputs", "tables", "heat_model_feature_candidates.xlsx"))
        write_table(base.head(5000), project_path("outputs", "tables", "model_data_preview_first_5000_rows.xlsx"))

        write_markdown(
            project_path("outputs", "reports", "14_final_model_table_report.md"),
            "Final Model Table Construction Report",
            [
                ("任务对应", "对应 final_tables 阶段：合并机制窗口热暴露目标变量、建成环境、绿蓝空间、LCZ、夜光代理、地形、背景气候和人口暴露变量。"),
                ("合并质量", to_markdown_table(merge_rate, 50)),
                ("红线执行", "人口/敏感人群/需求/服务错配变量不会进入热危害机制模型。它们保留在总表中，仅供暴露、需求、优先级和情景分析使用。"),
                ("机制模型候选特征", to_markdown_table(pd.DataFrame({"feature": heat_model_feature_candidates}), 300)),
                ("输出规模", f"最终机制建模总表：{len(base):,} 条记录，{len(base.columns)} 个字段。"),
                ("禁止项字段在总表中出现情况", "总表中存在这些字段但不进入热模型：" + ", ".join(forbidden_present) if forbidden_present else "未发现显式禁止字段名。"),
            ],
        )
        append_audit_trail(
            "final_tables",
            "构建最终机制模型和后续分析总表",
            ["grid_mechanism_heat_2018_2022", "WorldCover", "GHSL", "LCZ", "WorldPop", "VIIRS", "ERA5-Land", "DEM"],
            "按 grid_id-city_code 合并网格模块，ERA5 按 city_code 合并；检查每个模块 merge rate >=90%。",
            f"输出最终表 {len(base):,} 条；所有模块 merge rate 均通过。",
            [str(out_main), "outputs/reports/14_final_model_table_report.md", "outputs/tables/grid_merge_rate_by_module.xlsx"],
        )


if __name__ == "__main__":
    main()
