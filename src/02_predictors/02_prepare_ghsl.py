from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: V1 00_utils modules in src/00_common
from data_helpers import write_table
from io_helpers import append_audit_trail, logged_stage, write_markdown
from package_io import read_raw_group
from paths import project_path
from quality_rules import EXPECTED_GRID_COUNTS


def main() -> None:
    with logged_stage("static_merge", "02_prepare_ghsl.py"):
        import pandas as pd

        multi = read_raw_group("GHSL_Built")
        if "city_code" not in multi.columns:
            multi["city_code"] = multi["city_code_from_file"]
        if "ghsl_year" not in multi.columns:
            multi["ghsl_year"] = multi["source_year"]
        main = multi[multi["ghsl_year"] == 2020].copy()
        out_main = write_table(main, project_path("data", "intermediate", "static_prepared", "ghsl_2020_grid.parquet"))
        out_multi = write_table(multi, project_path("data", "intermediate", "static_prepared", "ghsl_multiyear_grid.parquet"))
        write_markdown(
            project_path("outputs", "reports", "08_ghsl_prepare_report.md"),
            "GHSL Static Variable Report",
            [
                ("任务对应", "对应 static_merge 阶段：整理 GHSL 建成环境变量。"),
                ("方法", "2020 年作为机制窗口静态建成环境主变量；1975-2020 五年间隔数据作为城市扩张描述性背景。"),
                ("输出", f"2020 表 {len(main):,} 条；多年份表 {len(multi):,} 条。"),
            ],
        )
        append_audit_trail("static_merge", "整理 GHSL 建成环境变量", ["0_Raw_Data/GHSL_Built/GHSL_Built_all.parquet"], "读取整理后的单一 Parquet，生成 2020 主表和 1975-2020 多年份辅助表。", "GHSL 整理完成。", [str(out_main), str(out_multi)])


if __name__ == "__main__":
    main()
