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
    with logged_stage("static_merge", "01_prepare_worldcover.py"):
        import pandas as pd

        df = read_raw_group("WorldCover_2021")
        if "city_code" not in df.columns:
            df["city_code"] = df["city_code_from_file"]
        out = write_table(df, project_path("data", "intermediate", "static_prepared", "worldcover_2021_grid.parquet"))
        write_markdown(
            project_path("outputs", "reports", "07_worldcover_prepare_report.md"),
            "WorldCover Static Variable Report",
            [
                ("任务对应", "对应 static_merge 阶段：整理 ESA WorldCover 2021 绿色、蓝色、建成覆盖比例。"),
                ("方法", "合并 11 城 WorldCover 网格级 CSV，保留 tree/share、water_share、vegetation_share、blue_green_share、built_cover_share 等比例变量。"),
                ("输出规模", f"记录数：{len(df):,}；字段数：{len(df.columns)}。"),
            ],
        )
        append_audit_trail("static_merge", "整理 WorldCover 静态变量", ["0_Raw_Data/WorldCover_2021/WorldCover_2021_all.parquet"], "读取整理后的单一 Parquet，生成网格级 2021 静态表。", f"{len(df):,} 条记录。", [str(out)])


if __name__ == "__main__":
    main()
