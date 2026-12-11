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
    with logged_stage("static_merge", "07_prepare_dem.py"):
        import pandas as pd

        df = read_raw_group("DEM_Topography")
        if "city_code" not in df.columns:
            df["city_code"] = df["city_code_from_file"]
        out = write_table(df, project_path("data", "intermediate", "static_prepared", "dem_grid.parquet"))
        write_markdown(
            project_path("outputs", "reports", "13_dem_prepare_report.md"),
            "DEM Topographic Control Report",
            [("任务对应", "对应 static_merge 阶段：整理 DEM/地形控制变量。"), ("输出规模", f"记录数：{len(df):,}；字段数：{len(df.columns)}。")],
        )
        append_audit_trail("static_merge", "整理 DEM 地形变量", ["0_Raw_Data/DEM_Topography/DEM_Topography_all.parquet"], "读取整理后的单一 Parquet，生成网格级地形控制表。", f"{len(df):,} 条记录。", [str(out)])


if __name__ == "__main__":
    main()
