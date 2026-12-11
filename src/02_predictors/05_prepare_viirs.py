from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # S07: V1 00_utils modules in src/00_common
from data_helpers import linear_slope, write_table
from io_helpers import append_audit_trail, logged_stage, write_markdown
from package_io import read_raw_group
from paths import project_path
from quality_rules import EXPECTED_GRID_COUNTS, MECHANISM_YEARS


def main() -> None:
    with logged_stage("static_merge", "05_prepare_viirs.py"):
        import pandas as pd

        df = read_raw_group("VIIRS_Nightlight")
        if "city_code" not in df.columns:
            df["city_code"] = df["city_code_from_file"]
        if "year" not in df.columns:
            raise ValueError("VIIRS table must contain a year column.")
        numeric_cols = [c for c in df.columns if c not in {"grid_id", "city_name", "city_code", "year"} and pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            raise ValueError("No numeric VIIRS variables found.")
        mean = df[df["year"].isin(MECHANISM_YEARS)].groupby(["grid_id", "city_name", "city_code"], as_index=False)[numeric_cols].mean()
        mean = mean.rename(columns={c: f"{c}_mean_2018_2022" for c in numeric_cols})
        trend_rows = []
        for (grid_id, city_code), g in df.groupby(["grid_id", "city_code"]):
            row = {"grid_id": grid_id, "city_code": city_code}
            for c in numeric_cols:
                row[f"{c}_slope_2013_2024"] = linear_slope(g["year"], g[c])
            trend_rows.append(row)
        trend = pd.DataFrame(trend_rows)
        out = mean.merge(trend, on=["grid_id", "city_code"], how="left")
        out_path = write_table(out, project_path("data", "intermediate", "static_prepared", "viirs_2018_2022_grid.parquet"))
        write_table(df, project_path("data", "intermediate", "static_prepared", "viirs_2013_2024_long_grid.parquet"))
        write_markdown(
            project_path("outputs", "reports", "11_viirs_prepare_report.md"),
            "VIIRS Nighttime Light Proxy Report",
            [
                ("任务对应", "对应 static_merge 阶段：整理 VIIRS 夜光作为人类活动/潜在人为热代理变量。"),
                ("红线说明", "VIIRS 只能表述为 human activity / anthropogenic heat proxy，不能解释为直接人为热通量观测。"),
                ("方法", "生成 2018-2022 机制窗口均值，并估计 2013-2024 网格级线性趋势供描述性和稳健性分析。"),
                ("输出规模", f"机制窗口表：{len(out):,} 条；长表：{len(df):,} 条。"),
            ],
        )
        append_audit_trail("static_merge", "整理 VIIRS 夜光代理变量", ["0_Raw_Data/VIIRS_Nightlight/VIIRS_Nightlight_all.parquet"], "读取整理后的单一 Parquet，计算 2018-2022 均值和 2013-2024 趋势。", "VIIRS 整理完成。", [str(out_path)])


if __name__ == "__main__":
    main()
