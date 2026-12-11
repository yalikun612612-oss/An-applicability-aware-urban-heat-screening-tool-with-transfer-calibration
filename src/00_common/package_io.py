from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PACKAGE_ROOT / "0_Raw_Data"
ANALYSIS_RESULTS_ROOT = PACKAGE_ROOT / "3_Anaylysis_Results"
REPORT_ROOT = PACKAGE_ROOT / "4_Results_Report"
PUBLISHABLE_ROOT = PACKAGE_ROOT / "5_Publishable_Results"


def _sql_list(paths: list[Path]) -> str:
    escaped = [str(p).replace("\\", "/").replace("'", "''") for p in paths]
    return "[" + ",".join(f"'{p}'" for p in escaped) + "]"


def raw_group_files(group: str) -> list[Path]:
    folder = RAW_ROOT / group
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found for raw group: {folder}")
    return files


def read_raw_group(
    group: str,
    city: str | None = None,
    year: int | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    files = raw_group_files(group)
    if city:
        city_lower = city.lower()
        city_files = [p for p in files if city_lower in p.stem.lower()]
        if city_files:
            files = city_files
    select_expr = "*" if columns is None else ", ".join(f'"{c}"' for c in columns)
    conditions = []
    if city:
        city_lower = city.lower().replace("'", "''")
        conditions.append(
            "("
            f"lower(coalesce(try_cast(source_city AS VARCHAR), '')) = '{city_lower}' OR "
            f"lower(coalesce(try_cast(city_code_from_file AS VARCHAR), '')) = '{city_lower}' OR "
            f"lower(coalesce(try_cast(city_code AS VARCHAR), '')) = '{city_lower}' OR "
            f"lower(coalesce(try_cast(city_name AS VARCHAR), '')) = '{city_lower}'"
            ")"
        )
    if year is not None:
        conditions.append(f"try_cast(source_year AS INTEGER) = {int(year)}")
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    query = f"SELECT {select_expr} FROM read_parquet({_sql_list(files)}, union_by_name=true){where}"
    con = duckdb.connect()
    try:
        return con.execute(query).fetch_df()
    finally:
        con.close()


def read_analysis_result(filename: str) -> pd.DataFrame:
    matches = sorted(ANALYSIS_RESULTS_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Analysis result not found under 3_Anaylysis_Results: {filename}")
    return pd.read_parquet(matches[0])

