from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from paths import project_path
from quality_rules import CITY_CODE, CODE_CITY


def city_code(value: str) -> str:
    value = str(value)
    if value in CITY_CODE:
        return CITY_CODE[value]
    return value.lower()


def city_name(value: str) -> str:
    value = str(value)
    return CODE_CITY.get(value.lower(), value)


def raw_exports_dir() -> Path:
    return project_path("data", "raw", "gee_exports")


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def find_first(patterns: Iterable[str]) -> Path:
    for pattern in patterns:
        matches = sorted(project_path("data").glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No file matched any pattern: {list(patterns)}")


def read_csv_safely(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    try:
        return pd.read_csv(path, usecols=columns)
    except ValueError:
        return pd.read_csv(path)


def write_table(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        try:
            df.to_parquet(path, index=index)
            return path
        except Exception:
            fallback = path.with_suffix(".csv")
            df.to_csv(fallback, index=index, encoding="utf-8-sig")
            return fallback
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df.to_excel(path, index=index)
    else:
        df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def read_many_tables(paths: Iterable[Path], columns: list[str] | None = None) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists():
            continue
        df = read_table(path)
        if columns is not None:
            keep = [c for c in columns if c in df.columns]
            df = df[keep]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def celsius_from_modis(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    q95 = x.quantile(0.95)
    if pd.isna(q95):
        return x
    if q95 > 1000:
        return x * 0.02 - 273.15
    if q95 > 150:
        return x - 273.15
    return x


def first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def parse_city_year(name: str, prefix: str) -> tuple[str, int] | None:
    m = re.match(rf"{re.escape(prefix)}_([a-z]+)_(\d{{4}})\.csv$", name, re.I)
    if not m:
        return None
    return m.group(1).lower(), int(m.group(2))


def to_markdown_table(df: pd.DataFrame, max_rows: int = 200) -> str:
    shown = df.head(max_rows)
    try:
        return shown.to_markdown(index=False)
    except Exception:
        return shown.to_csv(index=False)


def max_consecutive_true(values: pd.Series) -> int:
    arr = values.fillna(False).astype(bool).to_numpy()
    if arr.size == 0:
        return 0
    best = current = 0
    for flag in arr:
        if flag:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def linear_slope(year: pd.Series, value: pd.Series) -> float:
    x = pd.to_numeric(year, errors="coerce")
    y = pd.to_numeric(value, errors="coerce")
    mask = x.notna() & y.notna()
    if mask.sum() < 2:
        return np.nan
    return float(np.polyfit(x[mask], y[mask], 1)[0])
