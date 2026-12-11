"""S06L common helpers: paths, provenance-tracked number registry, formatting, writers.

S06L task book (2026-12-07): summarise / tabulate / plot only. No model is refitted and no validation, transfer or
annotation metric is recomputed. Every number that goes into a table or figure passes through Registry.v(), which
records value, unit, meaning, source file, source column/row, source SHA-256, type (原值 / 汇总 / 四舍五入) and the
table/figure it is used in.
"""
from __future__ import annotations

import csv
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "00_common"))  # S07 repo layout
PATHS = yaml.safe_load((CODE.parent / "config" / "paths.yaml").read_text(encoding="utf-8"))  # S07
ROOT = Path(PATHS["rebuild_root"])
PROJECT = Path(PATHS["project_root"])
OUT = ROOT / PATHS["outputs"]["s06l_results"]
TAB, FIG, DAT, LOG = (OUT / d for d in ("tables", "figures", "data", "logs"))
RUN_LOG = ROOT / PATHS["outputs"]["s06l_log"]
SEED = int(PATHS["seed"])

S01 = ROOT / "03_Results/S01_foundation_scoping"
S02 = ROOT / "03_Results/S02_foundation_update"
S03 = ROOT / "03_Results/S03_transfer_screening"
S04R = ROOT / "03_Results/S04R_annotation_v2"
STEP1 = Path(PATHS["registry"]["r1_results_dir"])  # Step1 Part A/B (read-only; see S06L report, 偏离)

CITY_ORDER = ["dongguan", "foshan", "guangzhou", "hongkong", "huizhou", "jiangmen", "macau", "shenzhen",
              "zhaoqing", "zhongshan", "zhuhai"]
CITY_EN = {"dongguan": "Dongguan", "foshan": "Foshan", "guangzhou": "Guangzhou", "hongkong": "Hong Kong",
           "huizhou": "Huizhou", "jiangmen": "Jiangmen", "macau": "Macao", "shenzhen": "Shenzhen",
           "zhaoqing": "Zhaoqing", "zhongshan": "Zhongshan", "zhuhai": "Zhuhai", "GBA total": "GBA total"}

_SHA: dict[Path, str] = {}


def sha256(path: Path) -> str:
    path = Path(path)
    if path not in _SHA:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _SHA[path] = h.hexdigest()
    return _SHA[path]


def rel(path: Path) -> str:
    path = Path(path).resolve()
    for base, tag in ((ROOT, ""), (PROJECT, "../")):
        try:
            return tag + path.relative_to(base).as_posix()
        except ValueError:
            pass
    return path.as_posix()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


# ----------------------------------------------------------------------------- registry
class Registry:
    """Collects one record per (number, use). Merged and numbered in s06l_4_finalize.py."""

    COLS = ["数值", "单位", "含义（一句话）", "来源文件", "来源中的列名或行", "来源文件 SHA-256",
            "类型（原值 / 汇总 / 四舍五入）", "对应表图"]

    def __init__(self, part: str):
        self.part = part
        self.rows: list[dict] = []

    def v(self, value, unit: str, meaning: str, src: Path, loc: str, target: str, typ: str = "原值"):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return value
        val = value.item() if isinstance(value, np.generic) else value
        self.rows.append({"数值": val, "单位": unit, "含义（一句话）": meaning, "来源文件": rel(src),
                          "来源中的列名或行": loc, "来源文件 SHA-256": sha256(src),
                          "类型（原值 / 汇总 / 四舍五入）": typ, "对应表图": target})
        return value

    def save(self) -> Path:
        p = DAT / f"S06L_registry_part_{self.part}.csv"
        pd.DataFrame(self.rows, columns=self.COLS).to_csv(p, index=False, encoding="utf-8-sig")
        return p


# ----------------------------------------------------------------------------- formatting (task book B)
def f_r2(x):      # R² 3 decimals
    return "" if pd.isna(x) else f"{x:.3f}"


def f_t(x):       # temperature 2 decimals
    return "" if pd.isna(x) else f"{x:.2f}"


def f_area(x):    # area 1 decimal, thousands separator
    return "" if pd.isna(x) else f"{x:,.1f}"


def f_pct(x):     # proportion -> percent, 1 decimal
    return "" if pd.isna(x) else f"{100 * x:.1f}%"


def f_pp(x):      # value already in percent / percentage points, 1 decimal (same rule as percentages)
    return "" if pd.isna(x) else f"{x:.1f}"


def f_n(x):       # count
    return "" if pd.isna(x) else f"{int(round(x)):,}"


def f_3(x):       # unitless index (ρ, r, Jaccard, κ): 3 decimals
    return "" if pd.isna(x) else f"{x:.3f}"


def to_md(df: pd.DataFrame, title: str, notes: list[str] | None = None) -> str:
    cols = list(df.columns)
    out = [f"# {title}", "", "| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(x, float) and np.isnan(x)) else str(x) for x in r) + " |")
    if notes:
        out += [""] + [f"- {n}" for n in notes]
    return "\n".join(out) + "\n"


def write_table(name: str, full: pd.DataFrame, md: pd.DataFrame, title: str, notes: list[str] | None = None):
    full.to_csv(TAB / f"S06L_{name}.csv", index=False, encoding="utf-8-sig")
    (TAB / f"S06L_{name}.md").write_text(to_md(md, title, notes), encoding="utf-8")


# ----------------------------------------------------------------------------- run log
def log_run(step: str, script: str, start: float, note: str = "", inputs: list[str] | None = None) -> None:
    new = not RUN_LOG.exists()
    with RUN_LOG.open("a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["step", "script", "start", "end", "seconds", "seed", "inputs", "note"])
        end = time.time()
        w.writerow([step, script, datetime.fromtimestamp(start).strftime("%Y-%m-%d %H:%M:%S"),
                    datetime.fromtimestamp(end).strftime("%Y-%m-%d %H:%M:%S"), round(end - start, 1), SEED,
                    "; ".join(inputs or []), note])
