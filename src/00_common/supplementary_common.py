from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path


from repo_config import SUPPLEMENTARY_ROOT  # S07: from config/paths.yaml
SUPP_ROOT = SUPPLEMENTARY_ROOT  # S07


def find_main_project() -> Path:
    candidates = [
        SUPP_ROOT.parent if SUPP_ROOT.parent.name == "GBA_Compound_Heat_Risk" else None,
        SUPP_ROOT / "GBA_Compound_Heat_Risk",
        SUPP_ROOT.parent / "GBA_Compound_Heat_Risk",
        SUPP_ROOT.parent.parent / "GBA_Compound_Heat_Risk",
    ]
    for c in candidates:
        if c and (c / "code" / "run_all.py").exists():
            return c
    raise FileNotFoundError("Cannot locate main project GBA_Compound_Heat_Risk from Supplementary_Analysis.")


MAIN_PROJECT = find_main_project()


def supp_path(*parts: str) -> Path:
    return SUPP_ROOT.joinpath(*parts)


def main_path(*parts: str) -> Path:
    return MAIN_PROJECT.joinpath(*parts)


def ensure_dirs() -> None:
    for d in [
        "data/raw/gee_grid_exports",
        "data/raw/dynamic_world/v1/grid_year",
        "data/raw/sentinel2/grid_year",
        "data/raw/ghsl/R2023A",
        "data/raw/ecostress/C2",
        "data/raw/stations",
        "data/raw/interventions",
        "data/interim",
        "data/processed",
        "metadata",
        "outputs/tables",
        "outputs/figures",
        "outputs/maps",
        "outputs/reports",
        "outputs/logs",
    ]:
        supp_path(d).mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(block_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def append_run_log(stage: str, script: str, status: str, message: str = "", outputs: str = "", seconds: float | None = None) -> None:
    ensure_dirs()
    path = supp_path("outputs", "logs", "supplementary_run_log.csv")
    exists = path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "stage", "script", "status", "seconds", "message", "outputs"])
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                "stage": stage,
                "script": script,
                "status": status,
                "seconds": "" if seconds is None else f"{seconds:.2f}",
                "message": message,
                "outputs": outputs,
            }
        )


@contextmanager
def logged(stage: str, script: str):
    ensure_dirs()
    start = time.time()
    err = supp_path("outputs", "logs", f"{stage}_{Path(script).stem}_error.log")
    try:
        append_run_log(stage, script, "started")
        yield
        if err.exists():
            err.unlink()
        append_run_log(stage, script, "success", seconds=time.time() - start)
    except Exception as exc:
        try:
            err.parent.mkdir(parents=True, exist_ok=True)
            err.write_text(traceback.format_exc(), encoding="utf-8")
            outputs = str(err)
        except Exception:
            outputs = ""
        append_run_log(stage, script, "failed", message=str(exc), outputs=outputs, seconds=time.time() - start)
        raise


def write_md(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    for heading, body in sections:
        lines.extend([f"## {heading}", "", body.rstrip(), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def read_table(path: Path):
    import pandas as pd

    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def write_table(df, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp{path.suffix}")
    if path.suffix.lower() == ".parquet":
        try:
            df.to_parquet(tmp, index=False)
            replace_file(tmp, path)
            return path
        except Exception:
            if tmp.exists():
                tmp.unlink()
            path = path.with_suffix(".csv")
            tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp{path.suffix}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df.to_excel(tmp, index=False)
    else:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
    replace_file(tmp, path)
    return path


def replace_file(tmp: Path, path: Path, attempts: int = 5) -> None:
    for i in range(attempts):
        try:
            tmp.replace(path)
            return
        except OSError as exc:
            if i == attempts - 1:
                fallback = path.with_name(f"{path.stem}_WRITE_FAILED_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}")
                try:
                    tmp.replace(fallback)
                except OSError:
                    pass
                raise OSError(
                    f"Cannot replace output file {path}. Close Excel/WPS/preview panes/sync tools that may be locking it. "
                    f"A fallback may have been written to {fallback}."
                ) from exc
            time.sleep(1.0 + i)


def md_table(df, max_rows: int = 80) -> str:
    shown = df.head(max_rows)
    try:
        return shown.to_markdown(index=False)
    except Exception:
        return shown.to_csv(index=False)


def city_code_map() -> dict[str, str]:
    return {
        "广州": "guangzhou",
        "深圳": "shenzhen",
        "珠海": "zhuhai",
        "佛山": "foshan",
        "惠州": "huizhou",
        "东莞": "dongguan",
        "中山": "zhongshan",
        "江门": "jiangmen",
        "肇庆": "zhaoqing",
        "香港": "hongkong",
        "澳门": "macau",
    }


def environment_summary() -> str:
    rows = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "supp_root": str(SUPP_ROOT),
        "main_project": str(MAIN_PROJECT),
        "cwd": os.getcwd(),
    }
    return "\n".join([f"- {k}: `{v}`" for k, v in rows.items()])
