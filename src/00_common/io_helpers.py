from __future__ import annotations

import csv
import datetime as dt
import json
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

from paths import ensure_project_dirs, project_path


def load_yaml(path: Path) -> dict:
    import yaml

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def append_run_log(stage: str, script: str, status: str, message: str = "", outputs: str = "", seconds: float | None = None) -> None:
    ensure_project_dirs()
    log_file = project_path("outputs", "logs", "run_log.csv")
    exists = log_file.exists()
    with log_file.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["timestamp_utc", "stage", "script", "status", "seconds", "message", "outputs"],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": dt.datetime.utcnow().isoformat(timespec="seconds"),
                "stage": stage,
                "script": script,
                "status": status,
                "seconds": "" if seconds is None else f"{seconds:.2f}",
                "message": message,
                "outputs": outputs,
            }
        )


def append_audit_trail(
    stage: str,
    task: str,
    data_used: Iterable[str],
    method: str,
    result: str,
    outputs: Iterable[str] = (),
) -> None:
    ensure_project_dirs()
    report = project_path("outputs", "reports", "00_workflow_audit_trail.md")
    if not report.exists():
        report.write_text(
            "# 全流程审计记录\n\n"
            "本文件自动记录每个阶段使用了什么数据、执行了什么计算、产生了什么结果和输出。"
            "它用于内部审核，不作为论文正文。\n\n",
            encoding="utf-8",
        )
    block = [
        f"## {dt.datetime.now().isoformat(timespec='seconds')} | {stage}",
        "",
        f"- 任务：{task}",
        f"- 使用数据：{'; '.join(map(str, data_used)) if data_used else '无'}",
        f"- 方法：{method}",
        f"- 结果：{result}",
        f"- 输出：{'; '.join(map(str, outputs)) if outputs else '无'}",
        "",
    ]
    with report.open("a", encoding="utf-8") as f:
        f.write("\n".join(block))


def write_markdown(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    for heading, body in sections:
        lines.extend([f"## {heading}", "", body.rstrip(), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def dataframe_to_excel(df, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(path, index=index)


def dataframe_to_csv(df, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")


def save_json(obj: dict | list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def logged_stage(stage: str, script: str):
    start = time.time()
    err_path = project_path("outputs", "logs", f"{stage}_{Path(script).stem}_error.log")
    try:
        append_run_log(stage, script, "started")
        yield
        if err_path.exists():
            err_path.unlink()
        append_run_log(stage, script, "success", seconds=time.time() - start)
    except Exception as exc:
        tb = traceback.format_exc()
        err_path.write_text(tb, encoding="utf-8")
        append_run_log(stage, script, "failed", message=str(exc), outputs=str(err_path), seconds=time.time() - start)
        raise
