#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "outputs/eval_qwen3vl4b_lr5e5_step450_20260815"
CSV_DIR = RUN_ROOT / "csv"
STATUS_PATH = RUN_ROOT / "monitor_status.json"
SUMMARY_SCRIPT = ROOT / "scripts/summarize_iqa_step450.py"
CSV_ESCAPECHAR = "\x1f"

SESSIONS = (
    "iqa450_pipal_g0",
    "iqa450_spaq_g5",
    "iqa450_kadid_g6",
    "iqa450_small_g7",
    "iqa450_koniq_g5",
    "iqa450_livec_g6",
    "iqa450_csiq_g7",
)
EXPECTED_ROWS = {
    "output_qwen3vl4binstruct_step450_agiqa3k_all_local.csv": 2982,
    "output_qwen3vl4binstruct_step450_csiq_all_local.csv": 866,
    "output_qwen3vl4binstruct_step450_kadid_all_local.csv": 10125,
    "output_qwen3vl4binstruct_step450_koniq_test_1024x768.csv": 2010,
    "output_qwen3vl4binstruct_step450_livec_all_local.csv": 1169,
    "output_qwen3vl4binstruct_step450_pipal_all_local.csv": 23200,
    "output_qwen3vl4binstruct_step450_spaq_all_local.csv": 11125,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def session_exists(name: str) -> bool:
    return subprocess.run(
        ["tmux", "has-session", "-t", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def csv_rows(path: Path) -> int | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, escapechar=CSV_ESCAPECHAR)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def write_status(state: str, **details: object) -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    payload = {"state": state, "updated_at": utc_now(), **details}
    STATUS_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=True), flush=True)


def main() -> int:
    while True:
        active = [name for name in SESSIONS if session_exists(name)]
        if not active:
            break
        write_status("running", active_sessions=active)
        time.sleep(60)

    rows = {name: csv_rows(CSV_DIR / name) for name in EXPECTED_ROWS}
    incomplete = {
        name: {"expected": EXPECTED_ROWS[name], "actual": actual}
        for name, actual in rows.items()
        if actual != EXPECTED_ROWS[name]
    }
    if incomplete:
        write_status("incomplete", rows=rows, incomplete=incomplete)
        return 1

    result = subprocess.run(
        [str(ROOT / "scripts/summarize_iqa_step450.py")], cwd=ROOT, check=False
    )
    if result.returncode != 0:
        write_status("summary_failed", rows=rows, returncode=result.returncode)
        return result.returncode

    write_status(
        "complete",
        rows=rows,
        summary=str(RUN_ROOT / "metrics_summary.json"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
