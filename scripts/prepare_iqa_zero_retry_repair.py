#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from typing import Any

import infer_iqa


SWEEP_ROOT = ROOT / "outputs/eval_qwen3vl4b_lr5e5_sweep_450_600_20260816"
STEP450_ROOT = ROOT / "outputs/eval_qwen3vl4b_lr5e5_step450_20260815"
INPUT_ROOT = ROOT / "outputs/eval_inputs/qwen3vl4b_lr5e5_step450_20260815"
STEPS = (450, 500, 525, 550, 575, 600)
DATASETS = {
    "agiqa3k": ("agiqa3k_all_local", "agiqa3k_all_local.jsonl"),
    "csiq": ("csiq_all_local", "csiq_all_local.jsonl"),
    "kadid": ("kadid_all_local", "kadid_all_local.jsonl"),
    "koniq": ("koniq_test_1024x768", "koniq_test_1024x768.jsonl"),
    "livec": ("livec_all_local", "livec_all_local.jsonl"),
    "pipal": ("pipal_all_local", "pipal_all_local.jsonl"),
    "spaq": ("spaq_all_local", "spaq_all_local.jsonl"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--expected-suspicious", type=int, default=132)
    parser.add_argument("--expected-accepted-zero", type=int, default=8)
    parser.add_argument(
        "--followup-failures",
        type=Path,
        help="Remove rows listed by a failed post-repair verification instead of auditing zeros.",
    )
    parser.add_argument("--followup-name", default="followup_1")
    return parser.parse_args()


def step_root(step: int) -> Path:
    return STEP450_ROOT if step == 450 else SWEEP_ROOT / f"step_{step}"


def stored_score(row: dict[str, Any]) -> float | None:
    for column in ("mean_pred_score", "pred_score", "qwen_score"):
        try:
            value = float(row.get(column))
        except (TypeError, ValueError):
            continue
        if infer_iqa.is_valid_score(value):
            return value
    return None


def stored_source(row: dict[str, Any], response: str) -> str:
    try:
        sources = json.loads(row.get("pred_sources_json") or "[]")
        if sources:
            return str(sources[0])
    except (TypeError, json.JSONDecodeError):
        pass
    return infer_iqa.extract_score(response)[1]


def csv_header(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle, escapechar=infer_iqa.CSV_ESCAPECHAR))


def copy_before_metrics(repair_root: Path) -> None:
    target = repair_root / "before_metrics"
    target.mkdir(parents=True, exist_ok=True)
    for suffix in ("json", "csv", "md"):
        source = SWEEP_ROOT / f"metrics_by_checkpoint.{suffix}"
        shutil.copy2(source, target / source.name)
    for step in STEPS:
        source = step_root(step) / "metrics_summary.json"
        shutil.copy2(source, target / f"step_{step}_metrics_summary.json")


def prepare_followup(args: argparse.Namespace) -> int:
    if not args.apply:
        raise ValueError("--followup-failures requires --apply")
    if not args.repair_root.is_dir():
        raise FileNotFoundError(f"Repair root not found: {args.repair_root}")
    failures = json.loads(args.followup_failures.read_text(encoding="utf-8"))
    audit = json.loads((args.repair_root / "audit_before.json").read_text(encoding="utf-8"))
    original_by_key = {
        (record["step"], record["dataset"], str(record["image_path"] or record["image_name"])): record
        for record in audit["zero_predictions"]
        if record["suspicious"]
    }
    job_by_pair = {
        (job["step"], job["dataset"]): job
        for job in audit["jobs"]
    }

    records_by_csv: dict[Path, list[dict[str, Any]]] = {}
    for failure in failures:
        key = str(failure.get("image_path") or failure.get("image_name"))
        identity = (failure["step"], failure["dataset"], key)
        record = original_by_key.get(identity)
        if record is None:
            raise KeyError(f"Failure is not part of the original repair audit: {identity}")
        records_by_csv.setdefault(Path(record["csv"]), []).append(record)

    followup_root = args.repair_root / args.followup_name
    if followup_root.exists():
        raise FileExistsError(f"Follow-up root already exists: {followup_root}")
    followup_root.mkdir(parents=True)
    shutil.copy2(args.followup_failures, followup_root / "verification_failures_before.json")

    jobs: list[dict[str, Any]] = []
    for path, records in records_by_csv.items():
        step = int(records[0]["step"])
        dataset = str(records[0]["dataset"])
        backup = followup_root / "original_csv" / f"step_{step}" / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)

        remove_keys = {str(record["image_path"] or record["image_name"]) for record in records}
        rows = infer_iqa.iter_output_rows(str(path))
        retained = [row for row in rows if infer_iqa.row_key(row) not in remove_keys]
        if len(rows) - len(retained) != len(remove_keys):
            raise RuntimeError(f"Follow-up removal count mismatch for {path}")
        temporary = path.with_suffix(path.suffix + ".zero-followup.tmp")
        infer_iqa.write_rows(str(temporary), retained, csv_header(path))
        os.replace(temporary, path)

        job = dict(job_by_pair[(step, dataset)])
        job["removed"] = len(remove_keys)
        jobs.append(job)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_failures": str(args.followup_failures.resolve()),
        "removed": len(failures),
        "jobs": jobs,
    }
    (followup_root / "audit_before.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    with (followup_root / "repair_jobs.tsv").open("w", encoding="utf-8") as handle:
        for job in jobs:
            handle.write(
                f"{job['step']}\t{job['dataset']}\t{job['input_jsonl']}\t"
                f"{job['run_root']}\t{job['removed']}\n"
            )
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    print(f"Follow-up jobs: {followup_root / 'repair_jobs.tsv'}")
    return 0


def main() -> int:
    args = parse_args()
    if args.followup_failures:
        return prepare_followup(args)
    all_zero: list[dict[str, Any]] = []
    suspicious_by_csv: dict[Path, list[dict[str, Any]]] = {}
    jobs: list[dict[str, Any]] = []

    for step in STEPS:
        run_root = step_root(step)
        for dataset, (suffix, input_name) in DATASETS.items():
            path = run_root / "csv" / f"output_qwen3vl4binstruct_step{step}_{suffix}.csv"
            rows = infer_iqa.iter_output_rows(str(path))
            flagged: list[dict[str, Any]] = []
            for row in rows:
                score = stored_score(row)
                if score != 0.0:
                    continue
                response = str(row.get("model_output") or row.get("final_response") or "")
                source = stored_source(row, response)
                suspicious = infer_iqa.is_suspicious_prediction(response, score, source)
                record = {
                    "step": step,
                    "dataset": dataset,
                    "csv": str(path.resolve()),
                    "image_name": row.get("image_name"),
                    "image_path": row.get("image_path"),
                    "label_score": row.get("label_score"),
                    "old_score": score,
                    "source": source,
                    "parse_status": row.get("parse_status"),
                    "response_length": len(response),
                    "suspicious": suspicious,
                    "response_preview": response[:500],
                }
                all_zero.append(record)
                if suspicious:
                    flagged.append(record)
            if flagged:
                suspicious_by_csv[path] = flagged
                jobs.append(
                    {
                        "step": step,
                        "dataset": dataset,
                        "input_jsonl": str((INPUT_ROOT / input_name).resolve()),
                        "run_root": str(run_root.resolve()),
                        "removed": len(flagged),
                    }
                )

    suspicious_count = sum(record["suspicious"] for record in all_zero)
    accepted_count = len(all_zero) - suspicious_count
    if suspicious_count != args.expected_suspicious or accepted_count != args.expected_accepted_zero:
        raise RuntimeError(
            f"Audit count mismatch: suspicious={suspicious_count}, accepted={accepted_count}"
        )

    by_step = Counter(record["step"] for record in all_zero if record["suspicious"])
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "applied": args.apply,
        "total_zero_scores": len(all_zero),
        "suspicious_count": suspicious_count,
        "accepted_zero_count": accepted_count,
        "suspicious_by_step": {str(key): value for key, value in sorted(by_step.items())},
        "zero_predictions": all_zero,
        "jobs": jobs,
    }
    if not args.apply:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
        return 0

    if args.repair_root.exists():
        raise FileExistsError(f"Repair root already exists: {args.repair_root}")
    args.repair_root.mkdir(parents=True)
    copy_before_metrics(args.repair_root)

    for path, records in suspicious_by_csv.items():
        relative_step = f"step_{records[0]['step']}"
        backup = args.repair_root / "original_csv" / relative_step / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)

    for path, records in suspicious_by_csv.items():
        remove_keys = {str(record["image_path"] or record["image_name"]) for record in records}
        rows = infer_iqa.iter_output_rows(str(path))
        retained = [row for row in rows if infer_iqa.row_key(row) not in remove_keys]
        if len(rows) - len(retained) != len(remove_keys):
            raise RuntimeError(f"Removal count mismatch for {path}")
        temporary = path.with_suffix(path.suffix + ".zero-repair.tmp")
        infer_iqa.write_rows(str(temporary), retained, csv_header(path))
        os.replace(temporary, path)

    (args.repair_root / "audit_before.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    with (args.repair_root / "repair_jobs.tsv").open("w", encoding="utf-8") as handle:
        for job in jobs:
            handle.write(
                f"{job['step']}\t{job['dataset']}\t{job['input_jsonl']}\t"
                f"{job['run_root']}\t{job['removed']}\n"
            )
    print(json.dumps({key: payload[key] for key in payload if key != "zero_predictions"}, indent=2))
    print(f"Audit: {args.repair_root / 'audit_before.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
