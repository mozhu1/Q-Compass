#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import infer_iqa
from scripts.prepare_iqa_zero_retry_repair import (
    DATASETS,
    INPUT_ROOT,
    STEPS,
    csv_header,
    step_root,
    stored_score,
    stored_source,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-root", type=Path, required=True)
    parser.add_argument("--followup-name", default="followup_2")
    parser.add_argument("--expected", type=int, default=11)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records_by_csv: dict[Path, list[dict[str, Any]]] = {}
    records: list[dict[str, Any]] = []

    for step in STEPS:
        run_root = step_root(step)
        for dataset, (suffix, input_name) in DATASETS.items():
            path = run_root / "csv" / f"output_qwen3vl4binstruct_step{step}_{suffix}.csv"
            for row in infer_iqa.iter_output_rows(str(path)):
                score = stored_score(row)
                response = str(row.get("model_output") or row.get("final_response") or "")
                source = stored_source(row, response)
                if not infer_iqa.is_suspicious_prediction(response, score, source):
                    continue
                record = {
                    "step": step,
                    "dataset": dataset,
                    "csv": str(path.resolve()),
                    "input_jsonl": str((INPUT_ROOT / input_name).resolve()),
                    "run_root": str(run_root.resolve()),
                    "image_name": row.get("image_name"),
                    "image_path": row.get("image_path"),
                    "label_score": row.get("label_score"),
                    "old_score": score,
                    "source": source,
                    "parse_status": row.get("parse_status"),
                    "response_preview": response[:500],
                }
                records.append(record)
                records_by_csv.setdefault(path, []).append(record)

    if len(records) != args.expected:
        raise RuntimeError(f"Semantic audit count mismatch: {len(records)} != {args.expected}")
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suspect_count": len(records),
        "by_step": dict(sorted(Counter(record["step"] for record in records).items())),
        "suspect_predictions": records,
    }
    if not args.apply:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
        return 0

    followup_root = args.repair_root / args.followup_name
    if followup_root.exists():
        raise FileExistsError(f"Follow-up root already exists: {followup_root}")
    followup_root.mkdir(parents=True)

    jobs: list[dict[str, Any]] = []
    for path, path_records in records_by_csv.items():
        step = int(path_records[0]["step"])
        dataset = str(path_records[0]["dataset"])
        backup = followup_root / "original_csv" / f"step_{step}" / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)

        remove_keys = {
            str(record["image_path"] or record["image_name"]) for record in path_records
        }
        rows = infer_iqa.iter_output_rows(str(path))
        retained = [row for row in rows if infer_iqa.row_key(row) not in remove_keys]
        if len(rows) - len(retained) != len(remove_keys):
            raise RuntimeError(f"Semantic removal count mismatch for {path}")
        temporary = path.with_suffix(path.suffix + ".semantic-followup.tmp")
        infer_iqa.write_rows(str(temporary), retained, csv_header(path))
        os.replace(temporary, path)
        jobs.append(
            {
                "step": step,
                "dataset": dataset,
                "input_jsonl": path_records[0]["input_jsonl"],
                "run_root": path_records[0]["run_root"],
                "removed": len(remove_keys),
            }
        )

    payload["jobs"] = jobs
    (followup_root / "semantic_audit_before.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    with (followup_root / "repair_jobs.tsv").open("w", encoding="utf-8") as handle:
        for job in jobs:
            handle.write(
                f"{job['step']}\t{job['dataset']}\t{job['input_jsonl']}\t"
                f"{job['run_root']}\t{job['removed']}\n"
            )
    print(json.dumps({key: value for key, value in payload.items() if key != "suspect_predictions"}, indent=2))
    print(f"Semantic audit: {followup_root / 'semantic_audit_before.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
