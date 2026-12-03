#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from typing import Any

import infer_iqa


SWEEP_ROOT = ROOT / "outputs/eval_qwen3vl4b_lr5e5_sweep_450_600_20260816"
STEP450_ROOT = ROOT / "outputs/eval_qwen3vl4b_lr5e5_step450_20260815"
STEPS = (450, 500, 525, 550, 575, 600)
EXPECTED_ROWS_PER_STEP = 51_477


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-root", type=Path, required=True)
    return parser.parse_args()


def step_root(step: int) -> Path:
    return STEP450_ROOT if step == 450 else SWEEP_ROOT / f"step_{step}"


def score_and_source(row: dict[str, Any]) -> tuple[float | None, str]:
    try:
        score = float(row.get("mean_pred_score") or row.get("pred_score"))
    except (TypeError, ValueError):
        score = None
    response = str(row.get("model_output") or row.get("final_response") or "")
    try:
        sources = json.loads(row.get("pred_sources_json") or "[]")
        source = str(sources[0]) if sources else infer_iqa.extract_score(response)[1]
    except (TypeError, json.JSONDecodeError):
        source = infer_iqa.extract_score(response)[1]
    if score is None or not infer_iqa.is_valid_score(score):
        return None, source
    return score, source


def metric(value: float) -> str:
    return f"{value:.6f}"


def main() -> int:
    args = parse_args()
    audit = json.loads((args.repair_root / "audit_before.json").read_text(encoding="utf-8"))
    original_suspicious = [
        record for record in audit["zero_predictions"] if record["suspicious"]
    ]
    supplemental_suspicious: list[dict[str, Any]] = []
    for path in sorted(args.repair_root.glob("followup_*/semantic_audit_before.json")):
        supplemental = json.loads(path.read_text(encoding="utf-8"))
        supplemental_suspicious.extend(supplemental["suspect_predictions"])
    suspicious = original_suspicious + supplemental_suspicious
    records_by_csv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in suspicious:
        records_by_csv[record["csv"]].append(record)

    repaired_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for csv_text, records in records_by_csv.items():
        current = {infer_iqa.row_key(row): row for row in infer_iqa.iter_output_rows(csv_text)}
        for record in records:
            key = str(record["image_path"] or record["image_name"])
            row = current.get(key)
            if row is None:
                failures.append({"key": key, "reason": "missing"})
                continue
            score, source = score_and_source(row)
            response = str(row.get("model_output") or row.get("final_response") or "")
            status = str(row.get("parse_status") or "")
            suspicious_after = infer_iqa.is_suspicious_prediction(response, score, source)
            result = {
                "step": record["step"],
                "dataset": record["dataset"],
                "image_name": record["image_name"],
                "image_path": record["image_path"],
                "label_score": record["label_score"],
                "old_score": record["old_score"],
                "new_score": score,
                "new_source": source,
                "parse_status": status,
                "retry_count": row.get("retry_count"),
                "suspicious_after": suspicious_after,
            }
            repaired_rows.append(result)
            if score is None or suspicious_after or status not in {"initial_ok", "retry_ok"}:
                failures.append({"key": key, "reason": "invalid_after_repair", **result})

    if failures:
        (args.repair_root / "verification_failures.json").write_text(
            json.dumps(failures, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        raise RuntimeError(f"{len(failures)} repaired rows failed verification")
    stale_failures = args.repair_root / "verification_failures.json"
    if stale_failures.exists():
        stale_failures.unlink()

    integrity = Counter()
    for step in STEPS:
        csv_dir = step_root(step) / "csv"
        for path in sorted(csv_dir.glob(f"output_qwen3vl4binstruct_step{step}_*.csv")):
            rows = infer_iqa.iter_output_rows(str(path))
            keys = [infer_iqa.row_key(row) for row in rows]
            integrity["rows"] += len(rows)
            integrity["duplicates"] += len(keys) - len(set(keys))
            for row in rows:
                score, source = score_and_source(row)
                response = str(row.get("model_output") or row.get("final_response") or "")
                if score is None:
                    integrity["invalid_scores"] += 1
                if str(row.get("parse_status") or "") == "failed":
                    integrity["failed"] += 1
                if score == 0.0:
                    integrity["exact_zero"] += 1
                if infer_iqa.is_suspicious_prediction(response, score, source):
                    integrity["suspicious_semantic"] += 1
    full_integrity = {
        key: integrity[key]
        for key in (
            "rows",
            "failed",
            "invalid_scores",
            "duplicates",
            "exact_zero",
            "suspicious_semantic",
        )
    }
    if full_integrity["rows"] != EXPECTED_ROWS_PER_STEP * len(STEPS) or any(
        full_integrity[key]
        for key in ("failed", "invalid_scores", "duplicates", "suspicious_semantic")
    ):
        raise RuntimeError(f"Full-output integrity check failed: {full_integrity}")

    comparisons: list[dict[str, Any]] = []
    macro_rows: list[dict[str, Any]] = []
    for step in STEPS:
        before = json.loads(
            (args.repair_root / "before_metrics" / f"step_{step}_metrics_summary.json").read_text(
                encoding="utf-8"
            )
        )
        after = json.loads((step_root(step) / "metrics_summary.json").read_text(encoding="utf-8"))
        for dataset in before["datasets"]:
            old = before["datasets"][dataset]
            new = after["datasets"][dataset]
            comparisons.append(
                {
                    "step": step,
                    "dataset": dataset,
                    "repaired": sum(
                        row["step"] == step and row["dataset"] == dataset for row in repaired_rows
                    ),
                    "plcc_before": old["plcc"],
                    "plcc_after": new["plcc"],
                    "plcc_delta": new["plcc"] - old["plcc"],
                    "srcc_before": old["srcc"],
                    "srcc_after": new["srcc"],
                    "srcc_delta": new["srcc"] - old["srcc"],
                }
            )
        old_plcc = mean(value["plcc"] for value in before["datasets"].values())
        new_plcc = mean(value["plcc"] for value in after["datasets"].values())
        old_srcc = mean(value["srcc"] for value in before["datasets"].values())
        new_srcc = mean(value["srcc"] for value in after["datasets"].values())
        macro_rows.append(
            {
                "step": step,
                "plcc_before": old_plcc,
                "plcc_after": new_plcc,
                "plcc_delta": new_plcc - old_plcc,
                "srcc_before": old_srcc,
                "srcc_after": new_srcc,
                "srcc_delta": new_srcc - old_srcc,
            }
        )

    status_counts = Counter(row["parse_status"] for row in repaired_rows)
    payload = {
        "suspicious_before": len(suspicious),
        "original_zero_suspicious": len(original_suspicious),
        "additional_semantic_suspicious": len(supplemental_suspicious),
        "verified_after": len(repaired_rows),
        "verification_failures": 0,
        "status_counts": dict(status_counts),
        "full_integrity": full_integrity,
        "macro": macro_rows,
        "datasets": comparisons,
        "repaired_rows": repaired_rows,
    }
    (args.repair_root / "comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    with (args.repair_root / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=comparisons[0].keys(), quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(comparisons)

    lines = [
        "# Suspicious Prediction Retry Repair",
        "",
        f"Suspicious predictions repaired: {len(repaired_rows)} / {len(suspicious)}",
        "",
        f"Breakdown: {len(original_suspicious)} suspicious zero predictions and "
        f"{len(supplemental_suspicious)} additional garbled fallback predictions.",
        "",
        f"Post-repair status: {dict(status_counts)}",
        "",
        "## Full Dataset Integrity",
        "",
        f"Checked {full_integrity['rows']} rows across all six checkpoints: "
        f"failed={full_integrity['failed']}, invalid scores={full_integrity['invalid_scores']}, "
        f"duplicate keys={full_integrity['duplicates']}, and residual suspicious outputs="
        f"{full_integrity['suspicious_semantic']}.",
        "",
        f"Exact zero scores remaining: {full_integrity['exact_zero']}; all passed semantic validation.",
        "",
        "## Macro Metric Comparison",
        "",
        "| Checkpoint | PLCC before | PLCC after | Delta | SRCC before | SRCC after | Delta |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in macro_rows:
        lines.append(
            f"| {row['step']} | {metric(row['plcc_before'])} | {metric(row['plcc_after'])} | "
            f"{row['plcc_delta']:+.6f} | {metric(row['srcc_before'])} | "
            f"{metric(row['srcc_after'])} | {row['srcc_delta']:+.6f} |"
        )
    lines.extend(
        [
            "",
            "## Affected Dataset Comparison",
            "",
            "| Checkpoint | Dataset | Repaired | PLCC before | PLCC after | Delta | SRCC before | SRCC after | Delta |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in comparisons:
        if not row["repaired"]:
            continue
        lines.append(
            f"| {row['step']} | {row['dataset']} | {row['repaired']} | "
            f"{metric(row['plcc_before'])} | {metric(row['plcc_after'])} | "
            f"{row['plcc_delta']:+.6f} | {metric(row['srcc_before'])} | "
            f"{metric(row['srcc_after'])} | {row['srcc_delta']:+.6f} |"
        )
    (args.repair_root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in payload if key != "repaired_rows"}, indent=2))
    print(f"Comparison: {args.repair_root / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
