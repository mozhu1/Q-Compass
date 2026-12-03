#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

from scipy.stats import kendalltau, pearsonr, spearmanr


CSV_ESCAPECHAR = "\x1f"
DATASETS = {
    "agiqa3k": ("agiqa3k_all_local", 2982),
    "csiq": ("csiq_all_local", 866),
    "kadid": ("kadid_all_local", 10125),
    "koniq": ("koniq_test_1024x768", 2010),
    "livec": ("livec_all_local", 1169),
    "pipal": ("pipal_all_local", 23200),
    "spaq": ("spaq_all_local", 11125),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def numeric(value: str | None) -> float | None:
    try:
        result = float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return result if result is not None and 0.0 <= result <= 5.0 else None


def summarize_csv(path: Path) -> dict[str, object]:
    rows = 0
    predictions: list[float] = []
    labels: list[float] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, escapechar=CSV_ESCAPECHAR):
            rows += 1
            prediction = numeric(row.get("mean_pred_score") or row.get("pred_score"))
            label = numeric(row.get("label_score"))
            if prediction is not None and label is not None:
                predictions.append(prediction)
                labels.append(label)

    result: dict[str, object] = {
        "csv": str(path),
        "rows": rows,
        "valid": len(predictions),
        "excluded": rows - len(predictions),
        "plcc": None,
        "srcc": None,
        "krcc": None,
        "score_direction_flipped": False,
    }
    if len(predictions) > 1:
        raw_srcc = float(spearmanr(predictions, labels).statistic)
        if math.isfinite(raw_srcc) and raw_srcc < 0:
            predictions = [-value for value in predictions]
            result["score_direction_flipped"] = True
        result.update(
            plcc=float(pearsonr(predictions, labels).statistic),
            srcc=float(spearmanr(predictions, labels).statistic),
            krcc=float(kendalltau(predictions, labels).statistic),
        )
    return result


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    csv_dir = args.run_root / "csv"
    datasets: dict[str, object] = {}
    incomplete: dict[str, object] = {}
    total_rows = 0

    for dataset, (suffix, expected_rows) in DATASETS.items():
        path = csv_dir / f"output_qwen3vl4binstruct_step{args.step}_{suffix}.csv"
        if path.is_file():
            result = summarize_csv(path)
            actual_rows = int(result["rows"])
            total_rows += actual_rows
        else:
            result = {
                "csv": str(path),
                "rows": 0,
                "valid": 0,
                "excluded": 0,
                "plcc": None,
                "srcc": None,
                "krcc": None,
                "score_direction_flipped": False,
            }
            actual_rows = 0
        valid_rows = int(result["valid"])
        result["expected_rows"] = expected_rows
        result["complete"] = actual_rows == expected_rows and valid_rows == expected_rows
        datasets[dataset] = result
        if actual_rows != expected_rows or valid_rows != expected_rows:
            incomplete[dataset] = {
                "expected": expected_rows,
                "actual": actual_rows,
                "valid": valid_rows,
            }

    complete = not incomplete
    payload: dict[str, object] = {
        "checkpoint": args.step,
        "complete": complete,
        "total_rows": total_rows,
        "expected_total_rows": sum(value[1] for value in DATASETS.values()),
        "datasets": datasets,
        "incomplete": incomplete,
    }
    target = args.run_root / ("metrics_summary.json" if complete else "metrics_summary_partial.json")
    write_json(target, payload)
    if complete:
        partial = args.run_root / "metrics_summary_partial.json"
        if partial.exists():
            partial.unlink()
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    print(f"Summary: {target}")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
