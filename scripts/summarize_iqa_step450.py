#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

from scipy.stats import kendalltau, pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "outputs/eval_qwen3vl4b_lr5e5_step450_20260815"
CSV_DIR = RUN_ROOT / "csv"
SUMMARY_PATH = RUN_ROOT / "metrics_summary.json"
CSV_ESCAPECHAR = "\x1f"


def numeric(value: str | None) -> float | None:
    try:
        result = float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return result if result is not None and 0.0 <= result <= 5.0 else None


def summarize(path: Path) -> dict[str, float | int | str | None]:
    rows = list(
        csv.DictReader(
            path.open(encoding="utf-8", newline=""), escapechar=CSV_ESCAPECHAR
        )
    )
    predictions: list[float] = []
    labels: list[float] = []
    for row in rows:
        prediction = numeric(row.get("mean_pred_score") or row.get("pred_score"))
        label = numeric(row.get("label_score"))
        if prediction is not None and label is not None:
            predictions.append(prediction)
            labels.append(label)

    result: dict[str, float | int | str | None] = {
        "csv": str(path),
        "rows": len(rows),
        "valid": len(predictions),
        "excluded": len(rows) - len(predictions),
        "plcc": None,
        "srcc": None,
        "krcc": None,
    }
    if len(predictions) > 1:
        raw_srcc = float(spearmanr(predictions, labels).statistic)
        if raw_srcc < 0:
            predictions = [-value for value in predictions]
        result.update(
            plcc=float(pearsonr(predictions, labels).statistic),
            srcc=float(spearmanr(predictions, labels).statistic),
            krcc=float(kendalltau(predictions, labels).statistic),
        )
    return result


def main() -> None:
    summaries = {
        path.stem: summarize(path)
        for path in sorted(CSV_DIR.glob("output_*_step450_*.csv"))
        if "_rank" not in path.stem
    }
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(
        json.dumps(summaries, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2, ensure_ascii=True))
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
