#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean


CSV_ESCAPECHAR = "\x1f"
DATASET_LABELS = {
    "agiqa3k": "AGIQA-3K",
    "csiq": "CSIQ",
    "kadid": "KADID-10K",
    "koniq": "KonIQ-10K (test)",
    "livec": "LIVE Challenge",
    "pipal": "PIPAL",
    "spaq": "SPAQ",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        metavar="STEP=RUN_ROOT",
    )
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def metric(value: object) -> str:
    return f"{float(value):.6f}" if value is not None else "N/A"


def build_markdown(summaries: dict[str, object]) -> str:
    ordered_steps = sorted(summaries, key=int)
    lines = [
        "# Q-Compass IQA Checkpoint Evaluation",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "Model: Qwen3-VL-4B-Instruct with GRPO LoRA checkpoints.",
        "",
        "KonIQ-10K is evaluated on its test split; all other datasets use their full evaluation input.",
        "",
        "## Metrics By Checkpoint",
        "",
        "| Checkpoint | Dataset | Rows | PLCC | SRCC | KRCC | Direction adjusted |",
        "|---:|---|---:|---:|---:|---:|:---:|",
    ]
    macro_rows: list[tuple[int, float, float, float]] = []
    for step_text in ordered_steps:
        summary = summaries[step_text]
        datasets = summary["datasets"]
        for dataset, result in datasets.items():
            lines.append(
                f"| {step_text} | {DATASET_LABELS.get(dataset, dataset)} | "
                f"{result['rows']} | {metric(result['plcc'])} | {metric(result['srcc'])} | "
                f"{metric(result['krcc'])} | "
                f"{'yes' if result.get('score_direction_flipped') else 'no'} |"
            )
        macro_rows.append(
            (
                int(step_text),
                mean(float(result["plcc"]) for result in datasets.values()),
                mean(float(result["srcc"]) for result in datasets.values()),
                mean(float(result["krcc"]) for result in datasets.values()),
            )
        )

    lines.extend(
        [
            "",
            "## Macro Average",
            "",
            "| Checkpoint | Mean PLCC | Mean SRCC | Mean KRCC |",
            "|---:|---:|---:|---:|",
        ]
    )
    for step, plcc, srcc, krcc in macro_rows:
        lines.append(f"| {step} | {plcc:.6f} | {srcc:.6f} | {krcc:.6f} |")

    lines.extend(
        [
            "",
            "## Best Checkpoint Per Dataset",
            "",
            "| Dataset | Best PLCC checkpoint | PLCC | Best SRCC checkpoint | SRCC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    dataset_names = summaries[ordered_steps[0]]["datasets"].keys()
    for dataset in dataset_names:
        best_plcc_step = max(
            ordered_steps,
            key=lambda step: float(summaries[step]["datasets"][dataset]["plcc"]),
        )
        best_srcc_step = max(
            ordered_steps,
            key=lambda step: float(summaries[step]["datasets"][dataset]["srcc"]),
        )
        best_plcc = summaries[best_plcc_step]["datasets"][dataset]["plcc"]
        best_srcc = summaries[best_srcc_step]["datasets"][dataset]["srcc"]
        lines.append(
            f"| {DATASET_LABELS.get(dataset, dataset)} | {best_plcc_step} | "
            f"{metric(best_plcc)} | {best_srcc_step} | {metric(best_srcc)} |"
        )

    lines.extend(
        [
            "",
            "Correlations are reported after per-dataset score-direction normalization; "
            "the adjustment flag is retained in the detailed table.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    summaries: dict[str, object] = {}
    table_rows: list[dict[str, object]] = []

    for specification in args.checkpoint:
        step_text, separator, root_text = specification.partition("=")
        if not separator or not step_text.isdigit():
            raise ValueError(f"Invalid checkpoint specification: {specification}")
        step = int(step_text)
        summary_path = Path(root_text) / "metrics_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not summary.get("complete"):
            raise RuntimeError(f"Checkpoint {step} summary is incomplete: {summary_path}")
        summaries[str(step)] = summary
        for dataset, result in summary["datasets"].items():
            table_rows.append(
                {
                    "checkpoint": step,
                    "dataset": dataset,
                    "rows": result["rows"],
                    "plcc": result["plcc"],
                    "srcc": result["srcc"],
                    "krcc": result["krcc"],
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "metrics_by_checkpoint.json"
    csv_path = args.output_dir / "metrics_by_checkpoint.csv"
    markdown_path = args.output_dir / "metrics_by_checkpoint.md"
    write_json(json_path, {"checkpoints": summaries})
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("checkpoint", "dataset", "rows", "plcc", "srcc", "krcc"),
            quoting=csv.QUOTE_ALL,
            quotechar='"',
            doublequote=True,
            escapechar=CSV_ESCAPECHAR,
        )
        writer.writeheader()
        writer.writerows(sorted(table_rows, key=lambda row: (int(row["checkpoint"]), str(row["dataset"]))))
    markdown_path.write_text(build_markdown(summaries), encoding="utf-8")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print(f"Markdown: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
