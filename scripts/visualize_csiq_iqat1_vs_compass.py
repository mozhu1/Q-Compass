#!/usr/bin/env python3
"""Compare IQA-T1 and Q-Compass predictions on the same CSIQ quality scale."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
IQA_T1_RESULTS = Path("/home/data1/lq/IQA-T1/result/csiq_iqa_t1_predictions.jsonl")
COMPASS_RESULTS = ROOT / "outputs/csv/output_qwen3vl8b_q_compass540_CSIQ_times1.csv"
RECOVERY_RESULTS = [
    ROOT / "outputs/csv/retry_reasoning_csiq_scale05_short_prompt_no_briefly_3samples.csv",
    ROOT / "outputs/csv/retry_reasoning_csiq_scale05_no_briefly_max768_limit11.csv",
]
OUTPUT_DIR = ROOT / "outputs/visualizations"
OUTPUT_PNG = OUTPUT_DIR / "csiq_iqat1_vs_qcompass.png"
OUTPUT_STATS = OUTPUT_DIR / "csiq_iqat1_vs_qcompass_stats.json"


def valid_score(value: object) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if 0.0 <= score <= 5.0 else None


def compass_prediction(row: dict[str, str]) -> float | None:
    for key in ("mean_pred_score", "pred_score", "qwen_score"):
        score = valid_score(row.get(key))
        if score is not None:
            return score
    return None


def load_iqa_t1() -> dict[str, dict[str, object]]:
    with IQA_T1_RESULTS.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {str(row["image_name"]): row for row in rows}


def load_recoveries() -> dict[str, float]:
    recovered: dict[str, float] = {}
    for path in RECOVERY_RESULTS:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if not str(row.get("decode_method", "")).startswith("sample_retry"):
                    continue
                score = valid_score(row.get("final_score"))
                if score is not None:
                    recovered[str(row["image_name"])] = score
    return recovered


def load_compass() -> tuple[dict[str, float], int]:
    recovered = load_recoveries()
    predictions: dict[str, float] = {}
    recovered_count = 0
    with COMPASS_RESULTS.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            image_name = str(row["image_name"])
            score = compass_prediction(row)
            if score is None:
                score = recovered.get(image_name)
                recovered_count += int(score is not None)
            if score is not None:
                predictions[image_name] = score
    return predictions, recovered_count


def summarize(predictions: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    return {
        "samples": int(predictions.size),
        "unique_predictions": int(np.unique(predictions).size),
        "prediction_min": float(predictions.min()),
        "prediction_max": float(predictions.max()),
        "prediction_mean": float(predictions.mean()),
        "prediction_std": float(predictions.std()),
        "plcc": float(pearsonr(predictions, labels).statistic),
        "srcc": float(spearmanr(predictions, labels).statistic),
    }


def main() -> None:
    iqa_t1 = load_iqa_t1()
    compass, recovered_count = load_compass()
    image_names = sorted(set(iqa_t1) & set(compass))
    if len(image_names) != 866:
        raise RuntimeError(f"Expected 866 matched CSIQ samples, found {len(image_names)}")

    # Both panels use the exact same higher-is-better CSIQ target.
    labels = np.asarray([(1.0 - float(iqa_t1[name]["dmos"])) * 5.0 for name in image_names])
    iqa_predictions = np.asarray([float(iqa_t1[name]["score"]) for name in image_names])
    compass_predictions = np.asarray([compass[name] for name in image_names])

    stats = {
        "label_definition": "CSIQ quality = (1 - DMOS) * 5",
        "q_compass_recovered_samples": recovered_count,
        "iqa_t1": summarize(iqa_predictions, labels),
        "q_compass": summarize(compass_predictions, labels),
    }

    plt.style.use("seaborn-v0_8-whitegrid")
    figure = plt.figure(figsize=(14, 9), constrained_layout=True)
    grid = figure.add_gridspec(2, 2, height_ratios=(3.3, 1.15))
    colors = ("#2563A6", "#D97706")
    panels = (
        ("IQA-T1", iqa_predictions, colors[0], stats["iqa_t1"]),
        ("Q-Compass", compass_predictions, colors[1], stats["q_compass"]),
    )

    for column, (name, predictions, color, model_stats) in enumerate(panels):
        scatter_axis = figure.add_subplot(grid[0, column])
        scatter_axis.scatter(
            predictions,
            labels,
            s=15,
            alpha=0.42,
            color=color,
            edgecolors="none",
            rasterized=True,
        )
        scatter_axis.plot([0, 5], [0, 5], color="#444444", linestyle="--", linewidth=1.2)
        scatter_axis.set(
            xlim=(0, 5),
            ylim=(0, 5),
            aspect="equal",
            xlabel="Model output score (0-5)",
            ylabel="CSIQ quality label (0-5)",
            title=name,
        )
        scatter_axis.set_xticks(np.arange(0, 5.1, 1))
        scatter_axis.set_yticks(np.arange(0, 5.1, 1))
        scatter_axis.text(
            0.04,
            0.96,
            (
                f"n = {model_stats['samples']}\n"
                f"unique outputs = {model_stats['unique_predictions']}\n"
                f"PLCC = {model_stats['plcc']:.3f}\n"
                f"SRCC = {model_stats['srcc']:.3f}"
            ),
            transform=scatter_axis.transAxes,
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92, "pad": 6},
        )

        histogram_axis = figure.add_subplot(grid[1, column])
        bins = np.linspace(0, 5, 51)
        histogram_axis.hist(predictions, bins=bins, color=color, alpha=0.82, edgecolor="white")
        histogram_axis.set(
            xlim=(0, 5),
            xlabel="Model output score (0-5)",
            ylabel="Count",
            title=(
                f"Prediction distribution | range "
                f"{model_stats['prediction_min']:.2f}-{model_stats['prediction_max']:.2f}, "
                f"std {model_stats['prediction_std']:.2f}"
            ),
        )
        histogram_axis.set_xticks(np.arange(0, 5.1, 1))

    figure.suptitle(
        "CSIQ score coverage: IQA-T1 vs Q-Compass\n"
        "Shared target: quality = (1 - DMOS) x 5; higher is better",
        fontsize=16,
        fontweight="bold",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PNG, dpi=220, bbox_inches="tight")
    plt.close(figure)
    OUTPUT_STATS.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(OUTPUT_PNG)
    print(OUTPUT_STATS)


if __name__ == "__main__":
    main()
