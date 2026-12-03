"""Stable four-dimensional reward for the frozen-vision region-crop run.

RichHF targets are quantized to roughly 1/12 steps.  This reward keeps a smooth
per-dimension signal while making medium errors materially worse than near-misses;
the previous 0.5-wide linear reward made mean-score collapse too easy.
"""

from __future__ import annotations

import math
import re
from typing import Any


NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
DIMENSIONS = (
    ("semantic_alignment", r"Semantic Alignment"),
    ("aesthetic", r"Aesthetic(?:s)?"),
    ("plausibility", r"Plausibility"),
    ("overall_impression", r"Overall(?: Impression)?"),
)
FORMAT_WEIGHT = 0.05
ERROR_SCALE = 0.18


def _extract_dimensions(text: str) -> dict[str, float] | None:
    match = re.search(r"<answer>(.*?)</answer>\s*\Z", str(text).strip(), re.DOTALL | re.IGNORECASE)
    if match is None:
        return None
    body = match.group(1)
    values: dict[str, float] = {}
    for key, label in DIMENSIONS:
        value_match = re.search(
            rf"{label}(?:\s+score)?\s*:\s*({NUMBER})", body, re.IGNORECASE
        )
        if value_match is None:
            return None
        value = float(value_match.group(1))
        if not 0.0 <= value <= 1.0:
            return None
        values[key] = value
    return values


def format_reward(response: str) -> float:
    text = str(response).strip()
    if len(text) <= 30 or re.search(r"[\u0400-\u04FF\u4e00-\u9fff]", text):
        return 0.0
    return float(_extract_dimensions(text) is not None)


def _dimension_reward(predicted: float, target: float) -> float:
    # Gaussian-shaped closeness gives useful separation for the 1/12 target grid.
    error = abs(predicted - target)
    return max(0.0, min(1.0, math.exp(-((error / ERROR_SCALE) ** 2))))


def compute_score(reward_inputs: list[dict[str, Any]], format_weight: float = FORMAT_WEIGHT) -> list[dict[str, float]]:
    scores: list[dict[str, float]] = []
    for item in reward_inputs:
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", str(item.get("response", "")))
        predicted = _extract_dimensions(response)
        target = _extract_dimensions(str(item.get("ground_truth", "")))
        fmt = format_reward(response)
        per_dimension = {key: 0.0 for key, _ in DIMENSIONS}
        if predicted is not None and target is not None:
            per_dimension = {
                key: _dimension_reward(predicted[key], target[key])
                for key, _ in DIMENSIONS
            }
        accuracy = sum(per_dimension.values()) / len(per_dimension)
        response_len = max(0, int(item.get("response_length", 0)))
        overlong_penalty = -min(0.10, max(0, response_len - 480) / 1200.0)
        scores.append(
            {
                "overall": accuracy + format_weight * fmt + overlong_penalty,
                "format": fmt,
                "accuracy": accuracy + overlong_penalty,
                "overlong_penalty": overlong_penalty,
                **per_dimension,
            }
        )
    return scores
