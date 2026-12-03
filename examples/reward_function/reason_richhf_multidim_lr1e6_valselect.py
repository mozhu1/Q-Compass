"""RichHF/ImageDoctor four-dimensional GRPO reward for the LR=1e-6 run.

The four quality dimensions remain equally weighted.  Formatting is a light
constraint rather than a dominant objective, and excessive responses receive
a capped, linear penalty so validation selection tracks image quality.
"""

from __future__ import annotations

import os
import re
from typing import Any

import torch


NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
DIMENSIONS = (
    ("semantic_alignment", r"Semantic Alignment"),
    ("aesthetic", r"Aesthetic(?:s)?"),
    ("plausibility", r"Plausibility"),
    ("overall_impression", r"Overall(?: Impression)?"),
)
FORMAT_WEIGHT = 0.25
REWARD_DEBUG = os.getenv("QCOMPASS_REWARD_DEBUG", "0") == "1"


def _extract_dimensions(text: str) -> dict[str, float] | None:
    answer_match = re.search(r"<answer>(.*?)</answer>\s*\Z", text.strip(), re.DOTALL | re.IGNORECASE)
    if answer_match is None:
        return None
    body = answer_match.group(1)
    values: dict[str, float] = {}
    for key, label in DIMENSIONS:
        match = re.search(rf"{label}(?:\s+score)?\s*:\s*({NUMBER})", body, re.IGNORECASE)
        if match is None:
            return None
        value = float(match.group(1))
        if not 0.0 <= value <= 1.0:
            return None
        values[key] = value
    return values


def _check_format(response: str) -> bool:
    response = response.strip()
    if len(response) <= 30:
        return False
    if re.search(r"[\u0400-\u04FF\u4e00-\u9fff]", response):
        return False
    if response.startswith("[") and "]" in response[:20]:
        return False
    return _extract_dimensions(response) is not None


def format_reward(response: str) -> float:
    return 1.0 if _check_format(response) else 0.0


def _dimension_reward(predicted: float, target: float) -> float:
    return max(0.0, 1.0 - abs(predicted - target) / 0.5)


def accuracy_reward(response: str, ground_truth: str) -> tuple[float, dict[str, float]]:
    predicted = _extract_dimensions(response)
    target = _extract_dimensions(ground_truth)
    if predicted is None or target is None:
        return 0.0, {key: 0.0 for key, _ in DIMENSIONS}
    per_dimension = {key: _dimension_reward(predicted[key], target[key]) for key, _ in DIMENSIONS}
    return sum(per_dimension.values()) / len(per_dimension), per_dimension


def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = FORMAT_WEIGHT,
) -> list[dict[str, float]]:
    scores: list[dict[str, float]] = []
    for inp in reward_inputs:
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", str(inp["response"]))
        fmt = format_reward(response)
        accuracy, per_dimension = accuracy_reward(response, str(inp["ground_truth"]))
        response_len = max(0, int(inp.get("response_length", 0)))
        # Start penalizing after 600 tokens, capped at -0.25 by 1000 tokens.
        overlong_penalty = -min(0.25, max(0, response_len - 600) / 1600.0)
        score = {
            "overall": format_weight * fmt + accuracy + overlong_penalty,
            "format": fmt,
            "accuracy": accuracy + overlong_penalty,
            "overlong_penalty": overlong_penalty,
            **per_dimension,
        }
        scores.append(score)
        if REWARD_DEBUG:
            device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
            print(f"[GPU {device}] format={fmt:.3f} accuracy={accuracy:.3f} penalty={overlong_penalty:.3f}")
    return scores
