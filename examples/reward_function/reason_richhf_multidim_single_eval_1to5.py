"""RichHF-18K 多维一次评价的 1--5 分奖励函数。"""

from __future__ import annotations

import os
import re
from typing import Any

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
DIMENSIONS = (
    ("semantic_alignment", r"Semantic Alignment"),
    ("aesthetic", r"Aesthetic(?:s)?"),
    ("plausibility", r"Plausibility"),
    ("overall_impression", r"Overall(?: Impression)?"),
)
REWARD_DEBUG = os.getenv("QCOMPASS_REWARD_DEBUG", "0") == "1"


def _extract_dimensions(text: str) -> dict[str, float] | None:
    """解析答案标签中的四个 1--5 分数。"""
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
        if not 1.0 <= value <= 5.0:
            return None
        values[key] = value
    return values


def _check_format(response: str) -> bool:
    response = response.strip()
    if len(response) <= 30 or re.search(r"[\u0400-\u04FF\u4e00-\u9fff]", response):
        return False
    return _extract_dimensions(response) is not None


def format_reward(response: str) -> float:
    return 1.0 if _check_format(response) else 0.0


def _dimension_reward(predicted: float, target: float) -> float:
    # 1--5 量程对应原归一化任务中 0.5 的容错范围（即 2 分）。
    return max(0.0, 1.0 - abs(predicted - target) / 2.0)


def accuracy_reward(response: str, ground_truth: str) -> tuple[float, dict[str, float]]:
    predicted = _extract_dimensions(response)
    target = _extract_dimensions(ground_truth)
    if predicted is None or target is None:
        return 0.0, {key: 0.0 for key, _ in DIMENSIONS}
    per_dimension = {key: _dimension_reward(predicted[key], target[key]) for key, _ in DIMENSIONS}
    return sum(per_dimension.values()) / len(per_dimension), per_dimension


def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = 0.1,
) -> list[dict[str, float]]:
    del format_weight
    scores: list[dict[str, float]] = []
    for inp in reward_inputs:
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", inp["response"])
        fmt = format_reward(response)
        accuracy, per_dimension = accuracy_reward(response, inp["ground_truth"])
        response_len = inp.get("response_length", 0)
        overlong_penalty = -1.0 if response_len > 900 else 0.0
        score = {
            "overall": fmt + accuracy + overlong_penalty,
            "format": fmt,
            "accuracy": accuracy + overlong_penalty,
            **per_dimension,
        }
        scores.append(score)
        if REWARD_DEBUG:
            print(f"format={fmt:.3f} per_dimension={per_dimension} total={score['overall']:.3f}")
    return scores
