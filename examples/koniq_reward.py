"""KonIQ response-format and score rewards used by Q-Compass training."""

import re
import os
from typing import Any
import torch

REWARD_NAME = "smooth_l1"
REWARD_TYPE = "batch"
SCORE_MIN = 0.0
SCORE_MAX = 5.0
REWARD_DEBUG = os.getenv("QCOMPASS_REWARD_DEBUG", "0") == "1"


def _extract_and_validate_number(text: str):
    try:
        return float(text)
    except Exception:
        return None


_NUMBER_PATTERN = "[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)"
_FINAL_ANSWER_PATTERN = re.compile(
    f"<answer>\\s*(?:\\\\boxed\\{{)?\\s*({_NUMBER_PATTERN})\\s*\\}}?\\s*</answer>\\s*\\Z", re.DOTALL
)


def _get_final_answer_match(response: str):
    return _FINAL_ANSWER_PATTERN.search(response.strip())


def _check_format(response: str) -> bool:
    response = response.strip()
    if len(response) <= 50:
        return False
    if re.search("[\\u0400-\\u04FF]", response):
        return False
    if re.search("[\\u4e00-\\u9fff]", response):
        return False
    if response.startswith("[") and "]" in response[:20]:
        return False
    answer_match = _get_final_answer_match(response)
    if answer_match is None:
        return False
    return True


def format_reward(response: str) -> float:
    return 1.0 if _check_format(response) else 0.0


def accuracy_reward(response: str, ground_truth: str) -> float:
    current_device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
    format_ok = _check_format(response)
    format_reward_value = 1 if format_ok else 0
    if not format_ok:
        reward = format_reward_value
        if REWARD_DEBUG:
            print(f"[GPU {current_device}] Invalid response format")
            print(f"   response: {response}")
            print(f"   ground_truth: {ground_truth}")
            print(f"   Expected >50 characters ending in <answer>score</answer>")
            print(f"   format reward = {format_reward_value}, total reward = {reward}\n")
        return reward
    pred_match = _get_final_answer_match(response)
    pred_text = pred_match.group(1).strip() if pred_match else ""
    pred_num = _extract_and_validate_number(pred_text)
    gt_match = re.search(
        f"<answer>\\s*(?:\\\\boxed\\{{)?\\s*({_NUMBER_PATTERN})\\s*\\}}?\\s*</answer>", ground_truth, re.DOTALL
    )
    gt_num = _extract_and_validate_number(gt_match.group(1).strip()) if gt_match else None
    if pred_num is None or gt_num is None:
        reward = format_reward_value
        if REWARD_DEBUG:
            print(f"[GPU {current_device}] Could not parse score")
            print(f"   response: {response}")
            print(f"   ground_truth: {ground_truth}")
            print(f"   prediction text = {pred_text}")
            print(f"   format reward = {format_reward_value}, total reward = {reward}\n")
        return reward
    if not SCORE_MIN <= pred_num <= SCORE_MAX or not SCORE_MIN <= gt_num <= SCORE_MAX:
        if REWARD_DEBUG:
            print(f"[GPU {current_device}] Score outside range [{SCORE_MIN}, {SCORE_MAX}]")
        return format_reward_value
    error = abs(pred_num - gt_num)
    answer_reward = 0
    threshold = 0.7
    if error < threshold:
        answer_reward = 1 + max(0, threshold - error)
    reward = format_reward_value + answer_reward
    if REWARD_DEBUG:
        print(f"[GPU {current_device}] Valid response format")
        print(f"   response: {response}")
        print(f"   ground_truth: {ground_truth}")
        print(f"   prediction = {pred_num:.4f}")
        print(f"   ground truth = {gt_num:.4f}")
        print(f"   absolute error = {error:.4f}")
        print(f"   format reward = {format_reward_value}")
        print(f"   answer reward = {answer_reward:.3f}")
        print(f"   total reward = {reward:.3f}\n")
    return reward


def compute_score(reward_inputs: list[dict[str, Any]], format_weight: float = 0.1) -> list[dict[str, float]]:
    scores = []
    reward_log_lines = []
    for inp in reward_inputs:
        response = re.sub("\\s*(<|>|/)\\s*", "\\1", inp["response"])
        f_score = format_reward(response)
        a_score = accuracy_reward(response, inp["ground_truth"])
        response_len = inp.get("response_length", 0)
        overlong_penalty = 0.0
        if response_len > 500:
            overlong_penalty = -2.0
        scores.append(
            {
                "overall": a_score + overlong_penalty,
                "format": f_score,
                "accuracy": a_score - f_score + overlong_penalty,
            }
        )
        reward_log_lines.extend(
            [
                f"response:{inp['response']}\n",
                f"ground_truth:{inp['ground_truth']}\n",
                f"response_length:{response_len}\n",
                f"overlong_penalty:{overlong_penalty}\n",
                f"overall:{scores[-1]['overall']}\n",
            ]
        )
    file_path = "./EasyR1_rewards.txt"
    try:
        with open(file_path, "a", encoding="utf-8") as f:
            f.writelines(reward_log_lines)
    except Exception as e:
        print(f"Could not write reward log: {e}")
    return scores
