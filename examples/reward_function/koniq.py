import re
from typing import Any, Optional


REWARD_NAME = "koniq"
REWARD_TYPE = "batch"

_NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_FINAL_ANSWER_PATTERN = re.compile(
    rf"<answer>\s*(?:\\boxed\{{)?\s*({_NUMBER_PATTERN})\s*\}}?\s*</answer>\s*\Z",
    re.DOTALL,
)


def _extract_number(text: str) -> Optional[float]:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _get_final_answer_match(response: str) -> Optional[re.Match[str]]:
    return _FINAL_ANSWER_PATTERN.search(response.strip())


def _check_format(response: str) -> bool:
    response = response.strip()
    if len(response) <= 50:
        return False
    if re.search(r"[\u0400-\u04FF]", response):
        return False
    if re.search(r"[\u4e00-\u9fff]", response):
        return False
    if response.startswith("[") and "]" in response[:20]:
        return False
    return _get_final_answer_match(response) is not None


def format_reward(response: str) -> float:
    return 1.0 if _check_format(response) else 0.0


def accuracy_reward(response: str, ground_truth: str) -> float:
    if not _check_format(response):
        return 0.0

    pred_match = _get_final_answer_match(response)
    pred_num = _extract_number(pred_match.group(1).strip()) if pred_match else None

    ground_truth_match = re.search(
        rf"<answer>\s*(?:\\boxed\{{)?\s*({_NUMBER_PATTERN})\s*\}}?\s*</answer>",
        ground_truth,
        re.DOTALL,
    )
    ground_truth_num = (
        _extract_number(ground_truth_match.group(1).strip()) if ground_truth_match else None
    )
    if pred_num is None or ground_truth_num is None:
        return 1.0

    error = abs(pred_num - ground_truth_num)
    threshold = 0.7
    answer_reward = 1.0 + max(0.0, threshold - error) if error < threshold else 0.0
    return 1.0 + answer_reward


def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = 0.1,
) -> list[dict[str, float]]:
    # Retained for compatibility with the reward function interface.
    del format_weight

    scores = []
    for reward_input in reward_inputs:
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", reward_input["response"])
        format_score = format_reward(response)
        accuracy_score = accuracy_reward(response, reward_input["ground_truth"])
        overlong_penalty = -2.0 if reward_input.get("response_length", 0) > 500 else 0.0

        scores.append(
            {
                "overall": accuracy_score + overlong_penalty,
                "format": format_score,
                "accuracy": accuracy_score - format_score + overlong_penalty,
            }
        )

    return scores
