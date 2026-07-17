###### 给 qwen3vl 用，不要求输出 think 标签
#################### Q-Insight 对齐版：离散阈值奖励 + batch 平均 error 记录
import re
import os
from typing import Any
import torch

# Metadata
REWARD_NAME = "qinsight_threshold"
REWARD_TYPE = "batch"

SCORE_REWARD_THRESHOLD = 0.35
Q_COMPASS_ROOT = os.environ.get(
    "Q_COMPASS_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)
MEAN_ERROR_TXT = os.path.join(Q_COMPASS_ROOT, "消融实验", "mean_error.txt")


def _extract_and_validate_number(text: str):
    try:
        return float(text)
    except Exception:
        return None


_NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_FINAL_ANSWER_PATTERN = re.compile(
    rf"<answer>\s*(?:\\boxed\{{)?\s*({_NUMBER_PATTERN})\s*\}}?\s*</answer>\s*\Z",
    re.DOTALL
)


def _get_final_answer_match(response: str):
    return _FINAL_ANSWER_PATTERN.search(response.strip())


def _check_format(response: str) -> bool:
    response = response.strip()

    if len(response) <= 50:
        return False

    if re.search(r'[\u0400-\u04FF]', response):
        return False

    if re.search(r'[\u4e00-\u9fff]', response):
        return False

    if response.startswith('[') and ']' in response[:20]:
        return False

    return _get_final_answer_match(response) is not None


def format_reward(response: str) -> float:
    return 1.0 if _check_format(response) else 0.0


def extract_error(response: str, ground_truth: str):
    pred_match = _get_final_answer_match(response)
    pred_text = pred_match.group(1).strip() if pred_match else ""
    pred_num = _extract_and_validate_number(pred_text)

    gt_match = re.search(
        rf"<answer>\s*(?:\\boxed\{{)?\s*({_NUMBER_PATTERN})\s*\}}?\s*</answer>",
        ground_truth,
        re.DOTALL
    )
    gt_num = _extract_and_validate_number(gt_match.group(1).strip()) if gt_match else None

    if pred_num is None or gt_num is None:
        return None

    return abs(pred_num - gt_num)


def accuracy_reward(response: str, ground_truth: str) -> float:
    current_device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"

    format_ok = _check_format(response)
    format_reward_value = 1.0 if format_ok else 0.0

    if not format_ok:
        reward = format_reward_value

        print(f"[GPU {current_device}] ❌ 格式错误")
        print(f"   模型输出 response: {response}")
        print(f"   答案文本 ground_truth: {ground_truth}")
        print(f"   格式要求: 总长度 > 50，且最后以 <answer>数字</answer> 结束")
        print(f"   格式奖励 = {format_reward_value}, 总奖励 reward = {reward}\n")

        return reward

    pred_match = _get_final_answer_match(response)
    pred_text = pred_match.group(1).strip() if pred_match else ""
    pred_num = _extract_and_validate_number(pred_text)

    gt_match = re.search(
        rf"<answer>\s*(?:\\boxed\{{)?\s*({_NUMBER_PATTERN})\s*\}}?\s*</answer>",
        ground_truth,
        re.DOTALL
    )
    gt_num = _extract_and_validate_number(gt_match.group(1).strip()) if gt_match else None

    if pred_num is None or gt_num is None:
        reward = format_reward_value

        print(f"[GPU {current_device}] ❌ 数值解析失败")
        print(f"   模型输出 response: {response}")
        print(f"   答案文本 ground_truth: {ground_truth}")
        print(f"   预测文本 pred_text = {pred_text}")
        print(f"   格式奖励 = {format_reward_value}, 总奖励 reward = {reward}\n")

        return reward

    error = abs(pred_num - gt_num)

    # Q-Insight 对齐：误差小于 0.35 给 1，否则给 0
    # 阈值内不再根据接近程度额外加分
    answer_reward = 1.0 if error < SCORE_REWARD_THRESHOLD else 0.0

    reward = format_reward_value + answer_reward

    print(f"[GPU {current_device}] ✅ 格式正确")
    print(f"   模型输出 response: {response}")
    print(f"   答案文本 ground_truth: {ground_truth}")
    print(f"   预测分数 pred_num = {pred_num:.4f}")
    print(f"   真实分数 gt_num = {gt_num:.4f}")
    print(f"   误差 error = {error:.4f}")
    print(f"   阈值 threshold = {SCORE_REWARD_THRESHOLD:.4f}")
    print(f"   格式奖励 = {format_reward_value}")
    print(f"   答案奖励 answer_reward = {answer_reward:.3f}")
    print(f"   总奖励 reward = {reward:.3f}\n")

    return reward


def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = 0.1
) -> list[dict[str, float]]:
    scores = []
    batch_errors = []

    for inp in reward_inputs:
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", inp["response"])

        f_score = format_reward(response)
        a_score = accuracy_reward(response, inp["ground_truth"])

        error = extract_error(response, inp["ground_truth"])
        if error is not None:
            batch_errors.append(error)

        response_len = inp.get("response_length", 0)
        overlong_penalty = 0.0
        if response_len > 500:
            overlong_penalty = -2.0

        scores.append({
            "overall": a_score + overlong_penalty,
            "format": f_score,
            "accuracy": a_score - f_score + overlong_penalty
        })

        file_path = "/home/data1/lq/EasyR1_rewards.txt"

        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)

            with open(file_path, "a", encoding="utf-8") as f:
                f.write(f"response:{inp['response']}\n")
                f.write(f"ground_truth:{inp['ground_truth']}\n")
                f.write(f"response_length:{response_len}\n")
                f.write(f"overlong_penalty:{overlong_penalty}\n")
                f.write(f"overall:{scores[-1]['overall']}\n")

        except Exception as e:
            print(f"写入文件失败: {e}")

    # 每个 batch 追加一行平均 error，中断后重启会继续往后写
    try:
        os.makedirs(os.path.dirname(MEAN_ERROR_TXT), exist_ok=True)

        if batch_errors:
            mean_error = sum(batch_errors) / len(batch_errors)
        else:
            mean_error = float("nan")

        with open(MEAN_ERROR_TXT, "a", encoding="utf-8") as f:
            f.write(
                f"mean_error:{mean_error}, "
                f"valid_count:{len(batch_errors)}, "
                f"batch_size:{len(reward_inputs)}\n"
            )

    except Exception as e:
        print(f"写入平均 error 文件失败: {e}")

    return scores
