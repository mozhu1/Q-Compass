#################### 离散奖励(四维多任务版: Semantic Alignment / Aesthetics / Plausibility / Overall)
import re
import os
from typing import Any
import torch

# Metadata
REWARD_NAME = "smooth_l1_4dim"
REWARD_TYPE = "batch"
SCORE_MIN = 1.0
SCORE_MAX = 5.0
REWARD_DEBUG = os.getenv("QCOMPASS_REWARD_DEBUG", "0") == "1"

# =========================
# 工具函数
# =========================
_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"

# 四维格式: <answer> 内按论文顺序四行,维度名严格匹配
_FINAL_ANSWER_PATTERN = re.compile(
    rf"<answer>\s*"
    rf"Semantic Alignment:\s*({_NUM})\s*\n\s*"
    rf"Aesthetics:\s*({_NUM})\s*\n\s*"
    rf"Plausibility:\s*({_NUM})\s*\n\s*"
    rf"Overall:\s*({_NUM})\s*"
    rf"</answer>\s*\Z",
    re.DOTALL
)

# 单维度解析(容错: 万一模型还是输出单分数, 此函数不启用, 仅保留备用)
_SINGLE_ANSWER_PATTERN = re.compile(
    rf"<answer>\s*(?:\\boxed\{{)?\s*({_NUM})\s*\}}?\s*</answer>\s*\Z",
    re.DOTALL
)

DIM_NAMES = ["Semantic Alignment", "Aesthetics", "Plausibility", "Overall"]


def _extract_number(text: str):
    try:
        return float(text)
    except Exception:
        return None


def _get_four_dim_match(response: str):
    return _FINAL_ANSWER_PATTERN.search(response.strip())


def _check_format(response: str) -> bool:
    """
    格式检查:
    - 不强制要求 <think>;
    - 总输出长度 > 50;
    - 最后必须以四行 <answer>...</answer> 结束(维度顺序与名称严格匹配);
    - 严禁俄文/中文乱码;
    - 严禁 markdown 破损前缀。
    """
    response = response.strip()

    if len(response) <= 50:
        return False
    if re.search(r'[\u0400-\u04FF]', response):
        return False
    if re.search(r'[\u4e00-\u9fff]', response):
        return False
    if response.startswith('[') and ']' in response[:20]:
        return False
    if _get_four_dim_match(response) is None:
        return False
    return True


def format_reward(response: str) -> float:
    return 1.0 if _check_format(response) else 0.0


def accuracy_reward(response: str, ground_truth: str) -> float:
    current_device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"

    format_ok = _check_format(response)
    format_reward_value = 1.0 if format_ok else 0.0

    if not format_ok:
        if REWARD_DEBUG:
            print(f"[GPU {current_device}] 格式错误")
            print(f"   response: {response[:300]}")
            print(f"   ground_truth: {ground_truth[:300]}")
            print(f"   格式奖励 = {format_reward_value}, 总奖励 = {format_reward_value}\n")
        return format_reward_value

    # =========================
    # 解析预测四维
    # =========================
    pred_match = _get_four_dim_match(response)
    pred_nums = [_extract_number(g) for g in pred_match.groups()]

    # =========================
    # 解析 ground truth 四维
    # =========================
    gt_match = _get_four_dim_match(ground_truth)
    gt_nums = [_extract_number(g) for g in gt_match.groups()] if gt_match else None

    if any(p is None for p in pred_nums) or gt_nums is None or any(g is None for g in gt_nums):
        if REWARD_DEBUG:
            print(f"[GPU {current_device}] 数值解析失败")
        return format_reward_value

    if not all(SCORE_MIN <= p <= SCORE_MAX for p in pred_nums) or not all(SCORE_MIN <= g <= SCORE_MAX for g in gt_nums):
        if REWARD_DEBUG:
            print(f"[GPU {current_device}] 分数超出范围 [{SCORE_MIN}, {SCORE_MAX}]")
        return format_reward_value

    # =========================
    # 四维答案奖励: 每维独立算, 取平均
    # =========================
    threshold = 0.7
    dim_rewards = []
    for i, (p, g) in enumerate(zip(pred_nums, gt_nums)):
        error = abs(p - g)
        if error < threshold:
            dim_rewards.append(1 + max(0.0, threshold - error))
        else:
            dim_rewards.append(0.0)

    answer_reward = sum(dim_rewards) / len(dim_rewards)

    reward = format_reward_value + answer_reward

    if REWARD_DEBUG:
        print(f"[GPU {current_device}] 格式正确")
        for i, name in enumerate(DIM_NAMES):
            print(f"   {name}: pred={pred_nums[i]:.2f} gt={gt_nums[i]:.2f} dim_reward={dim_rewards[i]:.3f}")
        print(f"   格式奖励 = {format_reward_value}")
        print(f"   答案奖励(四维平均) = {answer_reward:.3f}")
        print(f"   总奖励 = {reward:.3f}\n")

    return reward


def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = 0.1
) -> list[dict[str, float]]:
    """
    批量计算奖励。
    - overall = 格式奖励 + 四维平均答案奖励(+ 超长惩罚);
    - format = 格式奖励;
    - accuracy = 去掉格式后的四维平均答案奖励(+ 超长惩罚)。
    """
    scores = []
    reward_log_lines = []

    for inp in reward_inputs:
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", inp["response"])

        f_score = format_reward(response)
        a_score = accuracy_reward(response, inp["ground_truth"])

        response_len = inp.get("response_length", 0)
        overlong_penalty = 0.0
        if response_len > 500:
            overlong_penalty = -2.0

        scores.append({
            "overall": a_score + overlong_penalty,
            "format": f_score,
            "accuracy": a_score - f_score + overlong_penalty,
        })

        reward_log_lines.extend([
            f"response:{inp['response']}\n",
            f"ground_truth:{inp['ground_truth']}\n",
            f"response_length:{response_len}\n",
            f"overlong_penalty:{overlong_penalty}\n",
            f"overall:{scores[-1]['overall']}\n",
        ])

    file_path = "./EasyR1_rewards.txt"
    try:
        with open(file_path, "a", encoding="utf-8") as f:
            f.writelines(reward_log_lines)
    except Exception as e:
        print(f"写入文件失败: {e}")

    return scores
