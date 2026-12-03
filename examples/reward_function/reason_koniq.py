######给qwen3vl用，不知道为啥不输出think键了，那格式那我就不要think键了
#################### 离散奖励
import re
import os
from typing import Any
import torch

# Metadata
REWARD_NAME = "smooth_l1"
REWARD_TYPE = "batch"
SCORE_MIN = 1.0
SCORE_MAX = 5.0
REWARD_DEBUG = os.getenv("QCOMPASS_REWARD_DEBUG", "0") == "1"

# =========================
# 工具函数
# =========================
def _extract_and_validate_number(text: str):
    try:
        return float(text)
    except Exception:
        return None


# 支持整数、小数、正负数；要求 <answer> 中只能包裹一个分数（支持可选的 \boxed{} 格式以防万一）
_NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_FINAL_ANSWER_PATTERN = re.compile(
    rf"<answer>\s*(?:\\boxed\{{)?\s*({_NUMBER_PATTERN})\s*\}}?\s*</answer>\s*\Z",
    re.DOTALL
)


def _get_final_answer_match(response: str):
    """
    获取位于 response 最后的 <answer>score</answer>。
    要求：
    1. <answer>...</answer> 必须出现在整个输出最后；
    2. answer 内部必须是可解析的数字；
    3. 不再强制要求 <think>...</think>。
    """
    return _FINAL_ANSWER_PATTERN.search(response.strip())


def _check_format(response: str) -> bool:
    """
    新格式检查：
    - 不强制要求 <think> 标签；
    - 总输出长度必须 > 50；
    - 最后必须以 <answer>数字</answer> 结束；
    - 严禁包含俄文（西里尔字母）、中文（防止乱码）；
    - 严禁以 markdown 破损前缀（如 [c], [certainly]）开头。
    """
    response = response.strip()

    if len(response) <= 50:
        return False

    # 1. 拦截俄文 (西里尔字母范围: \u0400-\u04FF)
    if re.search(r'[\u0400-\u04FF]', response):
        return False

    # 2. 拦截中文 (范围: \u4e00-\u9fff)
    if re.search(r'[\u4e00-\u9fff]', response):
        return False

    # 3. 拦截常见的拼接破损前缀，如 [c] 或 [certainly]
    if response.startswith('[') and ']' in response[:20]:
        return False

    answer_match = _get_final_answer_match(response)
    if answer_match is None:
        return False

    return True


def format_reward(response: str) -> float:
    """
    格式奖励：
    只要总输出长度 > 50，且最后出现 <answer>数字</answer>，就算格式正确。
    不要求必须存在 <think> 标签。
    """
    return 1.0 if _check_format(response) else 0.0


def accuracy_reward(response: str, ground_truth: str) -> float:
    current_device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"

    # =========================
    # 格式检查
    # =========================
    format_ok = _check_format(response)
    format_reward_value = 1 if format_ok else 0

    # 如果格式不对，直接返回 0
    if not format_ok:
        reward = format_reward_value

        if REWARD_DEBUG:
            print(f"[GPU {current_device}] 格式错误")
            print(f"   模型输出 response: {response}")
            print(f"   答案文本 ground_truth: {ground_truth}")
            print(f"   格式要求: 总长度 > 50，且最后以 <answer>数字</answer> 结束")
            print(f"   格式奖励 = {format_reward_value}, 总奖励 reward = {reward}\n")

        return reward

    # =========================
    # 解析预测值
    # =========================
    pred_match = _get_final_answer_match(response)
    pred_text = pred_match.group(1).strip() if pred_match else ""
    pred_num = _extract_and_validate_number(pred_text)

    # =========================
    # 解析 ground truth
    # =========================
    gt_match = re.search(
        rf"<answer>\s*(?:\\boxed\{{)?\s*({_NUMBER_PATTERN})\s*\}}?\s*</answer>",
        ground_truth,
        re.DOTALL
    )
    gt_num = _extract_and_validate_number(gt_match.group(1).strip()) if gt_match else None

    if pred_num is None or gt_num is None:
        reward = format_reward_value

        if REWARD_DEBUG:
            print(f"[GPU {current_device}] 数值解析失败")
            print(f"   模型输出 response: {response}")
            print(f"   答案文本 ground_truth: {ground_truth}")
            print(f"   预测文本 pred_text = {pred_text}")
            print(f"   格式奖励 = {format_reward_value}, 总奖励 reward = {reward}\n")

        return reward

    if not (SCORE_MIN <= pred_num <= SCORE_MAX) or not (SCORE_MIN <= gt_num <= SCORE_MAX):
        if REWARD_DEBUG:
            print(f"[GPU {current_device}] 分数超出范围 [{SCORE_MIN}, {SCORE_MAX}]")
        return format_reward_value

    # =========================
    # 答案奖励
    # =========================
    error = abs(pred_num - gt_num)

    answer_reward = 0
    threshold = 0.7
    if error < threshold:
        answer_reward = 1 + max(0, threshold - error)

    # =========================
    # 总奖励：只包含格式奖励 + 答案奖励
    # =========================
    reward = format_reward_value + answer_reward

    if REWARD_DEBUG:
        print(f"[GPU {current_device}] 格式正确")
        print(f"   模型输出 response: {response}")
        print(f"   答案文本 ground_truth: {ground_truth}")
        print(f"   预测分数 pred_num = {pred_num:.4f}")
        print(f"   真实分数 gt_num = {gt_num:.4f}")
        print(f"   误差 error = {error:.4f}")
        print(f"   格式奖励 = {format_reward_value}")
        print(f"   答案奖励 answer_reward = {answer_reward:.3f}")
        print(f"   总奖励 reward = {reward:.3f}\n")

    return reward


def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = 0.1
) -> list[dict[str, float]]:
    """
    批量计算奖励，返回每条记录字典。
    注意：
    - format_weight 保留接口兼容性，当前总奖励中没有单独乘权重；
    - overall = 格式奖励 + 答案奖励；
    - accuracy = 去掉格式奖励后的答案奖励。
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
            "accuracy": a_score - f_score + overlong_penalty
        })

        reward_log_lines.extend([
            f"response:{inp['response']}\n",
            f"ground_truth:{inp['ground_truth']}\n",
            f"response_length:{response_len}\n",
            f"overlong_penalty:{overlong_penalty}\n",
            f"overall:{scores[-1]['overall']}\n",
        ])

    # One append per reward batch avoids hundreds of synchronous file opens.
    file_path = "./EasyR1_rewards.txt"
    try:
        with open(file_path, "a", encoding="utf-8") as f:
            f.writelines(reward_log_lines)
    except Exception as e:
        print(f"写入文件失败: {e}")

    return scores




# #################### 离散奖励
# import re
# import os
# from typing import Any
# import torch

# # Metadata
# REWARD_NAME = "smooth_l1"
# REWARD_TYPE = "batch"

# # =========================
# # 工具函数
# # =========================
# def _extract_and_validate_number(text: str):
#     try:
#         return float(text)
#     except Exception:
#         return None


# def format_reward(response: str) -> float:
#     """
#     格式检查：<think> 和 <answer> 存在，且 think 内容长度 >= 20 字符
#     """
#     think_matches = list(re.finditer(r'<think>(.*?)</think>', response, re.DOTALL))
#     answer_matches = list(re.finditer(r'<answer>(.*?)</answer>', response, re.DOTALL))

#     if len(think_matches) != 1 or len(answer_matches) != 1:
#         return 0.0

#     think_content = think_matches[0].group(1).strip()
#     if len(think_content) < 50:
#         return 0.0

#     answer = answer_matches[0]

#     # answer 必须在 think 外部
#     if answer.start() < think_matches[0].end() or (
#         answer.start() > think_matches[0].start()
#         and answer.end() < think_matches[0].end()
#     ):
#         return 0.0

#     return 1.0


# def accuracy_reward(response: str, ground_truth: str) -> float:
#     think_matches = list(re.finditer(r'<think>(.*?)</think>', response, re.DOTALL))
#     answer_matches = list(re.finditer(r'<answer>(.*?)</answer>', response, re.DOTALL))
#     current_device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"

#     # =========================
#     # 格式检查
#     # =========================
#     format_ok = True

#     if len(think_matches) != 1 or len(answer_matches) != 1:
#         format_ok = False
#     else:
#         think_content = think_matches[0].group(1).strip()

#         if len(think_content) < 20:
#             format_ok = False

#         answer = answer_matches[0]

#         # answer 必须在 think 外部
#         if answer.start() < think_matches[0].end() or (
#             answer.start() > think_matches[0].start()
#             and answer.end() < think_matches[0].end()
#         ):
#             format_ok = False

#     # 格式奖励
#     format_reward_value = 1 if format_ok else 0

#     # 如果格式不对，直接返回 0
#     if not format_ok:
#         reward = format_reward_value

#         print(f"[GPU {current_device}] ❌ 格式错误")
#         print(f"   模型输出 response: {response}")
#         print(f"   答案文本 ground_truth: {ground_truth}")
#         print(f"   格式奖励 = {format_reward_value}, 总奖励 reward = {reward}\n")

#         return reward

#     # =========================
#     # 解析预测值
#     # =========================
#     pred_text = answer_matches[0].group(1).strip()
#     pred_num = _extract_and_validate_number(pred_text)

#     # =========================
#     # 解析 ground truth
#     # =========================
#     gt_match = re.search(r'<answer>(.*?)</answer>', ground_truth, re.DOTALL)
#     gt_num = _extract_and_validate_number(gt_match.group(1).strip()) if gt_match else None

#     if pred_num is None or gt_num is None:
#         reward = format_reward_value

#         print(f"[GPU {current_device}] ❌ 数值解析失败")
#         print(f"   模型输出 response: {response}")
#         print(f"   答案文本 ground_truth: {ground_truth}")
#         print(f"   格式奖励 = {format_reward_value}, 总奖励 reward = {reward}\n")

#         return reward

#     # =========================
#     # 答案奖励
#     # =========================
#     error = abs(pred_num - gt_num)

#     answer_reward = 0
#     xxxxxxxxxx=0.7
#     if error < xxxxxxxxxx:
#         answer_reward = 1 + max(0, xxxxxxxxxx - error)

#     # =========================
#     # 总奖励：只包含格式奖励 + 答案奖励
#     # =========================
#     reward = format_reward_value + answer_reward

#     # 打印详细信息
#     print(f"[GPU {current_device}] ✅ 格式正确")
#     print(f"   模型输出 response: {response}")
#     print(f"   答案文本 ground_truth: {ground_truth}")
#     print(f"   预测分数 pred_num = {pred_num:.4f}")
#     print(f"   真实分数 gt_num = {gt_num:.4f}")
#     print(f"   误差 error = {error:.4f}")
#     print(f"   格式奖励 = {format_reward_value}")
#     print(f"   答案奖励 answer_reward = {answer_reward:.3f}")
#     print(f"   总奖励 reward = {reward:.3f}\n")

#     return reward


# def compute_score(
#     reward_inputs: list[dict[str, Any]],
#     format_weight: float = 0.1
# ) -> list[dict[str, float]]:
#     """
#     批量计算奖励，返回每条记录字典
#     """
#     scores = []

#     for inp in reward_inputs:
#         response = re.sub(r"\s*(<|>|/)\s*", r"\1", inp["response"])

#         f_score = format_reward(response)
#         a_score = accuracy_reward(response, inp["ground_truth"])

#         scores.append({
#             "overall": a_score,          # 总奖励 = 格式奖励 + 答案奖励
#             "format": f_score,           # 单独的格式奖励
#             "accuracy": a_score - f_score  # 去掉格式奖励后的答案奖励
#         })

#         # 写入文件
#         file_path = "/home/data1/lq/EasyR1_rewards.txt"

#         try:
#             os.makedirs(os.path.dirname(file_path), exist_ok=True)

#             with open(file_path, "a", encoding="utf-8") as f:
#                 f.write(f"response:{inp['response']}\n")
#                 f.write(f"ground_truth:{inp['ground_truth']}\n")
#                 f.write(f"overall:{scores[-1]['overall']}\n")

#         except Exception as e:
#             print(f"写入文件失败: {e}")

#     return scores









# # #################### 离散奖励
# # import re
# # import os
# # from typing import Any
# # import torch

# # # Metadata
# # REWARD_NAME = "smooth_l1"
# # REWARD_TYPE = "batch"

# # # =========================
# # # 工具函数
# # # =========================
# # def _extract_and_validate_number(text: str):
# #     try:
# #         return float(text)
# #     except Exception:
# #         return None

# # def format_reward(response: str) -> float:
# #     """
# #     格式检查：<think> 和 <answer> 存在，且 think 内容长度 >= 20 字符
# #     """
# #     think_matches = list(re.finditer(r'<think>(.*?)</think>', response, re.DOTALL))
# #     answer_matches = list(re.finditer(r'<answer>(.*?)</answer>', response, re.DOTALL))
# #     if len(think_matches) != 1 or len(answer_matches) != 1:
# #         return 0.0
# #     think_content = think_matches[0].group(1).strip()
# #     if len(think_content) < 20:
# #         return 0.0
# #     answer = answer_matches[0]
# #     # answer 必须在 think 外部
# #     if answer.start() < think_matches[0].end() or (answer.start() > think_matches[0].start() and answer.end() < think_matches[0].end()):
# #         return 0.0
# #     return 1.0

# # def accuracy_reward(response: str, ground_truth: str) -> float:
# #     think_matches = list(re.finditer(r'<think>(.*?)</think>', response, re.DOTALL))
# #     answer_matches = list(re.finditer(r'<answer>(.*?)</answer>', response, re.DOTALL))
# #     current_device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"

# #     # 检查格式
# #     format_ok = True
# #     if len(think_matches) != 1 or len(answer_matches) != 1:
# #         format_ok = False
# #     else:
# #         think_content = think_matches[0].group(1).strip()
# #         if len(think_content) < 20:
# #             format_ok = False
# #         answer = answer_matches[0]
# #         if answer.start() < think_matches[0].end() or (answer.start() > think_matches[0].start() and answer.end() < think_matches[0].end()):
# #             format_ok = False

# #     # 格式奖励
# #     format_reward_value = 1 if format_ok else 0

# #     # 如果格式不对，直接返回格式奖励（0）即可
# #     if not format_ok:
# #         reward = format_reward_value
# #         print(f"[GPU {current_device}] ❌ 格式错误")
# #         print(f"   模型输出 response: {response}")
# #         print(f"   答案文本 ground_truth: {ground_truth}")
# #         print(f"   格式奖励 = {format_reward_value}, 总奖励 reward = {reward}\n")
# #         return reward

# #     # 解析预测值
# #     pred_text = answer_matches[0].group(1).strip()
# #     pred_num = _extract_and_validate_number(pred_text)

# #     # Deduction
# #     deduction_floats = re.findall(r'Deduction:\[(\d+\.?\d*)\]', think_content)
# #     deduction_reference = 10 - sum([float(x) for x in deduction_floats]) if deduction_floats else None

# #     # 解析 ground truth
# #     gt_match = re.search(r'<answer>(.*?)</answer>', ground_truth, re.DOTALL)
# #     gt_num = _extract_and_validate_number(gt_match.group(1).strip()) if gt_match else None

# #     if pred_num is None or gt_num is None:
# #         reward = format_reward_value
# #         print(f"[GPU {current_device}] ❌ 数值解析失败")
# #         print(f"   模型输出 response: {response}")
# #         print(f"   答案文本 ground_truth: {ground_truth}")
# #         print(f"   格式奖励 = {format_reward_value}, 总奖励 reward = {reward}\n")
# #         return reward

# #     # =========================
# #     # 答案奖励
# #     # =========================
# #     error = abs(pred_num - gt_num)
# #     answer_reward = 0
# #     if error < 0.7:
# #         answer_reward = 1 + max(0, 0.7 - error)

# #     # =========================
# #     # Deduction 奖励
# #     # =========================
# #     deduction_reward = 0
# #     if deduction_reference is not None and abs(pred_num - deduction_reference) < 0.5:
# #         deduction_reward = 0.5

# #     # =========================
# #     # 总奖励
# #     # =========================
# #     reward = format_reward_value + answer_reward + deduction_reward

# #     # 打印详细信息
# #     print(f"[GPU {current_device}] ✅ 格式正确")
# #     print(f"   模型输出 response: {response}")
# #     print(f"   答案文本 ground_truth: {ground_truth}")
# #     print(f"   格式奖励 = {format_reward_value}")
# #     print(f"   答案奖励 answer_reward = {answer_reward:.3f}")
# #     print(f"   Deduction 奖励 deduction_reward = {deduction_reward:.3f}")
# #     print(f"   总奖励 reward = {reward:.3f}\n")

# #     return reward

# # def compute_score(reward_inputs: list[dict[str, Any]], format_weight: float = 0.1) -> list[dict[str, float]]:
# #     """
# #     批量计算奖励，返回每条记录字典
# #     """
# #     scores = []
# #     for inp in reward_inputs:
# #         response = re.sub(r"\s*(<|>|/)\s*", r"\1", inp["response"])
# #         f_score = format_reward(response)
# #         a_score = accuracy_reward(response, inp["ground_truth"])
# #         scores.append({
# #             "overall": a_score,   # accuracy_reward 已经包含答案+Deduction+格式奖励
# #             "format": f_score,
# #             "accuracy": a_score - f_score  # 去掉格式奖励部分，方便分析
# #         })

# #         # 写入文件
# #         file_path = "/home/data1/lq/EasyR1_rewards.txt"
# #         try:
# #             os.makedirs(os.path.dirname(file_path), exist_ok=True)
# #             with open(file_path, "a", encoding="utf-8") as f:
# #                 f.write(f"response:{inp['response']}\n")
# #                 f.write(f"ground_truth:{inp['ground_truth']}\n")
# #                 f.write(f"overall:{scores[-1]['overall']}\n")
# #         except Exception as e:
# #             print(f"写入文件失败: {e}")

# #     return scores
