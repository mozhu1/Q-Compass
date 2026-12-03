#!/usr/bin/env python3
"""RichHF-18K 定位辅助评分推理入口。

这不是“把伪影热力图直接输入模型”。真正送入 Qwen3-VL 的每条样本包含
每条样本包含一张原图，以及零到两张普通 RGB 区域图，顺序固定为：

  images[0] = 原始完整生成图
  images[1] = （可选）根据官方 artifact heatmap 从原图裁出的伪影检查区域
  images[2] = （可选）根据官方 misalignment heatmap 从原图裁出的图文失配检查区域

官方 heatmap 只用于离线确定裁剪框，模型看不到 heatmap、mask、框坐标或
热力图颜色。裁剪准备逻辑位于 scripts/prepare_richhf18k_region_crops.py：

  1. 取 heatmap 中不低于峰值 25% 的像素并求联合包围框；
  2. 将包围框映射到原始图像坐标；
  3. 四周增加 12.5% 上下文，并保证最小边长 128 像素；
  4. heatmap 全黑时不生成裁剪图，直接在 JSONL 中省略该图并在提示词中说明；
  5. 将存在的区域保存为 RGB PNG，并和原图一起写入 JSONL。

如需从官方标签重新生成三图 JSONL：

  python scripts/prepare_richhf18k_region_crops.py \
    --label-dir datasets/RichHF-18K/labels \
    --crop-dir datasets/RichHF-18K/region_crops \
    --jsonl-dir datasets/RichHF-18K/jsonl/multidimensional_region_crops \
    --workers 24

输入 JSONL 的必要格式：

  {
    "images": ["原图", "可选 artifact crop", "可选 misalignment crop"],
    "problem": "<image> 占位符数量与 images 数量一致、含四维评分协议和原始生成 prompt",
    "answer": "<answer>Semantic Alignment score: ...; ...</answer>"
  }

推理时，problem 会使用 examples/format_prompt/richhf_multidim.jinja 渲染，
其实际语义是：结合原图、伪影检查区域、图文失配检查区域以及原始生成
prompt，解释视觉证据，并输出 0.00--1.00 的 Semantic Alignment、Aesthetic、
Plausibility、Overall Impression 四个分数。回答必须以唯一的 <answer> 标签结尾。

输出：

  1. CSV：逐样本保存三张实际输入图路径、完整 prompt、原始回答、retry 记录、
     四维预测和解析状态；CSV 使用严格引用及控制字符转义。
  2. *_metrics.json：四个维度和宏平均的 PLCC/SRCC。
  3. *_metrics.md：同一指标的 Markdown 表格。

注意：测试阶段也使用人工定位 heatmap 生成的 crop，因此这是
ground-truth-localization-assisted scoring，不能当作只给原图的全自动 IQA。

示例：

  CUDA_VISIBLE_DEVICES=7 INFER_BATCH_SIZE=12 python infer_直接输入伪影图.py \
    /path/to/global_step_600/actor/lora_adapter

仅检查三图数据是否准备正确，不加载模型：

  python infer_直接输入伪影图.py --validate-only
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_JSONL = PROJECT_ROOT / "datasets/RichHF-18K/jsonl/multidimensional_region_crops_v2/test.jsonl"
DEFAULT_MODEL_PATH = Path(
    "/root/cz/lq/.cache/huggingface/hub/"
    "models--Qwen--Qwen3-VL-4B-Instruct/snapshots/"
    "ebb281ec70b05090aa6165b016eac8ec08e71b17"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/richhf18k_multidim_regioncrops_qwen3vl4b_best"
REQUIRED_PROMPT_MARKERS = ("Original generation prompt:",)
ANSWER_PATTERN = re.compile(
    r"<answer>\s*Semantic Alignment score:\s*[0-1](?:\.\d+)?;\s*"
    r"Aesthetic score:\s*[0-1](?:\.\d+)?;\s*"
    r"Plausibility score:\s*[0-1](?:\.\d+)?;\s*"
    r"Overall Impression score:\s*[0-1](?:\.\d+)?\s*</answer>",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Infer RichHF-18K scores from original plus available region crops."
    )
    parser.add_argument("lora_path", nargs="?", help="LoRA adapter directory; unnecessary with --validate-only")
    parser.add_argument("--input-jsonl", default=str(DEFAULT_INPUT_JSONL), help="Prepared three-image JSONL")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Qwen3-VL base model path")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="CSV and metric output directory")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("INFER_BATCH_SIZE", "12")),
        help="Per-GPU inference batch size",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate all JSONL rows and image paths, then exit without loading the model",
    )
    return parser.parse_args()


def role_path_is_valid(path: Path, markers: tuple[str, ...]) -> bool:
    parts = set(path.parts)
    return all(marker in parts for marker in markers)


def validate_example(example: dict[str, Any], source: Path, line_no: int) -> list[str]:
    errors: list[str] = []
    images = example.get("images")
    problem = example.get("problem")
    answer = example.get("answer")

    if not isinstance(images, list) or not 1 <= len(images) <= 3:
        return [f"{source}:{line_no}: expected 1 to 3 image paths"]
    if not isinstance(problem, str) or problem.count("<image>") != len(images):
        errors.append(
            f"{source}:{line_no}: problem must contain exactly {len(images)} <image> placeholders"
        )
    elif any(marker not in problem for marker in REQUIRED_PROMPT_MARKERS):
        errors.append(f"{source}:{line_no}: problem is missing the original generation prompt")
    if not isinstance(answer, str) or ANSWER_PATTERN.fullmatch(answer.strip()) is None:
        errors.append(f"{source}:{line_no}: answer does not follow the four-dimensional protocol")

    for index, image_text in enumerate(images):
        image_path = Path(str(image_text))
        if not image_path.is_file():
            errors.append(f"{source}:{line_no}: images[{index}] does not exist: {image_path}")
            continue
        if index == 0:
            markers = ("images",)
        elif "artifact" in image_path.parts:
            markers = ("artifact",)
            if "Artifact inspection crop:" not in str(problem):
                errors.append(f"{source}:{line_no}: artifact image is missing its prompt marker")
        elif "misalignment" in image_path.parts:
            markers = ("misalignment",)
            if "Text-image alignment inspection crop:" not in str(problem):
                errors.append(f"{source}:{line_no}: misalignment image is missing its prompt marker")
        else:
            markers = ()
        if markers and not role_path_is_valid(image_path, markers):
            errors.append(
                f"{source}:{line_no}: images[{index}] has the wrong role path; "
                f"expected path components {markers}: {image_path}"
            )
    return errors


def validate_dataset(path_text: str) -> tuple[int, list[str]]:
    source = Path(path_text).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {source}")

    count = 0
    errors: list[str] = []
    with source.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            count += 1
            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{source}:{line_no}: invalid JSON: {exc}")
                continue
            if not isinstance(example, dict):
                errors.append(f"{source}:{line_no}: each row must be a JSON object")
                continue
            errors.extend(validate_example(example, source, line_no))
    if count == 0:
        errors.append(f"{source}: dataset is empty")
    return count, errors


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    sample_count, errors = validate_dataset(args.input_jsonl)
    if errors:
        preview = "\n".join(errors[:20])
        suffix = f"\n... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(f"Localization-assisted dataset validation failed with {len(errors)} errors:\n{preview}{suffix}")
    print(f"Validated {sample_count} samples: original plus available region crops", flush=True)
    if args.validate_only:
        return

    if not args.lora_path:
        raise ValueError("lora_path is required unless --validate-only is used")
    lora_path = Path(args.lora_path).expanduser().resolve()
    if not (lora_path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Incomplete LoRA adapter: {lora_path}")

    # These values match training, so visual tokenization and the final Jinja prompt stay aligned.
    os.environ["INFER_BATCH_SIZE"] = str(args.batch_size)
    os.environ["INFER_OUTPUT_DIR"] = str(Path(args.output_dir).expanduser().resolve())
    os.environ.setdefault("INFER_MAX_PIXELS", "401408")
    os.environ.setdefault("INFER_MIN_PIXELS", "3000")
    os.environ.setdefault("INFER_DIRECT_STRICT", "1")

    # Import after environment setup; the core handles Qwen3-VL loading, LoRA, retry,
    # robust CSV persistence, distributed data parallel inference, and PLCC/SRCC reports.
    from inf_iqa_richhf18k_all_dim import infer

    output_csv = infer(str(Path(args.input_jsonl).resolve()), str(args.model_path), str(lora_path))
    print(f"Localization-assisted inference complete: {output_csv}", flush=True)


if __name__ == "__main__":
    main()
