#!/usr/bin/env python3
"""Build Q-Compass KonIQ JSONL files from the IQA-T1 RL metadata split."""

import json
import re
from pathlib import Path


QCOMPASS_ROOT = Path(__file__).resolve().parents[1]
IQA_T1_ROOT = Path("/home/data1/lq/IQA-T1")
META_PATH = IQA_T1_ROOT / "dataset/KONIQ/metas/train_koniq_7k_rl.json"
TEST_SOURCE_PATH = Path(
    "/home/data1/lq/IQA_datasets/koniq/easyr1_deqa_deduction_reason_jsonl3/test.jsonl"
)
IMAGE_ROOT = IQA_T1_ROOT / "dataset/KONIQ"
KONIQ_ROOT = QCOMPASS_ROOT / "datasets/Koniq"
TEST_SOURCE_SCALE = 2.5  # source test labels are 0-10; target labels are 1-5

PROMPT = (
    "<image>Assume the role of a human expert and judge the perceptual quality "
    "of this natural image. Consider its overall visual quality, sharpness, "
    "noise level, blur, color fidelity, contrast, exposure, visible compression "
    "artifacts, and so on. In the reasoning section, do not merely describe the "
    "image content; instead, explain why the observed qualities and flaws support "
    "a low, medium, or high quality score. Provide a score from 1.00 to 5.00. "
    "The score must be a floating-point number with exactly two decimal places."
)


def build_entry(image_name: str, score: float) -> dict[str, object]:
    image_path = IMAGE_ROOT / "koniq" / image_name
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if not 1.0 <= score <= 5.0:
        raise ValueError(f"Score outside [1, 5] for {image_name}: {score}")
    return {
        "images": [str(image_path)],
        "problem": PROMPT,
        "answer": f"<answer>{score:.2f}</answer>",
    }


def main() -> None:
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    output = {"train": [], "test": []}
    train_names = set()
    for sample in metadata:
        image_name = Path(sample["images"][0]).name
        if image_name in train_names:
            raise ValueError(f"Duplicate IQA-T1 sample: {image_name}")
        train_names.add(image_name)
        score = float(sample["answer"])
        output["train"].append(build_entry(image_name, score))

    test_names = set()
    for line in TEST_SOURCE_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        image_name = Path(sample["images"][0]).name
        if image_name in test_names:
            raise ValueError(f"Duplicate test sample: {image_name}")
        if image_name in train_names:
            raise ValueError(f"Train/test overlap: {image_name}")
        test_names.add(image_name)
        match = re.search(r"<answer>\s*([-+]?\d+(?:\.\d+)?)\s*</answer>", sample["answer"])
        if match is None:
            raise ValueError(f"Cannot parse test score for {image_name}")
        source_score = float(match.group(1))
        score = 1.0 + source_score / TEST_SOURCE_SCALE
        output["test"].append(build_entry(image_name, score))

    for split, samples in output.items():
        path = KONIQ_ROOT / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in samples),
            encoding="utf-8",
        )
        print(f"{split}: {len(samples)} -> {path}")
    all_path = KONIQ_ROOT / "all.jsonl"
    all_samples = output["train"] + output["test"]
    all_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in all_samples),
        encoding="utf-8",
    )
    print(f"all: {len(all_samples)} -> {all_path}")
    print(
        f"train source: {META_PATH}; test source: {TEST_SOURCE_PATH}; "
        f"test conversion: score_1_5 = 1 + score_0_10 / {TEST_SOURCE_SCALE}"
    )


if __name__ == "__main__":
    main()
