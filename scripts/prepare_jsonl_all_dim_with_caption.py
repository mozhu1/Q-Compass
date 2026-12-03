#!/usr/bin/env python3
"""Create a corrected four-dimensional, single-image RichHF JSONL dataset.

The labels JSONL is the authoritative source for the original generation caption.
Only the prompt text is rebuilt; images and the native 0--1 four-dimensional labels
remain unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / "datasets/RichHF-18K/labels"
OUT_DIR = ROOT / "datasets/RichHF-18K/jsonl_all_dim_original_caption"

PROMPT_PREFIX = (
    "<image>Given an original text prompt and an image generated from it, evaluate the image "
    "across the four complementary dimensions used by RichHF-18K and ImageDoctor: Semantic "
    "Alignment (how well the image corresponds to the prompt), Aesthetics (composition, color, "
    "and artistic quality), Plausibility (realism, coherence, and absence of artifacts), and "
    "Overall Impression (general subjective quality). Provide a score between 0.00 and 1.00 for "
    "each dimension. Explain the visual evidence, then end with exactly this format: "
    "<answer>Semantic Alignment score: X.XX; Aesthetic score: X.XX; Plausibility score: X.XX; "
    "Overall Impression score: X.XX</answer>. Do not output locations, points, boxes, masks, or "
    "heatmaps in this task.\nOriginal generation prompt: "
)


def main() -> None:
    out = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    split_rows: dict[str, list[dict]] = {}
    for split in ("train", "dev", "test"):
        source = LABEL_DIR / f"{split}.jsonl"
        rows: list[dict] = []
        with source.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                caption = str(record.get("caption") or "").strip()
                if not caption:
                    raise ValueError(f"Missing caption in {source}: {record.get('filename')}")
                image_path = str(record["image_path"])
                scores = record["scores_1_to_5"]
                # Convert the official 1--5 presentation back to the native normalized labels
                # used by the multidimensional RichHF task, preserving two-decimal labels.
                answer = (
                    f"<answer>Semantic Alignment score: {float(record['misalignment_score']):.2f}; "
                    f"Aesthetic score: {float(record['aesthetics_score']):.2f}; "
                    f"Plausibility score: {float(record['artifact_score']):.2f}; "
                    f"Overall Impression score: {float(record['overall_score']):.2f}</answer>"
                )
                rows.append({
                    "images": [image_path],
                    "problem": PROMPT_PREFIX + caption,
                    "answer": answer,
                })
        split_rows[split] = rows
        with (out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    all_rows = split_rows["train"] + split_rows["dev"] + split_rows["test"]
    with (out / "all.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    manifest = {
        "source_labels": str(LABEL_DIR),
        "purpose": "Corrected jsonl_all_dim: explicit original caption in every problem",
        "old_directory": str(ROOT / "datasets/RichHF-18K/jsonl_all_dim"),
        "split_counts": {key: len(value) for key, value in split_rows.items()},
        "total": len(all_rows),
        "input_images": "single original image only; no crops",
        "score_range": "native RichHF normalized [0, 1]",
        "dimensions": ["Semantic Alignment", "Aesthetic", "Plausibility", "Overall Impression"],
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
