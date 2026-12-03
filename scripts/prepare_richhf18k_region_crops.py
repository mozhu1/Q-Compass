#!/usr/bin/env python3
"""Build RichHF-18K localization-assisted inputs from official heatmaps.

Rows contain the original image plus only the annotated region crops that exist.
An empty heatmap is represented by omitting that crop, never by a fabricated
center crop or an empty path.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


SPLITS = {"train": 15810, "dev": 995, "test": 955}
def make_prompt(caption: str, has_artifact: bool, has_misalignment: bool) -> str:
    """Keep image placeholders and region descriptions synchronized per row."""
    parts = ["<image>Original generated image."]
    if has_artifact:
        parts.append(
            "<image>Artifact inspection crop: the human-localized visual artifact region."
        )
    else:
        parts.append(
            "No artifact region was annotated; assess visual artifacts from the original image."
        )
    if has_misalignment:
        parts.append(
            "<image>Text-image alignment inspection crop: the human-localized misalignment region."
        )
    else:
        parts.append(
            "No text-image misalignment region was annotated; assess alignment from the original image."
        )
    parts.append(
        "Given the available original image and inspection crops, evaluate the image across "
        "the four complementary dimensions used by RichHF-18K and ImageDoctor: Semantic "
        "Alignment (how well the image corresponds to the prompt), Aesthetics (composition, "
        "color, and artistic quality), Plausibility (realism, coherence, and absence of "
        "artifacts), and Overall Impression (general subjective quality). Provide a score "
        "between 0.00 and 1.00 for each dimension. Explain the visual evidence, then end "
        "with exactly this format: <answer>Semantic Alignment score: X.XX; Aesthetic score: "
        "X.XX; Plausibility score: X.XX; Overall Impression score: X.XX</answer>. Do not "
        "output locations, points, boxes, masks, or heatmaps in this task."
    )
    parts.append(f"Original generation prompt: {caption}")
    return "\n".join(parts)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def centered_box(width: int, height: int, fraction: float = 0.6) -> tuple[int, int, int, int]:
    crop_width = max(1, round(width * fraction))
    crop_height = max(1, round(height * fraction))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    return left, top, left + crop_width, top + crop_height


def expand_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    padding_fraction: float = 0.125,
    min_side: int = 128,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    box_width = right - left
    box_height = bottom - top
    target_width = min(width, max(min_side, math.ceil(box_width * (1 + 2 * padding_fraction))))
    target_height = min(height, max(min_side, math.ceil(box_height * (1 + 2 * padding_fraction))))
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    left = max(0, min(width - target_width, round(center_x - target_width / 2)))
    top = max(0, min(height - target_height, round(center_y - target_height / 2)))
    return left, top, left + target_width, top + target_height


def heatmap_box(
    heatmap: Image.Image, image_size: tuple[int, int]
) -> tuple[tuple[int, int, int, int] | None, bool]:
    values = np.asarray(heatmap.convert("L"))
    peak = int(values.max())
    width, height = image_size
    if peak == 0:
        return None, True

    threshold = max(1, math.ceil(peak * 0.25))
    y_indices, x_indices = np.where(values >= threshold)
    map_width, map_height = heatmap.size
    left = math.floor(int(x_indices.min()) * width / map_width)
    top = math.floor(int(y_indices.min()) * height / map_height)
    right = math.ceil((int(x_indices.max()) + 1) * width / map_width)
    bottom = math.ceil((int(y_indices.max()) + 1) * height / map_height)
    return expand_box((left, top, right, bottom), width, height), False


def materialize_crop(image: Image.Image, heatmap_path: Path, output_path: Path) -> bool:
    with Image.open(heatmap_path) as heatmap:
        box, empty = heatmap_box(heatmap, image.size)
    if box is None:
        output_path.unlink(missing_ok=True)
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.is_file():
        try:
            with Image.open(output_path) as existing:
                existing.verify()
            return True
        except (OSError, SyntaxError):
            pass
    temporary_path = output_path.with_name(f".{output_path.stem}.{os.getpid()}.tmp.png")
    image.crop(box).save(temporary_path, format="PNG", optimize=False)
    temporary_path.replace(output_path)
    return True


def score_answer(record: dict[str, Any]) -> str:
    return (
        f"<answer>Semantic Alignment score: {float(record['misalignment_score']):.2f}; "
        f"Aesthetic score: {float(record['aesthetics_score']):.2f}; "
        f"Plausibility score: {float(record['artifact_score']):.2f}; "
        f"Overall Impression score: {float(record['overall_score']):.2f}</answer>"
    )


def process_record(payload: tuple[str, dict[str, Any], str]) -> tuple[dict[str, Any], dict[str, int]]:
    split, record, crop_dir_text = payload
    crop_dir = Path(crop_dir_text)
    image_path = Path(record["image_path"])
    basename = image_path.name
    fallback_counts = {"artifact": 0, "misalignment": 0}
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        crop_paths = []
        has_region: dict[str, bool] = {}
        for kind in ("artifact", "misalignment"):
            output_path = crop_dir / kind / split / basename
            present = materialize_crop(image, Path(record[f"{kind}_map_path"]), output_path)
            has_region[kind] = present
            fallback_counts[kind] += int(not present)
            if present:
                crop_paths.append(str(output_path))
    row = {
        "images": [str(image_path), *crop_paths],
        "problem": make_prompt(
            record["caption"], has_region["artifact"], has_region["misalignment"]
        ),
        "answer": score_answer(record),
    }
    return row, fallback_counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--crop-dir", type=Path, required=True)
    parser.add_argument("--jsonl-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    label_dir = args.label_dir.resolve()
    crop_dir = args.crop_dir.resolve()
    jsonl_dir = args.jsonl_dir.resolve()
    manifest: dict[str, Any] = {
        "protocol": "RichHF-18K official split with optional ground-truth localization-assisted scoring",
        "inputs": ["original", "optional artifact_crop", "optional misalignment_crop"],
        "heatmap_threshold": "pixels >= 25% of each map's peak",
        "context_padding": 0.125,
        "minimum_crop_side_pixels": 128,
        "empty_heatmap_fallback": "omit crop and explain absence in prompt",
        "splits": {},
    }

    all_rows: list[dict[str, Any]] = []
    for split, expected_count in SPLITS.items():
        records = read_jsonl(label_dir / f"{split}.jsonl")
        if len(records) != expected_count:
            raise RuntimeError(f"Expected {expected_count} {split} records, found {len(records)}")

        rows: list[dict[str, Any]] = []
        fallback_counts = {"artifact": 0, "misalignment": 0}
        payloads = ((split, record, str(crop_dir)) for record in records)
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
            results = executor.map(process_record, payloads, chunksize=16)
            for index, (row, record_fallbacks) in enumerate(results, start=1):
                rows.append(row)
                for kind in fallback_counts:
                    fallback_counts[kind] += record_fallbacks[kind]
                if index % 1000 == 0:
                    print(f"{split}: {index}/{len(records)}", flush=True)

        write_jsonl(jsonl_dir / f"{split}.jsonl", rows)
        all_rows.extend(rows)
        manifest["splits"][split] = {
            "count": len(rows),
            "empty_artifact_heatmaps": fallback_counts["artifact"],
            "empty_misalignment_heatmaps": fallback_counts["misalignment"],
        }

    write_jsonl(jsonl_dir / "all.jsonl", all_rows)
    manifest["total"] = len(all_rows)
    (jsonl_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
