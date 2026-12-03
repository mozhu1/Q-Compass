#!/usr/bin/env python3
"""Materialize RichHF-18K images, labels, heatmaps, and Q-Compass JSONL."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl


OFFICIAL_SPLITS = {
    "train": ("train-*.parquet", 15810),
    "dev": ("validation-*.parquet", 995),
    "test": ("test-*.parquet", 955),
}

SCORE_COLUMNS = {
    "aesthetics": "aesthetics_score",
    "artifact": "artifact_score",
    "misalignment": "misalignment_score",
    "overall": "overall_score",
}

TASK_PROMPTS = {
    "aesthetics": (
        "<image>Judge the aesthetic quality of this generated image in the context of its "
        "original generation prompt.\nOriginal generation prompt: {caption}\nConsider "
        "composition, visual harmony, color, lighting, style, and overall appeal. Explain "
        "the evidence for the rating, then provide a score from 1.00 to 5.00, where 1.00 is "
        "very unattractive and 5.00 is exceptionally appealing. Output only your reasoning "
        "followed by <answer>score</answer>."
    ),
    "artifact": (
        "<image>Judge the technical cleanliness and plausibility of this generated image in "
        "the context of its original generation prompt.\nOriginal generation prompt: "
        "{caption}\nLook for distorted anatomy or geometry, duplicated objects, broken "
        "structure, unnatural textures, rendering defects, noise, and other visual "
        "artifacts. Explain the evidence for the rating, then provide a score from 1.00 to "
        "5.00. A higher score means fewer artifacts and a more coherent, plausible image. "
        "Output only your reasoning followed by <answer>score</answer>."
    ),
    "misalignment": (
        "<image>Judge how accurately this image matches its original generation prompt.\n"
        "Original generation prompt: {caption}\nConsider whether the requested subjects, "
        "attributes, relationships, and scene are present and correctly depicted. Explain "
        "the evidence for the rating, then provide a score from 1.00 to 5.00, where 5.00 "
        "means excellent text-image alignment. Output only your reasoning followed by "
        "<answer>score</answer>."
    ),
    "overall": (
        "<image>Judge the overall quality of this generated image in the context of its "
        "original generation prompt.\nOriginal generation prompt: {caption}\nConsider "
        "technical cleanliness and plausibility, text-image alignment, aesthetic appeal, "
        "coherence, composition, and visible defects. Explain the evidence for the rating, "
        "then provide a score from 1.00 to 5.00, where 1.00 is very poor and 5.00 is "
        "excellent. Output only your reasoning followed by <answer>score</answer>."
    ),
}

MULTIDIMENSIONAL_PROMPT = (
    "<image>Given an original text prompt and an image generated from it, evaluate the image "
    "across the four complementary dimensions used by RichHF-18K and ImageDoctor: Semantic "
    "Alignment (how well the image corresponds to the prompt), Aesthetics (composition, "
    "color, and artistic quality), Plausibility (realism, coherence, and absence of "
    "artifacts), and Overall Impression (general subjective quality). Provide a score "
    "between 0.00 and 1.00 for each dimension. Explain the visual evidence, then end "
    "with exactly this format: <answer>Semantic Alignment score: X.XX; Aesthetic score: "
    "X.XX; Plausibility score: X.XX; Overall Impression score: X.XX</answer>. Do not output "
    "locations, points, boxes, masks, or heatmaps in this task.\nOriginal generation prompt: "
    "{caption}"
)


def qcompass_score(value: Any) -> float:
    return round(max(1.0, min(5.0, 1.0 + 4.0 * float(value))), 2)


def normalized_score(value: Any) -> float:
    return round(max(0.0, min(1.0, float(value))), 2)


def binary_value(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, dict):
        raw = value.get("bytes")
        if isinstance(raw, str):
            return base64.b64decode(raw)
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw)
        if value.get("path"):
            return Path(value["path"]).read_bytes()
    raise TypeError(f"Unsupported binary value: {type(value)!r}")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_official_splits(shard_dir: Path) -> dict[str, list[dict[str, Any]]]:
    splits: dict[str, list[dict[str, Any]]] = {}
    for split, (pattern, expected_count) in OFFICIAL_SPLITS.items():
        paths = sorted(shard_dir.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"No shards matching {pattern!r} under {shard_dir}")
        rows: list[dict[str, Any]] = []
        for path in paths:
            rows.extend(pl.read_parquet(path).to_dicts())
        if len(rows) != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} rows for official {split} split, found {len(rows)}"
            )
        splits[split] = rows
    return splits


def materialize_record(
    row: dict[str, Any],
    split: str,
    image_dir: Path,
    label_dir: Path,
) -> dict[str, Any]:
    filename = str(row["filename"])
    basename = Path(filename).name
    image_path = image_dir / basename
    if not image_path.exists():
        image_path.write_bytes(binary_value(row["image"]))
    if image_path.stat().st_size == 0:
        raise RuntimeError(f"Empty image: {image_path}")

    map_paths = {}
    for label_name, source_column in (
        ("artifact", "artifact_map"),
        ("misalignment", "misalignment_map"),
    ):
        map_path = label_dir / "heatmaps" / label_name / split / basename
        map_path.parent.mkdir(parents=True, exist_ok=True)
        map_bytes = binary_value(row[source_column])
        if not map_path.exists() or map_path.stat().st_size != len(map_bytes):
            map_path.write_bytes(map_bytes)
        if map_path.stat().st_size == 0:
            raise RuntimeError(f"Empty heatmap: {map_path}")
        map_paths[label_name] = str(map_path)

    token_labels = row.get("prompt_misalignment_label") or []
    if isinstance(token_labels, str):
        token_labels = [int(value) for value in token_labels.split()]
    else:
        token_labels = [int(value) for value in token_labels]

    raw_scores = {
        task: float(row[column]) for task, column in SCORE_COLUMNS.items()
    }
    scores_1_to_5 = {
        task: qcompass_score(value) for task, value in raw_scores.items()
    }
    return {
        "split": split,
        "filename": filename,
        "image_path": str(image_path),
        "caption": str(row.get("caption") or ""),
        "aesthetics_score": raw_scores["aesthetics"],
        "artifact_score": raw_scores["artifact"],
        "misalignment_score": raw_scores["misalignment"],
        "overall_score": raw_scores["overall"],
        "scores_1_to_5": scores_1_to_5,
        "artifact_map_path": map_paths["artifact"],
        "misalignment_map_path": map_paths["misalignment"],
        "prompt_misalignment_label": token_labels,
    }


def scalar_row(record: dict[str, Any], task: str) -> dict[str, Any]:
    prompt = TASK_PROMPTS[task].format(caption=record["caption"])
    value = record["scores_1_to_5"][task]
    return {
        "images": [record["image_path"]],
        "problem": prompt,
        "answer": f"<answer>{value:.2f}</answer>",
    }


def multidimensional_row(record: dict[str, Any]) -> dict[str, Any]:
    semantic = normalized_score(record["misalignment_score"])
    aesthetic = normalized_score(record["aesthetics_score"])
    plausibility = normalized_score(record["artifact_score"])
    overall = normalized_score(record["overall_score"])
    answer = (
        f"<answer>Semantic Alignment score: {semantic:.2f}; "
        f"Aesthetic score: {aesthetic:.2f}; "
        f"Plausibility score: {plausibility:.2f}; "
        f"Overall Impression score: {overall:.2f}</answer>"
    )
    return {
        "images": [record["image_path"]],
        "problem": MULTIDIMENSIONAL_PROMPT.format(caption=record["caption"]),
        "answer": answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--official-tfrecord-dir", type=Path)
    parser.add_argument("--compat-multidimensional-dir", type=Path)
    args = parser.parse_args()

    shard_dir = args.shard_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    image_dir = args.image_dir.expanduser().resolve()
    label_dir = args.label_dir.expanduser().resolve()
    compat_multidimensional_dir = (
        args.compat_multidimensional_dir.expanduser().resolve()
        if args.compat_multidimensional_dir
        else None
    )
    image_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    source_splits = load_official_splits(shard_dir)
    records_by_split: dict[str, list[dict[str, Any]]] = {}
    seen_filenames: set[str] = set()
    for split, rows in source_splits.items():
        records = [
            materialize_record(row, split, image_dir, label_dir) for row in rows
        ]
        filenames = {record["filename"] for record in records}
        if len(filenames) != len(records):
            raise RuntimeError(f"Duplicate filenames in {split} split")
        if seen_filenames.intersection(filenames):
            raise RuntimeError(f"Cross-split filename overlap detected in {split}")
        seen_filenames.update(filenames)
        records_by_split[split] = records

    records_by_split["all"] = [
        record
        for split in ("train", "dev", "test")
        for record in records_by_split[split]
    ]

    for split, records in records_by_split.items():
        write_jsonl(label_dir / f"{split}.jsonl", records)
        for task in SCORE_COLUMNS:
            write_jsonl(
                output_dir / task / f"{split}.jsonl",
                [scalar_row(record, task) for record in records],
            )
        multidimensional_rows = [multidimensional_row(record) for record in records]
        write_jsonl(
            output_dir / "multidimensional" / f"{split}.jsonl",
            multidimensional_rows,
        )
        if compat_multidimensional_dir:
            write_jsonl(
                compat_multidimensional_dir / f"{split}.jsonl",
                multidimensional_rows,
            )

    tfrecord_hashes = {}
    if args.official_tfrecord_dir:
        tfrecord_dir = args.official_tfrecord_dir.expanduser().resolve()
        for split, filename in (
            ("train", "train.tfrecord"),
            ("dev", "dev.tfrecord"),
            ("test", "test.tfrecord"),
        ):
            path = tfrecord_dir / filename
            if not path.is_file() or path.stat().st_size < 1024:
                raise FileNotFoundError(f"Official TFRecord missing or invalid: {path}")
            tfrecord_hashes[split] = {"path": str(path), "sha256": sha256(path)}

    manifest = {
        "split_protocol": "RichHF-18K official train/dev/test split used by ImageDoctor",
        "splits": {split: len(records_by_split[split]) for split in ("train", "dev", "test")},
        "total": len(records_by_split["all"]),
        "unique_images": len(seen_filenames),
        "scalar_score_mapping": "1 + 4 * RichHF normalized score",
        "multidimensional_score_range": "native RichHF normalized [0, 1]",
        "multidimensional_output_order": [
            "Semantic Alignment",
            "Aesthetic",
            "Plausibility",
            "Overall Impression",
        ],
        "localization_supervision_in_multidimensional_task": False,
        "full_labels": [
            "artifact_map",
            "misalignment_map",
            "prompt_misalignment_label",
            "four normalized scores",
        ],
        "imagedoctor_public_stage1_reference_count": 15777,
        "official_tfrecords": tfrecord_hashes,
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if compat_multidimensional_dir:
        compat_manifest = dict(manifest)
        compat_manifest["canonical_path"] = str(output_dir / "multidimensional")
        (compat_multidimensional_dir / "split_manifest.json").write_text(
            json.dumps(compat_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
