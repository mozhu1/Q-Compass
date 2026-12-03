#!/usr/bin/env python3
"""Materialize RichHF-18K images into multi-task IQA JSONL splits (ImageDoctor-style protocol).

协议:一次训练多个任务(联合四维评分),维度顺序与 ImageDoctor 论文一致:
semantic alignment -> aesthetics -> plausibility -> overall。
本版本不加伪影定位(artifact/misalignment 热图)。
"""
from __future__ import annotations
import argparse, base64, hashlib, json, random
from pathlib import Path
import polars as pl

# 维度顺序与 ImageDoctor 论文一致: align -> aesth -> plau -> over
# 字段映射: semantic alignment <- misalignment_score; plausibility <- artifact_score
MULTITASK_PROMPT = (
    "<image>Given a caption and an image generated based on this caption, "
    "please analyze the provided image in detail.\n"
    "Caption: {caption}\n"
    "Evaluate the image across four dimensions in this exact order:\n"
    "1. Semantic Alignment: how accurately the image matches the caption, "
    "including requested subjects, attributes, relationships, and scene.\n"
    "2. Aesthetics: composition, visual harmony, color, lighting, style, and overall appeal.\n"
    "3. Plausibility: technical cleanliness, absence of distorted anatomy or geometry, "
    "duplicated objects, broken structure, unnatural textures, and rendering defects.\n"
    "4. Overall: holistic quality considering technical cleanliness, alignment, "
    "aesthetic appeal, coherence, and visible defects.\n"
    "For each dimension, explain the evidence for the rating, then give a score from 1.00 to 5.00.\n"
    "Provide your reasoning first, then output the four scores inside <answer> </answer> "
    "in the order given above, one per line, exactly in this format:\n"
    "<answer>Semantic Alignment: X.XX\nAesthetics: X.XX\nPlausibility: X.XX\nOverall: X.XX</answer>"
    "strictly in the order given above, one per line."
)

def score(v):
    return round(max(1.0, min(5.0, 1.0 + 4.0 * float(v))), 2)

def image_bytes(v):
    if isinstance(v, bytes): return v
    if isinstance(v, bytearray): return bytes(v)
    if isinstance(v, dict):
        raw = v.get("bytes")
        if isinstance(raw, str): return base64.b64decode(raw)
        if isinstance(raw, (bytes, bytearray)): return bytes(raw)
        if v.get("path"): return Path(v["path"]).read_bytes()
    raise TypeError(f"unsupported image value: {type(v)!r}")

def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

def make_answer(row):
    lines = [
        "Semantic Alignment: {:.2f}".format(score(row["misalignment_score"])),
        "Aesthetics: {:.2f}".format(score(row["aesthetics_score"])),
        "Plausibility: {:.2f}".format(score(row["artifact_score"])),
        "Overall: {:.2f}".format(score(row["overall_score"])),
    ]
    return "<answer>" + "\n".join(lines) + "</answer>"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--image-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260819)
    args = ap.parse_args()
    args.shard_dir = args.shard_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.image_dir = args.image_dir.expanduser().resolve()
    paths = sorted(args.shard_dir.glob("*.parquet"))
    if not paths: raise FileNotFoundError(args.shard_dir)
    rows = []
    for path in paths: rows.extend(pl.read_parquet(path).to_dicts())
    if len(rows) != 17760: raise RuntimeError(f"expected 17760 rows, found {len(rows)}")
    args.image_dir.mkdir(parents=True, exist_ok=True)
    materialized = []
    for row in rows:
        filename = str(row["filename"])
        target = args.image_dir / Path(filename).name
        if not target.exists(): target.write_bytes(image_bytes(row["image"]))
        if target.stat().st_size == 0: raise RuntimeError(f"empty image: {target}")
        materialized.append({"key": hashlib.sha1(filename.encode()).hexdigest(), "image": str(target), "row": row})
    random.Random(args.seed).shuffle(materialized)
    cut = round(len(materialized) * 0.8)
    parts = {
        "train": materialized[:cut],
        "test": materialized[cut:],
        "all": materialized,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "total": len(materialized),
        "train": len(parts["train"]),
        "test": len(parts["test"]),
        "seed": args.seed,
        "unique_images": len({x["row"]["filename"] for x in materialized}),
        "score_mapping": "1 + 4 * RichHF normalized score",
        "protocol": "multi-task joint four-dimension scoring, order: semantic alignment, aesthetics, plausibility, overall (ImageDoctor-style), no heatmap",
    }
    (args.output_dir / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split, items in parts.items():
        out = []
        for item in items:
            row = item["row"]
            prompt = MULTITASK_PROMPT.format(caption=str(row.get("caption") or ""))
            out.append({"images": [item["image"]], "problem": prompt, "answer": make_answer(row)})
        write(args.output_dir / f"{split}.jsonl", out)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))

if __name__ == "__main__": main()


# cd /root/cz/lq/Q-Compass-full/scripts

# python prepare_richhf18k多维度.py \
#   --shard-dir /root/cz/lq/Q-Compass-full/datasets/RichHF-18K/_downloads/richhf_18k_with_images \
#   --output-dir /root/cz/lq/Q-Compass-full/datasets/RichHF-18K/jsonl_all_dim \
#   --image-dir /root/cz/lq/Q-Compass-full/datasets/RichHF-18K/images \
#   --seed 20260819