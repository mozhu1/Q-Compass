#!/usr/bin/env python3
"""Convert RichHF all-dim test JSONL to a full-image 1--5 scoring protocol."""
import json, re, sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:3])
pat = re.compile(r"(Semantic Alignment|Aesthetic|Plausibility|Overall Impression) score:\s*([0-9.]+)")
prompt = (
    "<image>Evaluate this generated image using the original text prompt across four dimensions: "
    "Semantic Alignment (match to the prompt), Aesthetic (composition, color, and artistic quality), "
    "Plausibility (realism, coherence, and absence of artifacts), and Overall Impression (overall quality). "
    "Use a continuous score from 1.00 (extremely poor) to 5.00 (excellent), always with exactly two decimal places. "
    "Explain concise visual evidence, then end with exactly one tag in this format: "
    "<answer>Semantic Alignment score: X.XX; Aesthetic score: X.XX; Plausibility score: X.XX; "
    "Overall Impression score: X.XX</answer>. Do not output locations, points, boxes, masks, or heatmaps. "
    "Original generation prompt: "
)
count = 0
with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
    for line in fin:
        if not line.strip():
            continue
        row = json.loads(line)
        original_prompt = str(row["problem"]).split("Original generation prompt:", 1)[-1].strip()
        labels = {name: 1.0 + 4.0 * float(value) for name, value in pat.findall(row["answer"])}
        row["images"] = [row["images"][0]]
        row["problem"] = prompt + original_prompt
        row["answer"] = (
            f"<answer>Semantic Alignment score: {labels['Semantic Alignment']:.2f}; "
            f"Aesthetic score: {labels['Aesthetic']:.2f}; Plausibility score: {labels['Plausibility']:.2f}; "
            f"Overall Impression score: {labels['Overall Impression']:.2f}</answer>"
        )
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        count += 1
print(f"wrote {count} rows to {dst}")
