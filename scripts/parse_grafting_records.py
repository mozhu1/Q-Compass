#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script to parse and display the API grafting records log file (api_grafting_records.jsonl).
"""

import os
import json
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Parse EasyR1 API Grafting Records")
    parser.add_argument(
        "--file",
        type=str,
        default="api_grafting_records.jsonl",
        help="Path to the api grafting records file (default: api_grafting_records.jsonl)"
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default="api_grafting_summary.md",
        help="Path to save the summary as Markdown (default: api_grafting_summary.md)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Limit the number of printed entries (default: 20)"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    if not os.path.exists(args.file):
        print(f"Log file not found at: {args.file}")
        print("Make sure training is running and has triggered the interception mechanism.")
        return

    records = []
    with open(args.file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line.strip()))
                
    total_records = len(records)
    print(f"Total API modifications recorded: {total_records}")
    
    if total_records == 0:
        return
        
    # Generate Markdown Summary
    md_lines = [
        "# API Grafting Modifications Summary Report\n",
        f"Total trajectory modifications: **{total_records}**\n",
        "| Step | Group | Sample | Ground Truth | Image Info |\n",
        "| :--- | :--- | :--- | :--- | :--- |\n"
    ]
    
    for idx, r in enumerate(records):
        step = r.get("global_step", "N/A")
        g_idx = r.get("group_idx", "N/A")
        s_idx = r.get("sample_idx", "N/A")
        gt = r.get("ground_truth_score", "N/A")
        img = r.get("image_info", "None")
        md_lines.append(f"| {step} | {g_idx} | {s_idx} | {gt} | `{img}` |\n")
        
    md_lines.append("\n## Sample Details (First 10)\n")
    for idx, r in enumerate(records[:10]):
        md_lines.append(f"### Example {idx + 1} (Step: {r.get('global_step')}, Group: {r.get('group_idx')}, GT Score: {r.get('ground_truth_score')})\n")
        md_lines.append(f"**Image info**: `{r.get('image_info')}`\n")
        md_lines.append("**Original Output**:\n")
        md_lines.append(f"```xml\n{r.get('original_output')}\n```\n")
        md_lines.append("**API Grafted Output**:\n")
        md_lines.append(f"```xml\n{r.get('api_modified_output')}\n```\n")
        md_lines.append("---\n")
        
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.writelines(md_lines)
        
    print(f"Summary report written to {args.output_md}")
    
    # Print the latest examples to terminal
    print("\n--- Latest Modifications (Up to 3) ---")
    for r in records[-3:]:
        print(f"\nStep: {r.get('global_step')} | Group: {r.get('group_idx')} | GT Score: {r.get('ground_truth_score')}")
        print(f"Image: {r.get('image_info')}")
        print(f"Original output: {r.get('original_output')[:150]}...")
        print(f"Grafted output: {r.get('api_modified_output')[:150]}...")

if __name__ == "__main__":
    main()
