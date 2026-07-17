import argparse
import csv
import json
import os
import re
import time
from datetime import datetime
from typing import Any, Optional

import torch
import torch.distributed as dist
from jinja2 import Template
from PIL import Image
from scipy.stats import kendalltau, pearsonr, spearmanr

DEFAULT_MODEL_NAME = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_INPUT_JSONL_PATH = "/home/data1/lq/IQA_datasets/aigiqa30k/easy_r1_prompt2/val.jsonl"
DEFAULT_FORMAT_PROMPT_PATH = "/home/data1/lq/EasyR1/examples/format_prompt/koniq.jinja"
DEFAULT_OUTPUT_CSV_PATH = "./qwen3vl4b_out/output_qwen3vl4b_self_distill.csv"
DEFAULT_LORA_CKPT_PATH = (
    "/home/data1/lq/ZhangXJ/EasyR1_LQ/checkpoints/agiqa20k_3b_congtouxun_resample_prompt2_qwen3vl4b/aigiqa30k_self_distill/global_step_195/actor/lora_adapter"
)
DEFAULT_BATCH_SIZE = 8
DEFAULT_MAX_NEW_TOKENS = 4096
DEFAULT_LOG_RESPONSE_CHARS = 400

ANSWER_PATTERN = re.compile(r"<answer>\s*([+-]?\d+(?:\.\d+)?)\s*</answer>", re.DOTALL)
NUMBER_PATTERN = re.compile(r"[+-]?\d+(?:\.\d+)?")

# ================= 修改点 1：在表头中追加 full_response 列 =================
RESULT_COLUMNS = ["image_name", "image_path", "prompt", "label_score", "pred_score", "full_response"]


def log(message: str) -> None:
    rank = int(os.environ.get("RANK", 0))
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}][Rank {rank}] {message}", flush=True)


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}m{rest:.1f}s"


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def summarize_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    text = text.replace("\n", "\\n")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen3-VL multi-GPU inference on EasyR1-style AIGIQA JSONL data.")
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--input_jsonl", default=DEFAULT_INPUT_JSONL_PATH)
    parser.add_argument("--format_prompt", default=DEFAULT_FORMAT_PROMPT_PATH)
    parser.add_argument("--output_csv", default=DEFAULT_OUTPUT_CSV_PATH)
    parser.add_argument("--lora_ckpt_path", default=DEFAULT_LORA_CKPT_PATH)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--log_response_chars", type=int, default=DEFAULT_LOG_RESPONSE_CHARS)
    return parser.parse_args()


def load_format_prompt(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return f.read()


def load_jsonl(path: str) -> list[dict[str, Any]]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc

            for key in ["problem", "images", "answer"]:
                if key not in example:
                    raise KeyError(f"Missing key '{key}' at {path}:{line_no}")
            examples.append(example)
    return examples


def extract_score(text: Any) -> tuple[Optional[float], str]:
    if text is None:
        return None, "none"
    text = str(text)
    match = ANSWER_PATTERN.search(text)
    if match:
        return float(match.group(1)), "answer"
    match = NUMBER_PATTERN.search(text)
    if match:
        return float(match.group(0)), "number_fallback"
    return None, "none"


def build_messages(example: dict[str, Any], format_prompt: Optional[str]) -> list[dict[str, Any]]:
    prompt_str = get_prompt_text(example, format_prompt)
    if "images" in example and example["images"]:
        content_list = []
        for i, content in enumerate(prompt_str.split("<image>")):
            if i != 0:
                content_list.append({"type": "image"})
            if content:
                content_list.append({"type": "text", "text": content})
        return [{"role": "user", "content": content_list}]
    return [{"role": "user", "content": prompt_str}]


def load_images(image_paths: list[str]) -> list[Image.Image]:
    images = []
    for image_path in image_paths:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        images.append(Image.open(image_path).convert("RGB"))
    return images


def load_lora_adapter(model: torch.nn.Module, lora_ckpt_path: str) -> torch.nn.Module:
    if not lora_ckpt_path:
        log("LoRA checkpoint path is empty. Use base model only.")
        return model

    log(f"LoRA checkpoint path: {lora_ckpt_path}")
    if not os.path.exists(lora_ckpt_path):
        raise FileNotFoundError(f"LoRA checkpoint path not found: {lora_ckpt_path}")

    start_time = time.perf_counter()
    from peft import PeftModel
    log(f"peft imported in {format_seconds(time.perf_counter() - start_time)}.")

    start_time = time.perf_counter()
    log("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(model, lora_ckpt_path, is_trainable=False).eval()
    log(f"LoRA adapter loaded in {format_seconds(time.perf_counter() - start_time)}.")
    return model


def get_first_parameter_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def log_device_info(model: torch.nn.Module) -> None:
    try:
        log(f"Model Parameter Device: {get_first_parameter_device(model)}")
    except StopIteration:
        log("Model has no parameters.")


def get_qwen_responses_batch(
    examples: list[dict[str, Any]],
    processor: Any,
    model: torch.nn.Module,
    format_prompt: Optional[str],
    max_new_tokens: int,
    batch_label: str,
) -> list[str]:
    batch_start = time.perf_counter()
    texts = []
    batch_images = []

    for example in examples:
        messages = build_messages(example, format_prompt)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        texts.append(text)
        batch_images.extend(load_images(example.get("images", [])))

    inputs = processor(
        text=texts,
        images=batch_images or None,
        padding=True,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(get_first_parameter_device(model))

    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    sync_cuda()

    input_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[:, input_len:]
    
    # ================= 修改点 2：保留 Special Tokens 以防把 <think> 滤掉 =================
    # 设为 False 确保拿到完整的 <think>...</think> 结构
    responses = processor.batch_decode(generated_ids, skip_special_tokens=False)
    
    # 过滤掉末尾可能自带的系统级/Chat级控制字符（如 <|im_end|>, <|endoftext|>），保持干净
    cleaned_responses = []
    for res in responses:
        for stop_token in ["<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|end|>", "<|pad|>"]:
            res = res.replace(stop_token, "")
        cleaned_responses.append(res.strip())
        
    return cleaned_responses


def get_image_path(example: dict[str, Any]) -> str:
    images = example.get("images", [])
    return str(images[0]) if images else ""


def get_image_name(image_path: str) -> str:
    return os.path.basename(image_path)


def get_prompt_text(example: dict[str, Any], format_prompt: Optional[str]) -> str:
    prompt_str = str(example["problem"])
    if format_prompt:
        prompt_template = Template(format_prompt.strip())
        prompt_str = prompt_template.render(content=prompt_str)
    return prompt_str


def get_existing_fieldnames(output_csv: str) -> Optional[list[str]]:
    if not os.path.exists(output_csv) or os.path.getsize(output_csv) == 0:
        return None
    with open(output_csv, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            fieldnames = next(reader)
        except StopIteration:
            return None
    return fieldnames or None


def get_output_fieldnames(output_csv: str) -> list[str]:
    existing_fieldnames = get_existing_fieldnames(output_csv)
    if existing_fieldnames:
        return existing_fieldnames
    return RESULT_COLUMNS


# ================= 修改点 3：让结果生成映射支持 full_response 字段 =================
def result_row_for_output(
    example: dict[str, Any],
    format_prompt: Optional[str],
    pred_score: Optional[float],
    full_response: str,  # 传入完整的模型输出
) -> dict[str, Any]:
    image_path = get_image_path(example)
    label_score, _ = extract_score(example.get("answer"))
    prompt = get_prompt_text(example, format_prompt)

    return {
        "image_name": get_image_name(image_path),
        "image_path": image_path,
        "prompt": prompt,
        "label_score": label_score,
        "pred_score": pred_score,
        "full_response": full_response,  # 成功保存包含 think 的完整内容
        "image": image_path,
        "problem": prompt,
        "ground_truth": example.get("answer"),
        "gt_score": label_score,
        "dist_img": get_image_name(image_path),
        "dmos": label_score,
        "qwen_score": pred_score,
    }


def append_result_row(output_csv: str, row: dict[str, Any]) -> None:
    file_exists = os.path.exists(output_csv) and os.path.getsize(output_csv) > 0
    fieldnames = get_output_fieldnames(output_csv)

    with open(output_csv, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
            quoting=csv.QUOTE_ALL,
            lineterminator="\n",
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def iter_output_rows(output_csv: str) -> list[dict[str, Any]]:
    if not os.path.exists(output_csv):
        return []
    try:
        with open(output_csv, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except Exception as exc:
        return []


def get_processed_image_keys(output_csv: str, rank: int) -> set[str]:
    processed = set()
    for path in [output_csv, f"{output_csv}.rank_{rank}"]:
        for row in iter_output_rows(path):
            image_path = row.get("image_path") or row.get("image") or ""
            image_name = row.get("image_name") or row.get("dist_img") or get_image_name(image_path)
            pred_value = row.get("pred_score") or row.get("qwen_score")
            if pred_value not in (None, ""):
                if image_path: processed.add(str(image_path))
                if image_name: processed.add(str(image_name))
    return processed


def load_metric_scores(output_csv: str) -> tuple[list[float], list[float]]:
    preds, labels = [], []
    for row in iter_output_rows(output_csv):
        pred_score, _ = extract_score(row.get("pred_score") or row.get("qwen_score"))
        label_score, _ = extract_score(
            row.get("label_score") or row.get("gt_score") or row.get("dmos") or row.get("ground_truth")
        )
        if pred_score is None or label_score is None:
            continue
        preds.append(pred_score)
        labels.append(label_score)
    return preds, labels


def main() -> None:
    run_start = time.perf_counter()
    args = parse_args()

    if "RANK" in os.environ:
        dist.init_process_group("nccl", init_method="env://")
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
    else:
        rank, world_size, local_rank = 0, 1, 0

    if rank == 0:
        os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
        log(f"Distributed Setup: World Size = {world_size}")
        log(f"Model: {args.model_name} | Batch size per GPU: {args.batch_size}")

    rank_csv_path = f"{args.output_csv}.rank_{rank}" if world_size > 1 else args.output_csv

    format_prompt = load_format_prompt(args.format_prompt)
    all_examples = load_jsonl(args.input_jsonl)
    
    processed_images = get_processed_image_keys(args.output_csv, rank)
    unprocessed_examples = [
        ex for ex in all_examples
        if get_image_path(ex) not in processed_images and get_image_name(get_image_path(ex)) not in processed_images
    ]

    if world_size > 1:
        examples_to_process = unprocessed_examples[rank::world_size]
    else:
        examples_to_process = unprocessed_examples

    log(f"Assigned {len(examples_to_process)} / {len(all_examples)} samples to this GPU.")

    if len(examples_to_process) > 0:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        
        log(f"Loading base model to cuda:{local_rank}...")
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_name,
            torch_dtype="auto",
            device_map={"": local_rank},  
            trust_remote_code=True,
        ).eval()
        
        model = load_lora_adapter(model, args.lora_ckpt_path)
        processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.padding_side = "left" 

        log_device_info(model)

        total_batches = (len(examples_to_process) - 1) // args.batch_size + 1
        for batch_idx in range(0, len(examples_to_process), args.batch_size):
            b_start = time.perf_counter()
            chunk = examples_to_process[batch_idx : batch_idx + args.batch_size]
            
            valid_chunk = []
            for ex in chunk:
                if all(os.path.exists(p) for p in ex.get("images", [])):
                    valid_chunk.append(ex)
                else:
                    log(f"Skipping sample due to missing image files: {ex.get('images')}")

            if not valid_chunk:
                continue

            batch_label = f"[Batch {batch_idx // args.batch_size + 1}/{total_batches}]"
            responses = get_qwen_responses_batch(
                valid_chunk, processor, model, format_prompt, args.max_new_tokens, batch_label
            )

            # ================= 修改点 4：在这里将原始 response 传入落盘函数 =================
            for example, response in zip(valid_chunk, responses):
                pred_score, pred_src = extract_score(response)
                
                # 打印预览，确保日志中可以看到完整的 think 结构
                log(f"Sample Log (Truncated):\n{summarize_text(response, args.log_response_chars)}")
                
                # 将 response 作为第 4 个参数传入
                append_result_row(rank_csv_path, result_row_for_output(example, format_prompt, pred_score, response))
            
            log(f"{batch_label} processed {len(valid_chunk)} items in {format_seconds(time.perf_counter() - b_start)}")

    if world_size > 1:
        dist.barrier()  

    if rank == 0:
        log("=" * 50)
        if world_size > 1:
            log("Merging partition CSVs from all ranks into master file...")
            fieldnames = get_output_fieldnames(args.output_csv)
            main_file_exists = os.path.exists(args.output_csv) and os.path.getsize(args.output_csv) > 0

            with open(args.output_csv, "a", encoding="utf-8", newline="") as main_f:
                writer = csv.DictWriter(main_f, fieldnames=fieldnames, extrasaction="ignore", quoting=csv.QUOTE_ALL, lineterminator="\n")
                if not main_file_exists:
                    writer.writeheader()

                for r in range(world_size):
                    r_csv = f"{args.output_csv}.rank_{r}"
                    if os.path.exists(r_csv):
                        with open(r_csv, encoding="utf-8", newline="") as rf:
                            reader = csv.DictReader(rf)
                            for row in reader:
                                writer.writerow(row)
                        try:
                            os.remove(r_csv) 
                        except Exception:
                            pass
            log("Merge successfully completed.")

        if os.path.exists(args.output_csv):
            preds, gt = load_metric_scores(args.output_csv)
            if len(preds) > 1:
                plcc, _ = pearsonr(preds, gt)
                srcc, _ = spearmanr(preds, gt)
                krcc, _ = kendalltau(preds, gt)
                log(f"Global Evaluation Result | Total Valid Predictions: {len(preds)} / {len(all_examples)}")
                log(f"PLCC (Pearson)  : {plcc:.4f}")
                log(f"SRCC (Spearman) : {srcc:.4f}")
                log(f"KRCC (Kendall)  : {krcc:.4f}")
            else:
                log("Insufficient valid data points to calculate PLCC/SRCC/KRCC.")
        else:
            log("Master output CSV not found. Evaluation skipped.")
            
        log(f"Total Runtime: {format_seconds(time.perf_counter() - run_start)}")
        log("=" * 50)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()