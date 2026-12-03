# #!/usr/bin/env python3
# """Run Q-Compass IQA inference for RichHF-18K multi-dim (4-dim) JSONL.

# 默认参数已写死:
#   input_jsonl  = .../RichHF-18K/jsonl/multidimensional/test.jsonl
#   format_prompt = .../examples/format_prompt/richhf_multidim.jinja
#   model_path   = Qwen/Qwen3-VL-4B-Instruct
# 只需传 lora_path(必填)。

# 四维分数: Semantic Alignment / Aesthetic / Plausibility / Overall Impression
# """

# from __future__ import annotations

# import argparse
# import csv
# import html
# import json
# import os
# import re
# import time
# from contextlib import contextmanager
# from datetime import datetime
# from pathlib import Path
# from typing import Any, Optional

# import torch
# import torch.distributed as dist
# import torch.multiprocessing as mp
# from jinja2 import Template
# from PIL import Image
# from scipy.stats import pearsonr, spearmanr


# PROJECT_ROOT = Path(__file__).resolve().parent
# DEFAULT_INPUT_JSONL = "/root/cz/lq/Q-Compass-full/datasets/RichHF-18K/原划分多维一次评价数据/test.jsonl" #"/root/cz/lq/Q-Compass-full/datasets/RichHF-18K/jsonl/multidimensional/test.jsonl"
# DEFAULT_FORMAT_PROMPT_PATH = "/root/cz/lq/Q-Compass-full/examples/format_prompt/null.jinja"
# DEFAULT_MODEL_PATH = "/root/cz/lq/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"

# NORMAL_MAX_NEW_TOKENS = 1024
# RETRY_MAX_NEW_TOKENS = 2048
# DEFAULT_BATCH_SIZE = 32
# RETRY_ATTEMPTS = 3
# RETRY_LORA_SCALE = 1.0
# RETRY_TEMPERATURE = 0.6
# RETRY_TOP_P = 0.9
# RETRY_TOP_K = 40
# MIN_GPU_FREE_GB = 20.0
# MAX_PIXELS = 1024 * 1024
# MIN_PIXELS = 3000
# LOG_RESPONSE_CHARS = 400
# RETRY_INSTRUCTION = (
#     "Provide coherent quality reasoning and four scores; "
#     "do not output garbled or repetitive text."
# )

# DIM_NAMES = ["Semantic Alignment", "Aesthetic", "Plausibility", "Overall Impression"]
# _NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"

# # Canonical training format, with compatibility for the previous four-line format.
# # FOUR_DIM_PATTERN = re.compile(
# #     rf"<answer>\s*"
# #     rf"Semantic Alignment(?:\s+score)?\s*:\s*({_NUM})\s*(?:;|\n)\s*"
# #     rf"Aesthetic(?:s)?(?:\s+score)?\s*:\s*({_NUM})\s*(?:;|\n)\s*"
# #     rf"Plausibility(?:\s+score)?\s*:\s*({_NUM})\s*(?:;|\n)\s*"
# #     rf"Overall(?: Impression)?(?:\s+score)?\s*:\s*({_NUM})\s*"
# #     rf"</answer>",
# #     re.DOTALL | re.IGNORECASE,
# # )
# FOUR_DIM_PATTERN = re.compile(
#     rf"<answer>\s*"
#     rf"Semantic Alignment(?:\s+score)?\s*[:：=]?\s*({_NUM})\s*(?:;|\n)\s*"
#     rf"Aesthetic(?:s)?(?:\s+score)?\s*[:：=]?\s*({_NUM})\s*(?:;|\n)\s*"
#     rf"Plausibility(?:\s+score)?\s*[:：=]?\s*({_NUM})\s*(?:;|\n)\s*"
#     rf"Overall(?: Impression)?(?:\s+score)?\s*[:：=]?\s*({_NUM})\s*"
#     rf"</answer>",
#     re.DOTALL | re.IGNORECASE,
# )
# # 兼容旧单分数格式
# SINGLE_ANSWER_PATTERN = re.compile(
#     rf"<answer>\s*({_NUM})\s*</answer>", re.DOTALL | re.IGNORECASE
# )
# NUMBER_PATTERN = re.compile(_NUM)
# FULL_NUMBER_PATTERN = re.compile(rf"^{_NUM}$")
# KEYWORD_SCORE_PATTERN = re.compile(
#     rf"(?:answer|score|rating|prediction|pred|分数|评分)\s*[:：=]?\s*({_NUM})",
#     re.IGNORECASE,
# )
# IQA_REASONING_PATTERN = re.compile(
#     r"\b(?:image|visual|quality|sharpness|sharp|blur|noise|contrast|color|exposure|"
#     r"detail|artifact|resolution|texture|fidelity|illumination)\b",
#     re.IGNORECASE,
# )

# RESULT_COLUMNS = [
#     "image_name",
#     "image_path",
#     "artifact_crop_path",
#     "misalignment_crop_path",
#     "input_images_json",
#     "prompt",
#     "label_score",
#     "ground_truth",
#     "pred_score",
#     "mean_pred_score",
#     "sample_count",
#     "valid_pred_count",
#     "initial_response",
#     "retry_responses_json",
#     "final_response",
#     "model_output",
#     "model_outputs_json",
#     "pred_scores_json",
#     "pred_sources_json",
#     "decode_method",
#     "retry_count",
#     "parse_status",
# ]
# CSV_ESCAPECHAR = "\x1f"
# CSV_CONTROL_PREFIX = "\x1e"


# def log(message: str) -> None:
#     rank = int(os.environ.get("RANK", "0"))
#     prefix = f"[Rank {rank}] " if rank else ""
#     timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#     print(f"[{timestamp}] {prefix}{message}", flush=True)


# def format_seconds(seconds: float) -> str:
#     if seconds < 60:
#         return f"{seconds:.1f}s"
#     minutes, rest = divmod(seconds, 60)
#     return f"{int(minutes)}m{rest:.1f}s"


# def log_cuda_peak_memory() -> None:
#     if not torch.cuda.is_available():
#         return
#     for device_idx in range(torch.cuda.device_count()):
#         allocated = torch.cuda.max_memory_allocated(device_idx) / 1024**3
#         reserved = torch.cuda.max_memory_reserved(device_idx) / 1024**3
#         log(f"GPU {device_idx} peak memory: allocated={allocated:.2f} GiB, reserved={reserved:.2f} GiB")


# def parse_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument("input_jsonl", nargs="?", default=DEFAULT_INPUT_JSONL, help="Dataset inference JSONL file")
#     parser.add_argument("model_path", nargs="?", default=DEFAULT_MODEL_PATH, help="Qwen-VL base model name or local path")
#     parser.add_argument("lora_path", help="LoRA adapter directory")
#     return parser.parse_args()


# def dataset_tag(input_jsonl: str) -> str:
#     path = Path(input_jsonl).resolve()
#     return re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")


# def checkpoint_tag(lora_path: str) -> str:
#     text = str(Path(lora_path))
#     match = re.search(r"global_step[_-](\d+)", text)
#     if match:
#         return f"step{match.group(1)}"
#     match = re.search(r"(\d+)$", Path(lora_path).name)
#     if not match:
#         match = re.search(r"(?:adapter|lora)[_-]?(\d+)", Path(lora_path).name, re.IGNORECASE)
#     return f"step{match.group(1)}" if match else "lora"


# def output_path(input_jsonl: str, model_path: str, lora_path: str) -> str:
#     model_tag = re.sub(r"[^a-z0-9]+", "", Path(model_path).name.lower()) or "qwen3vl"
#     output_dir = Path(os.environ.get("INFER_OUTPUT_DIR", str(PROJECT_ROOT / "outputs" / "csv"))).expanduser()
#     return str(output_dir / f"output_{model_tag}_{checkpoint_tag(lora_path)}_{dataset_tag(input_jsonl)}.csv")


# def make_runtime_args(input_jsonl: str, model_path: str, lora_path: str) -> argparse.Namespace:
#     if not os.path.isfile(input_jsonl):
#         raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")
#     if lora_path and not os.path.isdir(lora_path):
#         raise FileNotFoundError(f"LoRA adapter not found: {lora_path}")
#     return argparse.Namespace(
#         input_jsonl=str(input_jsonl),
#         model_name=str(model_path),
#         lora_ckpt_path=str(lora_path),
#         format_prompt=os.environ.get("INFER_FORMAT_PROMPT", DEFAULT_FORMAT_PROMPT_PATH),
#         output_csv=output_path(input_jsonl, model_path, lora_path),
#         batch_size=max(1, int(os.environ.get("INFER_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)))),
#     )


# def wait_for_gpu_free_memory(min_free_gb: float, interval_seconds: float = 8.0) -> None:
#     if min_free_gb <= 0 or not torch.cuda.is_available():
#         return
#     threshold = min_free_gb * 1024**3
#     while True:
#         ready = True
#         stats = []
#         for device_idx in range(torch.cuda.device_count()):
#             free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
#             stats.append(f"GPU {device_idx}: {free_bytes / 1024**3:.1f}/{total_bytes / 1024**3:.1f} GiB free")
#             ready &= free_bytes > threshold
#         log(" | ".join(stats))
#         if ready:
#             return
#         time.sleep(interval_seconds)


# def is_valid_score(score: Optional[float]) -> bool:
#     score_min = float(os.environ.get("INFER_SCORE_MIN", "1.0"))
#     score_max = float(os.environ.get("INFER_SCORE_MAX", "5.0"))
#     return score is not None and score_min <= float(score) <= score_max


# def parse_numeric_score(value: Any) -> Optional[float]:
#     if value is None:
#         return None
#     text = str(value).strip()
#     if not FULL_NUMBER_PATTERN.fullmatch(text):
#         return None
#     score = float(text)
#     return score if is_valid_score(score) else None


# def extract_four_scores(text: Any) -> tuple[Optional[dict[str, float]], str]:
#     """Parse the normalized four-dimensional score protocol used for training."""
#     if text is None:
#         return None, "none"
#     normalized = html.unescape(str(text)).strip()

#     matches = list(FOUR_DIM_PATTERN.finditer(normalized))
#     for match in reversed(matches):
#         values = [parse_numeric_score(group) for group in match.groups()]
#         if all(value is not None for value in values):
#             return dict(zip(DIM_NAMES, values)), "answer_tag_4dim"

#     single_matches = list(SINGLE_ANSWER_PATTERN.finditer(normalized))
#     for match in reversed(single_matches):
#         score = parse_numeric_score(match.group(1))
#         if score is not None:
#             return {"Overall Impression": score}, "answer_tag_single"

#     return None, "invalid_or_missing_score"


# def extract_label_scores(value: Any) -> tuple[Optional[dict[str, float]], str]:
#     scores, source = extract_four_scores(value)
#     if scores is not None:
#         return scores, source
#     text = html.unescape(str(value or ""))
#     for candidate in reversed(NUMBER_PATTERN.findall(text)):
#         score = parse_numeric_score(candidate)
#         if score is not None:
#             return {"Overall Impression": score}, "label_fallback"
#     return None, "none"


# def mean_valid(values: list[Optional[float]]) -> Optional[float]:
#     valid = [float(value) for value in values if is_valid_score(value)]
#     return sum(valid) / len(valid) if valid else None


# def summarize_text(text: str, max_chars: int) -> str:
#     compact = text.replace("\n", "\\n")
#     return compact if len(compact) <= max_chars else compact[:max_chars] + "..."


# def load_format_prompt(path: Optional[str]) -> Optional[str]:
#     if not path:
#         return None
#     with open(path, encoding="utf-8") as handle:
#         return handle.read()


# def load_jsonl(path: str) -> list[dict[str, Any]]:
#     examples = []
#     with open(path, encoding="utf-8") as handle:
#         for line_no, line in enumerate(handle, start=1):
#             if not line.strip():
#                 continue
#             try:
#                 example = json.loads(line)
#             except json.JSONDecodeError as exc:
#                 raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
#             missing = [key for key in ("problem", "images", "answer") if key not in example]
#             if missing:
#                 raise KeyError(f"Missing {missing} at {path}:{line_no}")
#             examples.append(example)
#     return examples


# def get_prompt_text(example: dict[str, Any], format_prompt: Optional[str]) -> str:
#     prompt = str(example["problem"])
#     if format_prompt:
#         prompt = Template(format_prompt.strip()).render(content=prompt)
#     return prompt


# def build_messages(example: dict[str, Any], format_prompt: Optional[str], retry: bool = False) -> list[dict[str, Any]]:
#     prompt = get_prompt_text(example, format_prompt)
#     if retry:
#         prompt += "\n" + RETRY_INSTRUCTION
#     if "images" not in example:
#         return [{"role": "user", "content": prompt}]
#     content = []
#     for index, text in enumerate(prompt.split("<image>")):
#         if index:
#             content.append({"type": "image"})
#         if text:
#             content.append({"type": "text", "text": text})
#     return [{"role": "user", "content": content}]


# def load_images(image_paths: list[str]) -> list[Image.Image]:
#     images = []
#     for image_path in image_paths:
#         if not os.path.isfile(image_path):
#             raise FileNotFoundError(f"Image not found: {image_path}")
#         with Image.open(image_path) as image:
#             images.append(image.convert("RGB"))
#     return images


# def get_image_path(example: dict[str, Any]) -> str:
#     images = example.get("images", [])
#     return str(images[0]) if images else ""


# def get_image_name(image_path: str) -> str:
#     return os.path.basename(image_path)


# def get_first_parameter_device(model: torch.nn.Module) -> torch.device:
#     return next(model.parameters()).device


# def load_lora_adapter(model: torch.nn.Module, lora_ckpt_path: str) -> torch.nn.Module:
#     if not lora_ckpt_path:
#         log("LoRA path is empty; using the base model.")
#         return model
#     if not os.path.isdir(lora_ckpt_path):
#         raise FileNotFoundError(f"LoRA checkpoint not found: {lora_ckpt_path}")
#     from peft import PeftModel

#     started = time.perf_counter()
#     model = PeftModel.from_pretrained(model, lora_ckpt_path, is_trainable=False).eval()
#     log(f"LoRA adapter loaded in {format_seconds(time.perf_counter() - started)}")
#     return model


# @contextmanager
# def scaled_lora(model: torch.nn.Module, scale: float):
#     if scale == 0:
#         with model.disable_adapter():
#             yield
#         return
#     if scale == 1:
#         yield
#         return

#     from peft.tuners.lora.layer import LoraLayer

#     layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
#     for layer in layers:
#         layer.scale_layer(scale)
#     try:
#         yield
#     finally:
#         for layer in layers:
#             layer.unscale_layer(scale)


# def trim_after_answer(response: str) -> str:
#     end_tag = "</answer>"
#     end = response.lower().find(end_tag)
#     return response if end < 0 else response[: end + len(end_tag)]


# def generate_responses(
#     examples: list[dict[str, Any]],
#     processor: Any,
#     model: torch.nn.Module,
#     format_prompt: Optional[str],
#     max_new_tokens: int,
#     retry: bool = False,
# ) -> list[str]:
#     texts = []
#     images = []
#     for example in examples:
#         messages = build_messages(example, format_prompt, retry=retry)
#         texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
#         images.extend(load_images(example.get("images", [])))

#     inputs = processor(
#         text=texts,
#         images=images or None,
#         padding=True,
#         add_special_tokens=False,
#         return_tensors="pt",
#     ).to(get_first_parameter_device(model))
#     kwargs: dict[str, Any] = {
#         "max_new_tokens": max_new_tokens,
#         "repetition_penalty": 1.05,
#         "no_repeat_ngram_size": 0 if retry else 3,
#     }
#     if retry:
#         kwargs.update(
#             do_sample=True,
#             temperature=RETRY_TEMPERATURE,
#             top_p=RETRY_TOP_P,
#             top_k=RETRY_TOP_K,
#         )

#     with torch.inference_mode():
#         output_ids = model.generate(**inputs, **kwargs)
#     input_len = inputs["input_ids"].shape[1]
#     responses = processor.batch_decode(output_ids[:, input_len:], skip_special_tokens=True)
#     return [trim_after_answer(response) for response in responses]


# def retry_failed_examples(
#     examples: list[dict[str, Any]],
#     processor: Any,
#     model: torch.nn.Module,
#     format_prompt: Optional[str],
#     max_new_tokens: int,
# ) -> tuple[list[Optional[dict[str, float]]], list[str], list[list[str]], list[int]]:
#     final_scores: list[Optional[dict[str, float]]] = [None] * len(examples)
#     final_responses = [""] * len(examples)
#     histories: list[list[str]] = [[] for _ in examples]
#     attempts_used = [0] * len(examples)
#     unresolved = list(range(len(examples)))

#     for attempt in range(1, RETRY_ATTEMPTS + 1):
#         if not unresolved:
#             break
#         retry_examples = [examples[index] for index in unresolved]
#         with scaled_lora(model, RETRY_LORA_SCALE):
#             responses = generate_responses(retry_examples, processor, model, format_prompt, max_new_tokens, retry=True)

#         still_unresolved = []
#         for index, response in zip(unresolved, responses):
#             histories[index].append(response)
#             attempts_used[index] = attempt
#             scores, _ = extract_four_scores(response)
#             if scores is None:
#                 still_unresolved.append(index)
#             else:
#                 final_scores[index] = scores
#                 final_responses[index] = response
#         unresolved = still_unresolved
#     return final_scores, final_responses, histories, attempts_used


# def ensure_parent_dir(path: str) -> None:
#     os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


# def get_rank_output_csv(output_csv: str, rank: int, world_size: int) -> str:
#     if world_size == 1:
#         return output_csv
#     base, extension = os.path.splitext(output_csv)
#     return f"{base}_rank{rank}{extension}"


# def iter_output_rows(path: str) -> list[dict[str, Any]]:
#     if not os.path.isfile(path) or os.path.getsize(path) == 0:
#         return []
#     with open(path, encoding="utf-8", newline="") as handle:
#         return [decode_csv_row(row) for row in csv.DictReader(handle, escapechar=CSV_ESCAPECHAR)]


# def encode_csv_value(value: Any) -> Any:
#     if not isinstance(value, str):
#         return value
#     return value.replace(CSV_CONTROL_PREFIX, CSV_CONTROL_PREFIX * 2).replace("\x00", CSV_CONTROL_PREFIX + "0")


# def decode_csv_value(value: Any) -> Any:
#     if not isinstance(value, str) or CSV_CONTROL_PREFIX not in value:
#         return value
#     decoded: list[str] = []
#     index = 0
#     while index < len(value):
#         character = value[index]
#         if character != CSV_CONTROL_PREFIX or index + 1 >= len(value):
#             decoded.append(character)
#             index += 1
#             continue
#         marker = value[index + 1]
#         if marker == CSV_CONTROL_PREFIX:
#             decoded.append(CSV_CONTROL_PREFIX)
#             index += 2
#         elif marker == "0":
#             decoded.append("\x00")
#             index += 2
#         else:
#             decoded.append(character)
#             index += 1
#     return "".join(decoded)


# def encode_csv_row(row: dict[str, Any]) -> dict[str, Any]:
#     return {key: encode_csv_value(value) for key, value in row.items()}


# def decode_csv_row(row: dict[str, Any]) -> dict[str, Any]:
#     return {key: decode_csv_value(value) for key, value in row.items()}


# def ensure_output_csv_schema(path: str) -> list[str]:
#     ensure_parent_dir(path)
#     if not os.path.isfile(path) or os.path.getsize(path) == 0:
#         return RESULT_COLUMNS
#     with open(path, encoding="utf-8", newline="") as handle:
#         existing = next(csv.reader(handle, escapechar=CSV_ESCAPECHAR), [])
#     if not existing:
#         return RESULT_COLUMNS
#     missing = [column for column in RESULT_COLUMNS if column not in existing]
#     if not missing:
#         return existing
#     rows = iter_output_rows(path)
#     fieldnames = existing + missing
#     temporary = path + ".tmp"
#     write_rows(temporary, rows, fieldnames)
#     os.replace(temporary, path)
#     log(f"Upgraded CSV schema with: {missing}")
#     return fieldnames


# def write_rows(path: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
#     ensure_parent_dir(path)
#     with open(path, "w", encoding="utf-8", newline="") as handle:
#         writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", quoting=csv.QUOTE_ALL, quotechar='"', doublequote=True, escapechar=CSV_ESCAPECHAR)
#         writer.writeheader()
#         writer.writerows(encode_csv_row(row) for row in rows)


# def append_result_rows(path: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
#     if not rows:
#         return
#     exists = os.path.isfile(path) and os.path.getsize(path) > 0
#     with open(path, "a", encoding="utf-8", newline="") as handle:
#         writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", quoting=csv.QUOTE_ALL, quotechar='"', doublequote=True, escapechar=CSV_ESCAPECHAR)
#         if not exists:
#             writer.writeheader()
#         writer.writerows(encode_csv_row(row) for row in rows)
#         handle.flush()
#         os.fsync(handle.fileno())


# def row_key(row: dict[str, Any]) -> str:
#     path = row.get("image_path") or row.get("image") or ""
#     return str(path or row.get("image_name") or row.get("dist_img") or "")


# def merge_rank_csvs(output_csv: str, world_size: int) -> None:
#     fieldnames = ensure_output_csv_schema(output_csv)
#     merged: dict[str, dict[str, Any]] = {}
#     for row in iter_output_rows(output_csv):
#         merged[row_key(row)] = row
#     rank_paths = []
#     for rank in range(world_size):
#         rank_path = get_rank_output_csv(output_csv, rank, world_size)
#         rank_paths.append(rank_path)
#         for row in iter_output_rows(rank_path):
#             merged[row_key(row)] = row
#     write_rows(output_csv, list(merged.values()), fieldnames)
#     for rank_path in rank_paths:
#         if os.path.isfile(rank_path):
#             os.remove(rank_path)


# def get_processed_image_keys(path: str) -> set[str]:
#     processed = set()
#     for row in iter_output_rows(path):
#         status = str(row.get("parse_status") or "")
#         score = first_valid_numeric(row, ("mean_pred_score", "pred_score", "qwen_score"))
#         if score is None:
#             continue
#         if status and status not in {"initial_ok", "retry_ok"}:
#             continue
#         image_path = str(row.get("image_path") or row.get("image") or "")
#         image_name = str(row.get("image_name") or row.get("dist_img") or get_image_name(image_path))
#         if image_path:
#             processed.add(image_path)
#         if image_name:
#             processed.add(image_name)
#     return processed


# def first_present(row: dict[str, Any], columns: tuple[str, ...]) -> Any:
#     for column in columns:
#         value = row.get(column)
#         if value not in (None, ""):
#             return value
#     return None


# def first_valid_numeric(row: dict[str, Any], columns: tuple[str, ...]) -> Optional[float]:
#     for column in columns:
#         score = parse_numeric_score(row.get(column))
#         if score is not None:
#             return score
#     return None


# def load_metric_scores(output_csv: str) -> tuple[list[dict[str, float]], list[dict[str, float]], int]:
#     """返回 (预测四维列表, GT 四维列表, 总行数)。"""
#     latest_rows: dict[str, dict[str, Any]] = {}
#     for row in iter_output_rows(output_csv):
#         latest_rows[row_key(row)] = row

#     predictions: list[dict[str, float]] = []
#     labels: list[dict[str, float]] = []
#     for row in latest_rows.values():
#         pred_json = row.get("pred_scores_json")
#         gt = row.get("ground_truth")
#         if not pred_json or not gt:
#             continue
#         try:
#             pred_scores = json.loads(pred_json)
#         except json.JSONDecodeError:
#             continue
#         label_scores, _ = extract_label_scores(gt)
#         if pred_scores and label_scores:
#             predictions.append(pred_scores)
#             labels.append(label_scores)
#     return predictions, labels, len(latest_rows)


# def compute_metrics(
#     predictions: list[dict[str, float]], labels: list[dict[str, float]]
# ) -> dict[str, dict[str, float | int]]:
#     metrics: dict[str, dict[str, float | int]] = {}
#     for dim in DIM_NAMES:
#         pairs = [(p[dim], label[dim]) for p, label in zip(predictions, labels) if dim in p and dim in label]
#         if len(pairs) <= 1:
#             continue
#         preds, labs = zip(*pairs)
#         metrics[dim] = {
#             "plcc": float(pearsonr(preds, labs).statistic),
#             "srcc": float(spearmanr(preds, labs).statistic),
#             "n": len(pairs),
#         }
#     if metrics:
#         metrics["Macro Average"] = {
#             "plcc": sum(float(values["plcc"]) for values in metrics.values()) / len(metrics),
#             "srcc": sum(float(values["srcc"]) for values in metrics.values()) / len(metrics),
#             "n": min(int(values["n"]) for values in metrics.values()),
#         }
#     return metrics


# def report_metrics(
#     predictions: list[dict[str, float]],
#     labels: list[dict[str, float]],
#     output_csv: str,
#     input_jsonl: str,
# ) -> dict[str, dict[str, float | int]]:
#     metrics = compute_metrics(predictions, labels)
#     for dim, values in metrics.items():
#         log(f"[{dim}] PLCC: {values['plcc']:.6f} | SRCC: {values['srcc']:.6f} | n={values['n']}")

#     report_base = os.path.splitext(output_csv)[0]
#     json_path = report_base + "_metrics.json"
#     md_path = report_base + "_metrics.md"
#     payload = {
#         "input_jsonl": os.path.abspath(input_jsonl),
#         "score_range": [float(os.environ.get("INFER_SCORE_MIN", "0.0")), float(os.environ.get("INFER_SCORE_MAX", "1.0"))],
#         "valid_samples": len(predictions),
#         "metrics": metrics,
#     }
#     with open(json_path, "w", encoding="utf-8") as handle:
#         json.dump(payload, handle, ensure_ascii=False, indent=2)
#         handle.write("\n")
#     with open(md_path, "w", encoding="utf-8") as handle:
#         handle.write("# RichHF-18K Multidimensional Test Metrics\n\n")
#         handle.write(f"- Valid samples: {len(predictions)}\n")
#         score_min = os.environ.get("INFER_SCORE_MIN", "1.0")
#         score_max = os.environ.get("INFER_SCORE_MAX", "5.0")
#         handle.write(f"- Score range: {score_min}-{score_max}\n\n")
#         handle.write("| Dimension | PLCC | SRCC | N |\n|---|---:|---:|---:|\n")
#         for dim, values in metrics.items():
#             handle.write(f"| {dim} | {values['plcc']:.6f} | {values['srcc']:.6f} | {values['n']} |\n")
#     log(f"Metrics JSON: {json_path}")
#     log(f"Metrics Markdown: {md_path}")
#     return metrics


# def result_row_for_output(
#     example: dict[str, Any],
#     format_prompt: Optional[str],
#     initial_responses: list[str],
#     initial_scores: list[Optional[dict[str, float]]],
#     retry_scores: Optional[dict[str, float]],
#     retry_response: str,
#     retry_history: list[str],
#     retry_count: int,
#     retry_lora_scale: float,
# ) -> dict[str, Any]:
#     if initial_scores[0] is not None:
#         final_scores = initial_scores[0]
#         final_response = initial_responses[0]
#         method = "sample_initial" if len(initial_responses) > 1 else "greedy_initial"
#         status = "initial_ok"
#     elif retry_scores is not None:
#         final_scores = retry_scores
#         final_response = retry_response
#         method = f"reasoning_retry_lora_scale_{retry_lora_scale:g}_attempt_{retry_count}"
#         status = "retry_ok"
#     else:
#         final_scores = None
#         final_response = ""
#         method = "unrecovered"
#         status = "failed"

#     image_path = get_image_path(example)
#     input_images = [str(path) for path in example.get("images", [])]
#     artifact_crop = next((path for path in input_images if "artifact" in Path(path).parts), "")
#     misalignment_crop = next(
#         (path for path in input_images if "misalignment" in Path(path).parts), ""
#     )
#     label_scores, _ = extract_label_scores(example.get("answer"))
#     stored_output = final_response or (retry_history[-1] if retry_history else initial_responses[-1])
#     overall_pred = final_scores.get("Overall Impression") if final_scores else None
#     overall_label = label_scores.get("Overall Impression") if label_scores else None
#     row = {
#         "image_name": get_image_name(image_path),
#         "image_path": image_path,
#         "artifact_crop_path": artifact_crop,
#         "misalignment_crop_path": misalignment_crop,
#         "input_images_json": json.dumps(input_images, ensure_ascii=False),
#         "prompt": get_prompt_text(example, format_prompt),
#         "label_score": overall_label,
#         "ground_truth": example.get("answer"),
#         "pred_score": overall_pred,
#         "mean_pred_score": overall_pred,
#         "sample_count": len(initial_responses),
#         "valid_pred_count": int(final_scores is not None),
#         "initial_response": initial_responses[0] if len(initial_responses) == 1 else json.dumps(initial_responses, ensure_ascii=False),
#         "retry_responses_json": json.dumps(retry_history, ensure_ascii=False),
#         "final_response": final_response,
#         "model_output": stored_output,
#         "model_outputs_json": json.dumps(initial_responses, ensure_ascii=False),
#         "pred_scores_json": json.dumps(final_scores, ensure_ascii=False) if final_scores else "",
#         "pred_sources_json": json.dumps(["answer_tag_4dim"], ensure_ascii=False),
#         "decode_method": method,
#         "retry_count": retry_count,
#         "parse_status": status,
#         "response": stored_output,
#         "image": image_path,
#         "problem": get_prompt_text(example, format_prompt),
#         "gt_score": overall_label,
#         "dist_img": get_image_name(image_path),
#         "dmos": overall_label,
#         "qwen_score": overall_pred,
#     }
#     return row


# def run_worker(args: argparse.Namespace, rank: int, world_size: int, local_rank: int) -> None:
#     started = time.perf_counter()
#     inference_seed = int(os.environ.get("INFER_SEED", "20260824")) + rank
#     torch.manual_seed(inference_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(inference_seed)
#     log(f"Inference seed: {inference_seed}")
#     rank_output_csv = get_rank_output_csv(args.output_csv, rank, world_size)
#     format_prompt = load_format_prompt(args.format_prompt)
#     examples = load_jsonl(args.input_jsonl)
#     total_samples = len(examples)

#     from transformers import AutoModelForImageTextToText, AutoProcessor

#     if world_size > 1:
#         torch.cuda.set_device(local_rank)
#         device_map: str | dict[str, str] = {"": f"cuda:{local_rank}"}
#     else:
#         device_map = "auto"
#     attention_backend = os.environ.get("INFER_ATTN_IMPLEMENTATION", "").strip()
#     model_dtype: str | torch.dtype = torch.bfloat16 if attention_backend == "flash_attention_2" else "auto"
#     model_kwargs: dict[str, Any] = {"dtype": model_dtype, "device_map": device_map, "trust_remote_code": True}
#     if attention_backend:
#         model_kwargs["attn_implementation"] = attention_backend
#     log(f"Loading {args.model_name} on {device_map}; attention={attention_backend or 'default'}")
#     model = AutoModelForImageTextToText.from_pretrained(args.model_name, **model_kwargs).eval()
#     model = load_lora_adapter(model, args.lora_ckpt_path)
#     min_pixels = max(1, int(os.environ.get("INFER_MIN_PIXELS", str(MIN_PIXELS))))
#     max_pixels = max(min_pixels, int(os.environ.get("INFER_MAX_PIXELS", str(MAX_PIXELS))))
#     log(f"Processor min_pixels={min_pixels}, max_pixels={max_pixels}")
#     processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True, size={"shortest_edge": min_pixels, "longest_edge": max_pixels})
#     processor.tokenizer.padding_side = "left"
#     if torch.cuda.is_available():
#         for device_idx in range(torch.cuda.device_count()):
#             torch.cuda.reset_peak_memory_stats(device_idx)

#     if rank == 0:
#         ensure_output_csv_schema(args.output_csv)
#     if dist.is_available() and dist.is_initialized():
#         dist.barrier()
#     rank_fieldnames = ensure_output_csv_schema(rank_output_csv)

#     processed = get_processed_image_keys(args.output_csv)
#     for other_rank in range(world_size):
#         processed.update(get_processed_image_keys(get_rank_output_csv(args.output_csv, other_rank, world_size)))
#     remaining = [example for example in examples if get_image_path(example) not in processed and get_image_name(get_image_path(example)) not in processed]
#     remaining = remaining[rank::world_size]
#     direct_strict = os.environ.get("INFER_DIRECT_STRICT", "0") == "1"
#     log(
#         f"Assigned samples: {len(remaining)}; dataset total: {total_samples}; "
#         f"batch size: {args.batch_size}; direct_strict={direct_strict}"
#     )

#     for start in range(0, len(remaining), args.batch_size):
#         candidates = remaining[start : start + args.batch_size]
#         batch = []
#         for example in candidates:
#             missing = [path for path in example.get("images", []) if not os.path.isfile(path)]
#             if missing:
#                 log(f"Skipping missing image: {missing[0]}")
#             else:
#                 batch.append(example)
#         if not batch:
#             continue

#         initial_responses = generate_responses(
#             batch,
#             processor,
#             model,
#             format_prompt,
#             NORMAL_MAX_NEW_TOKENS,
#             retry=direct_strict,
#         )
#         grouped_responses = [[response] for response in initial_responses]
#         grouped_scores = []
#         for responses in grouped_responses:
#             scores = []
#             for response in responses:
#                 parsed, _ = extract_four_scores(response)
#                 scores.append(parsed)
#             grouped_scores.append(scores)
#         failed_indices = [index for index, scores in enumerate(grouped_scores) if scores[0] is None]

#         retry_scores: list[Optional[dict[str, float]]] = [None] * len(batch)
#         retry_responses = [""] * len(batch)
#         retry_histories: list[list[str]] = [[] for _ in batch]
#         retry_counts = [0] * len(batch)
#         if failed_indices:
#             log(f"Batch has {len(failed_indices)} invalid outputs; starting targeted retries")
#             failed_examples = [batch[index] for index in failed_indices]
#             scores, responses, histories, counts = retry_failed_examples(failed_examples, processor, model, format_prompt, RETRY_MAX_NEW_TOKENS)
#             for local_index, batch_index in enumerate(failed_indices):
#                 retry_scores[batch_index] = scores[local_index]
#                 retry_responses[batch_index] = responses[local_index]
#                 retry_histories[batch_index] = histories[local_index]
#                 retry_counts[batch_index] = counts[local_index]

#         output_rows = []
#         for index, example in enumerate(batch):
#             row = result_row_for_output(
#                 example, format_prompt,
#                 grouped_responses[index], grouped_scores[index],
#                 retry_scores[index], retry_responses[index],
#                 retry_histories[index], retry_counts[index], RETRY_LORA_SCALE,
#             )
#             output_rows.append(row)
#             preview = summarize_text(row["model_output"], LOG_RESPONSE_CHARS)
#             log(f"{start + index + 1}/{len(remaining)} {row['image_name']} | score={row['pred_score']} status={row['parse_status']} retries={row['retry_count']} | {preview}")
#         append_result_rows(rank_output_csv, output_rows, rank_fieldnames)

#     if dist.is_available() and dist.is_initialized():
#         dist.barrier()
#     log_cuda_peak_memory()
#     if rank != 0:
#         return
#     if world_size > 1:
#         merge_rank_csvs(args.output_csv, world_size)

#     predictions, labels, output_count = load_metric_scores(args.output_csv)
#     valid_count = len(predictions)
#     failed_count = max(output_count - valid_count, 0)
#     log(f"Evaluation | output rows={output_count} valid={valid_count} excluded={failed_count}")
#     report_metrics(predictions, labels, args.output_csv, args.input_jsonl)
#     log(f"Output CSV: {os.path.abspath(args.output_csv)}")
#     log(f"Runtime: {format_seconds(time.perf_counter() - started)}")


# def _mp_worker(local_rank: int, world_size: int, args: argparse.Namespace) -> None:
#     os.environ["RANK"] = str(local_rank)
#     os.environ["LOCAL_RANK"] = str(local_rank)
#     os.environ["WORLD_SIZE"] = str(world_size)
#     dist.init_process_group("gloo", init_method="env://", rank=local_rank, world_size=world_size)
#     try:
#         run_worker(args, local_rank, world_size, local_rank)
#     finally:
#         dist.destroy_process_group()


# def infer(input_jsonl: str, model_path: str, lora_path: str) -> str:
#     args = make_runtime_args(input_jsonl, model_path, lora_path)
#     wait_for_gpu_free_memory(MIN_GPU_FREE_GB)

#     if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
#         rank = int(os.environ["RANK"])
#         world_size = int(os.environ["WORLD_SIZE"])
#         local_rank = int(os.environ.get("LOCAL_RANK", rank))
#         if not dist.is_initialized():
#             dist.init_process_group("nccl", init_method="env://")
#         run_worker(args, rank, world_size, local_rank)
#     elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
#         world_size = torch.cuda.device_count()
#         os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
#         os.environ.setdefault("MASTER_PORT", "29501")
#         log(f"Launching {world_size} data-parallel workers")
#         mp.spawn(_mp_worker, args=(world_size, args), nprocs=world_size, join=True)
#     else:
#         run_worker(args, 0, 1, 0)
#     return os.path.abspath(args.output_csv)


# def main() -> None:
#     cli = parse_args()
#     output_csv = infer(cli.input_jsonl, cli.model_path, cli.lora_path)
#     log(f"Done: {output_csv}")


# if __name__ == "__main__":
#     main()
#!/usr/bin/env python3
"""Run Q-Compass IQA inference for RichHF-18K multi-dim (4-dim) JSONL.

默认参数已写死:
  input_jsonl  = .../RichHF-18K/jsonl/multidimensional/test.jsonl
  format_prompt = .../examples/format_prompt/richhf_multidim.jinja
  model_path   = Qwen/Qwen3-VL-4B-Instruct
只需传 lora_path(必填)。

四维分数: Semantic Alignment / Aesthetic / Plausibility / Overall Impression
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from jinja2 import Template
from PIL import Image
from scipy.stats import pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_JSONL = "/root/cz/lq/Q-Compass-full/datasets/RichHF-18K/原划分多维一次评价数据/test.jsonl" #"/root/cz/lq/Q-Compass-full/datasets/RichHF-18K/jsonl/multidimensional/test.jsonl"
# Training uses ``format_prompt: null``: do not wrap the dataset prompt.
DEFAULT_FORMAT_PROMPT_PATH = None
DEFAULT_MODEL_PATH = "/root/cz/lq/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"

NORMAL_MAX_NEW_TOKENS = 1024
RETRY_MAX_NEW_TOKENS = 1024
DEFAULT_BATCH_SIZE = 32
RETRY_ATTEMPTS = max(0, int(os.environ.get("INFER_RETRY_ATTEMPTS", "0")))
RETRY_LORA_SCALE = 1.0
RETRY_TEMPERATURE = 0.6
RETRY_TOP_P = 0.95
MIN_GPU_FREE_GB = 20.0
MAX_PIXELS = 1024 * 1024
MIN_PIXELS = 3000
LOG_RESPONSE_CHARS = 400
# Formal evaluation follows val_override_config (n=1) and does not retry by
# default. Set INFER_RETRY_ATTEMPTS explicitly for operational recovery.
RETRY_INSTRUCTION = os.environ.get("INFER_RETRY_INSTRUCTION", "").strip()

DIM_NAMES = ["Semantic Alignment", "Aesthetic", "Plausibility", "Overall Impression"]
_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"

# Canonical training format, with compatibility for the previous four-line format.
# FOUR_DIM_PATTERN = re.compile(
#     rf"<answer>\s*"
#     rf"Semantic Alignment(?:\s+score)?\s*:\s*({_NUM})\s*(?:;|\n)\s*"
#     rf"Aesthetic(?:s)?(?:\s+score)?\s*:\s*({_NUM})\s*(?:;|\n)\s*"
#     rf"Plausibility(?:\s+score)?\s*:\s*({_NUM})\s*(?:;|\n)\s*"
#     rf"Overall(?: Impression)?(?:\s+score)?\s*:\s*({_NUM})\s*"
#     rf"</answer>",
#     re.DOTALL | re.IGNORECASE,
# )
FOUR_DIM_PATTERN = re.compile(
    rf"<answer>\s*"
    rf"Semantic Alignment(?:\s+score)?\s*[:：=]?\s*({_NUM})\s*(?:;|\n)\s*"
    rf"Aesthetic(?:s)?(?:\s+score)?\s*[:：=]?\s*({_NUM})\s*(?:;|\n)\s*"
    rf"Plausibility(?:\s+score)?\s*[:：=]?\s*({_NUM})\s*(?:;|\n)\s*"
    rf"Overall(?: Impression)?(?:\s+score)?\s*[:：=]?\s*({_NUM})\s*"
    rf"</answer>",
    re.DOTALL | re.IGNORECASE,
)
# More tolerant label-based parser. Models often emit a long reasoning section
# before the final answer, or vary punctuation/line breaks inside <answer>.
DIMENSION_PATTERNS = {
    "Semantic Alignment": re.compile(
        rf"semantic\s+alignment(?:\s+score)?\s*[:：=\-]?\s*({_NUM})", re.IGNORECASE
    ),
    "Aesthetic": re.compile(
        rf"aesthetics?(?:\s+score)?\s*[:：=\-]?\s*({_NUM})", re.IGNORECASE
    ),
    "Plausibility": re.compile(
        rf"plausibility(?:\s+score)?\s*[:：=\-]?\s*({_NUM})", re.IGNORECASE
    ),
    "Overall Impression": re.compile(
        rf"overall\s+impression(?:\s+score)?\s*[:：=\-]?\s*({_NUM})", re.IGNORECASE
    ),
}
# 兼容旧单分数格式
SINGLE_ANSWER_PATTERN = re.compile(
    rf"<answer>\s*({_NUM})\s*</answer>", re.DOTALL | re.IGNORECASE
)
NUMBER_PATTERN = re.compile(_NUM)
FULL_NUMBER_PATTERN = re.compile(rf"^{_NUM}$")
KEYWORD_SCORE_PATTERN = re.compile(
    rf"(?:answer|score|rating|prediction|pred|分数|评分)\s*[:：=]?\s*({_NUM})",
    re.IGNORECASE,
)
IQA_REASONING_PATTERN = re.compile(
    r"\b(?:image|visual|quality|sharpness|sharp|blur|noise|contrast|color|exposure|"
    r"detail|artifact|resolution|texture|fidelity|illumination)\b",
    re.IGNORECASE,
)

RESULT_COLUMNS = [
    "image_name",
    "image_path",
    "artifact_crop_path",
    "misalignment_crop_path",
    "input_images_json",
    "prompt",
    "label_score",
    "ground_truth",
    "pred_score",
    "mean_pred_score",
    "sample_count",
    "valid_pred_count",
    "initial_response",
    "retry_responses_json",
    "final_response",
    "model_output",
    "model_outputs_json",
    "pred_scores_json",
    "pred_sources_json",
    "decode_method",
    "retry_count",
    "parse_status",
]
CSV_ESCAPECHAR = "\x1f"
CSV_CONTROL_PREFIX = "\x1e"


def log(message: str) -> None:
    rank = int(os.environ.get("RANK", "0"))
    prefix = f"[Rank {rank}] " if rank else ""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {prefix}{message}", flush=True)


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}m{rest:.1f}s"


def log_cuda_peak_memory() -> None:
    if not torch.cuda.is_available():
        return
    for device_idx in range(torch.cuda.device_count()):
        allocated = torch.cuda.max_memory_allocated(device_idx) / 1024**3
        reserved = torch.cuda.max_memory_reserved(device_idx) / 1024**3
        log(f"GPU {device_idx} peak memory: allocated={allocated:.2f} GiB, reserved={reserved:.2f} GiB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_jsonl", nargs="?", default=DEFAULT_INPUT_JSONL, help="Dataset inference JSONL file")
    parser.add_argument("model_path", nargs="?", default=DEFAULT_MODEL_PATH, help="Qwen-VL base model name or local path")
    parser.add_argument("lora_path", help="LoRA adapter directory")
    return parser.parse_args()


def dataset_tag(input_jsonl: str) -> str:
    path = Path(input_jsonl).resolve()
    return re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")


def checkpoint_tag(lora_path: str) -> str:
    text = str(Path(lora_path))
    match = re.search(r"global_step[_-](\d+)", text)
    if match:
        return f"step{match.group(1)}"
    match = re.search(r"(\d+)$", Path(lora_path).name)
    if not match:
        match = re.search(r"(?:adapter|lora)[_-]?(\d+)", Path(lora_path).name, re.IGNORECASE)
    return f"step{match.group(1)}" if match else "lora"


def output_path(input_jsonl: str, model_path: str, lora_path: str) -> str:
    model_tag = re.sub(r"[^a-z0-9]+", "", Path(model_path).name.lower()) or "qwen3vl"
    output_dir = Path(os.environ.get("INFER_OUTPUT_DIR", str(PROJECT_ROOT / "outputs" / "csv"))).expanduser()
    default_path = output_dir / f"output_{model_tag}_{checkpoint_tag(lora_path)}_{dataset_tag(input_jsonl)}.csv"
    return os.environ.get("INFER_OUTPUT_CSV", str(default_path))


def make_runtime_args(input_jsonl: str, model_path: str, lora_path: str) -> argparse.Namespace:
    if not os.path.isfile(input_jsonl):
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")
    if lora_path and not os.path.isdir(lora_path):
        raise FileNotFoundError(f"LoRA adapter not found: {lora_path}")
    return argparse.Namespace(
        input_jsonl=str(input_jsonl),
        model_name=str(model_path),
        lora_ckpt_path=str(lora_path),
        format_prompt=os.environ.get("INFER_FORMAT_PROMPT", DEFAULT_FORMAT_PROMPT_PATH),
        output_csv=output_path(input_jsonl, model_path, lora_path),
        batch_size=max(1, int(os.environ.get("INFER_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)))),
        overwrite=os.environ.get("INFER_OVERWRITE", "0").strip().lower() in {"1", "true", "yes"},
    )


def wait_for_gpu_free_memory(min_free_gb: float, interval_seconds: float = 8.0) -> None:
    if min_free_gb <= 0 or not torch.cuda.is_available():
        return
    threshold = min_free_gb * 1024**3
    while True:
        ready = True
        stats = []
        for device_idx in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
            stats.append(f"GPU {device_idx}: {free_bytes / 1024**3:.1f}/{total_bytes / 1024**3:.1f} GiB free")
            ready &= free_bytes > threshold
        log(" | ".join(stats))
        if ready:
            return
        time.sleep(interval_seconds)


def is_valid_score(score: Optional[float]) -> bool:
    # RichHF labels are nominally in [1, 5], but accept the full requested
    # inference range by default.  INFER_SCORE_MIN/MAX can still override it.
    score_min = float(os.environ.get("INFER_SCORE_MIN", "0.01"))
    score_max = float(os.environ.get("INFER_SCORE_MAX", "5.0"))
    return score is not None and score_min <= float(score) <= score_max


def parse_numeric_score(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not FULL_NUMBER_PATTERN.fullmatch(text):
        return None
    score = float(text)
    return score if is_valid_score(score) else None


def extract_four_scores(text: Any) -> tuple[Optional[dict[str, float]], str]:
    """Parse the normalized four-dimensional score protocol used for training."""
    if text is None:
        return None, "none"
    normalized = normalize_model_text(text)

    matches = list(FOUR_DIM_PATTERN.finditer(normalized))
    for match in reversed(matches):
        values = [parse_numeric_score(group) for group in match.groups()]
        if all(value is not None for value in values):
            return dict(zip(DIM_NAMES, values)), "answer_tag_4dim"

    # Search the answer section first, then the complete response. This keeps
    # scores in the final answer authoritative when the reasoning contains
    # unrelated numbers.
    answer_sections = re.findall(
        r"<answer\b[^>]*>(.*?)</answer\s*>", normalized,
        flags=re.IGNORECASE | re.DOTALL,
    )
    # Only parse the final-answer block. Reasoning often contains four scores
    # too, but accepting those would hide a corrupted/missing final protocol.
    candidates = list(reversed(answer_sections))
    for section in candidates:
        parsed: dict[str, float] = {}
        for dimension, pattern in DIMENSION_PATTERNS.items():
            matches = list(pattern.finditer(section))
            if not matches:
                continue
            score = parse_numeric_score(matches[-1].group(1))
            if score is not None:
                parsed[dimension] = score
        if len(parsed) == len(DIM_NAMES):
            return parsed, "label_4dim"

    return None, "invalid_or_missing_score"


def extract_label_scores(value: Any) -> tuple[Optional[dict[str, float]], str]:
    scores, source = extract_four_scores(value)
    if scores is not None:
        return scores, source
    text = normalize_model_text(value)
    for candidate in reversed(NUMBER_PATTERN.findall(text)):
        score = parse_numeric_score(candidate)
        if score is not None:
            return {"Overall Impression": score}, "label_fallback"
    return None, "none"


def mean_valid(values: list[Optional[float]]) -> Optional[float]:
    valid = [float(value) for value in values if is_valid_score(value)]
    return sum(valid) / len(valid) if valid else None


def summarize_text(text: str, max_chars: int) -> str:
    compact = text.replace("\n", "\\n")
    return compact if len(compact) <= max_chars else compact[:max_chars] + "..."


def normalize_model_text(text: Any) -> str:
    """Normalize escaped tags emitted by JSONL/model wrappers before parsing."""
    normalized = html.unescape(str(text or ""))
    # Some exported JSONL/display paths contain literal backslashes before XML
    # tags (\\<answer>, \\<image>). They are not part of the protocol.
    normalized = re.sub(r"\\+(?=</?(?:answer|image)\b)", "", normalized, flags=re.IGNORECASE)
    return normalized.strip()


def _ansi(code: str) -> str:
    """Return an ANSI escape sequence when color output is enabled."""
    force = os.environ.get("INFER_FORCE_COLOR", "").strip().lower() in {"1", "true", "yes"}
    disable = os.environ.get("NO_COLOR") is not None
    return "" if disable or (not force and not sys.stdout.isatty()) else f"\x1b[{code}m"


def _color(text: str, code: str) -> str:
    prefix = _ansi(code)
    return f"{prefix}{text}{_ansi('0') if prefix else ''}"


def log_model_response(kind: str, index: int, response: str, scores: Optional[dict[str, float]], source: str) -> None:
    """Print one complete response followed immediately by a parse marker."""
    kind_code = "36" if kind == "initial" else "35"
    label = "初始输出" if kind == "initial" else kind
    print(_color(f"[{label} #{index}]", kind_code), flush=True)
    print(response, flush=True)
    if scores is None:
        marker = _color(f"✗ INVALID | parse={source}", "31")
    else:
        formatted = "; ".join(f"{name}={value:.2f}" for name, value in scores.items())
        marker = _color(f"✓ VALID | parse={source} | {formatted}", "32")
    print(marker, flush=True)


def load_format_prompt(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def load_jsonl(path: str) -> list[dict[str, Any]]:
    examples = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            missing = [key for key in ("problem", "images", "answer") if key not in example]
            if missing:
                raise KeyError(f"Missing {missing} at {path}:{line_no}")
            examples.append(example)
    return examples


def get_prompt_text(example: dict[str, Any], format_prompt: Optional[str]) -> str:
    # Normalize escaped multimodal tags from exported JSONL (e.g. ``\\<image>``)
    # so the processor receives an actual image placeholder.
    prompt = normalize_model_text(example["problem"])
    if format_prompt:
        prompt = Template(format_prompt.strip()).render(content=prompt)
    return prompt


def build_messages(example: dict[str, Any], format_prompt: Optional[str], retry: bool = False) -> list[dict[str, Any]]:
    prompt = get_prompt_text(example, format_prompt)
    if retry and RETRY_INSTRUCTION:
        prompt += "\n" + RETRY_INSTRUCTION
    if "images" not in example:
        return [{"role": "user", "content": prompt}]
    content = []
    for index, text in enumerate(prompt.split("<image>")):
        if index:
            content.append({"type": "image"})
        if text:
            content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def load_images(image_paths: list[str]) -> list[Image.Image]:
    images = []
    for image_path in image_paths:
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        with Image.open(image_path) as image:
            images.append(image.convert("RGB"))
    return images


def get_image_path(example: dict[str, Any]) -> str:
    images = example.get("images", [])
    return str(images[0]) if images else ""


def get_image_name(image_path: str) -> str:
    return os.path.basename(image_path)


def get_first_parameter_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def load_lora_adapter(model: torch.nn.Module, lora_ckpt_path: str) -> torch.nn.Module:
    if not lora_ckpt_path:
        log("LoRA path is empty; using the base model.")
        return model
    if not os.path.isdir(lora_ckpt_path):
        raise FileNotFoundError(f"LoRA checkpoint not found: {lora_ckpt_path}")
    from peft import PeftModel

    started = time.perf_counter()
    model = PeftModel.from_pretrained(model, lora_ckpt_path, is_trainable=False).eval()
    log(f"LoRA adapter loaded in {format_seconds(time.perf_counter() - started)}")
    return model


@contextmanager
def scaled_lora(model: torch.nn.Module, scale: float):
    if scale == 0:
        with model.disable_adapter():
            yield
        return
    if scale == 1:
        yield
        return

    from peft.tuners.lora.layer import LoraLayer

    layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
    for layer in layers:
        layer.scale_layer(scale)
    try:
        yield
    finally:
        for layer in layers:
            layer.unscale_layer(scale)


def trim_after_answer(response: str) -> str:
    end_tag = "</answer>"
    end = response.lower().find(end_tag)
    return response if end < 0 else response[: end + len(end_tag)]


def generate_responses(
    examples: list[dict[str, Any]],
    processor: Any,
    model: torch.nn.Module,
    format_prompt: Optional[str],
    max_new_tokens: int,
    retry: bool = False,
) -> list[str]:
    texts = []
    images = []
    for example in examples:
        messages = build_messages(example, format_prompt, retry=retry)
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        images.extend(load_images(example.get("images", [])))

    inputs = processor(
        text=texts,
        images=images or None,
        padding=True,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(get_first_parameter_device(model))
    # Match the training validation rollout. In particular, never apply
    # no_repeat_ngram_size here: the four dimension names appear in both the
    # reasoning and final answer, so n-gram blocking corrupts the answer text.
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": RETRY_TEMPERATURE,
        "top_p": RETRY_TOP_P,
    }

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **kwargs)
    input_len = inputs["input_ids"].shape[1]
    # Keep the complete decoded text.  In practice Qwen often emits reasoning
    # before <answer>; trimming here hid useful diagnostics and made it appear
    # as if the model had returned nothing.  The parser independently locates
    # the final answer section.
    responses = processor.batch_decode(output_ids[:, input_len:], skip_special_tokens=True)
    return [str(response) for response in responses]


def retry_failed_examples(
    examples: list[dict[str, Any]],
    processor: Any,
    model: torch.nn.Module,
    format_prompt: Optional[str],
    max_new_tokens: int,
) -> tuple[list[Optional[dict[str, float]]], list[str], list[list[str]], list[int]]:
    final_scores: list[Optional[dict[str, float]]] = [None] * len(examples)
    final_responses = [""] * len(examples)
    histories: list[list[str]] = [[] for _ in examples]
    attempts_used = [0] * len(examples)
    unresolved = list(range(len(examples)))

    for attempt in range(1, RETRY_ATTEMPTS + 1):
        if not unresolved:
            break
        retry_examples = [examples[index] for index in unresolved]
        with scaled_lora(model, RETRY_LORA_SCALE):
            responses = generate_responses(retry_examples, processor, model, format_prompt, max_new_tokens, retry=True)

        still_unresolved = []
        for index, response in zip(unresolved, responses):
            histories[index].append(response)
            attempts_used[index] = attempt
            scores, source = extract_four_scores(response)
            log_model_response(f"重试{attempt}", index, response, scores, source)
            if scores is None:
                still_unresolved.append(index)
            else:
                final_scores[index] = scores
                final_responses[index] = response
        unresolved = still_unresolved
    return final_scores, final_responses, histories, attempts_used


def ensure_parent_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def get_rank_output_csv(output_csv: str, rank: int, world_size: int) -> str:
    if world_size == 1:
        return output_csv
    base, extension = os.path.splitext(output_csv)
    return f"{base}_rank{rank}{extension}"


def iter_output_rows(path: str) -> list[dict[str, Any]]:
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return [decode_csv_row(row) for row in csv.DictReader(handle, escapechar=CSV_ESCAPECHAR)]


def encode_csv_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    return value.replace(CSV_CONTROL_PREFIX, CSV_CONTROL_PREFIX * 2).replace("\x00", CSV_CONTROL_PREFIX + "0")


def decode_csv_value(value: Any) -> Any:
    if not isinstance(value, str) or CSV_CONTROL_PREFIX not in value:
        return value
    decoded: list[str] = []
    index = 0
    while index < len(value):
        character = value[index]
        if character != CSV_CONTROL_PREFIX or index + 1 >= len(value):
            decoded.append(character)
            index += 1
            continue
        marker = value[index + 1]
        if marker == CSV_CONTROL_PREFIX:
            decoded.append(CSV_CONTROL_PREFIX)
            index += 2
        elif marker == "0":
            decoded.append("\x00")
            index += 2
        else:
            decoded.append(character)
            index += 1
    return "".join(decoded)


def encode_csv_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: encode_csv_value(value) for key, value in row.items()}


def decode_csv_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: decode_csv_value(value) for key, value in row.items()}


def ensure_output_csv_schema(path: str) -> list[str]:
    ensure_parent_dir(path)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return RESULT_COLUMNS
    with open(path, encoding="utf-8", newline="") as handle:
        existing = next(csv.reader(handle, escapechar=CSV_ESCAPECHAR), [])
    if not existing:
        return RESULT_COLUMNS
    missing = [column for column in RESULT_COLUMNS if column not in existing]
    if not missing:
        return existing
    rows = iter_output_rows(path)
    fieldnames = existing + missing
    temporary = path + ".tmp"
    write_rows(temporary, rows, fieldnames)
    os.replace(temporary, path)
    log(f"Upgraded CSV schema with: {missing}")
    return fieldnames


def write_rows(path: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", quoting=csv.QUOTE_ALL, quotechar='"', doublequote=True, escapechar=CSV_ESCAPECHAR)
        writer.writeheader()
        writer.writerows(encode_csv_row(row) for row in rows)


def append_result_rows(path: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    if not rows:
        return
    exists = os.path.isfile(path) and os.path.getsize(path) > 0
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", quoting=csv.QUOTE_ALL, quotechar='"', doublequote=True, escapechar=CSV_ESCAPECHAR)
        if not exists:
            writer.writeheader()
        writer.writerows(encode_csv_row(row) for row in rows)
        handle.flush()
        os.fsync(handle.fileno())


def row_key(row: dict[str, Any]) -> str:
    path = row.get("image_path") or row.get("image") or ""
    return str(path or row.get("image_name") or row.get("dist_img") or "")


def merge_rank_csvs(output_csv: str, world_size: int) -> None:
    fieldnames = ensure_output_csv_schema(output_csv)
    merged: dict[str, dict[str, Any]] = {}
    for row in iter_output_rows(output_csv):
        merged[row_key(row)] = row
    rank_paths = []
    for rank in range(world_size):
        rank_path = get_rank_output_csv(output_csv, rank, world_size)
        rank_paths.append(rank_path)
        for row in iter_output_rows(rank_path):
            merged[row_key(row)] = row
    write_rows(output_csv, list(merged.values()), fieldnames)
    for rank_path in rank_paths:
        if os.path.isfile(rank_path):
            os.remove(rank_path)


def get_processed_image_keys(path: str) -> set[str]:
    processed = set()
    for row in iter_output_rows(path):
        status = str(row.get("parse_status") or "")
        score = first_valid_numeric(row, ("mean_pred_score", "pred_score", "qwen_score"))
        if score is None:
            continue
        if status and status not in {"initial_ok", "retry_ok"}:
            continue
        image_path = str(row.get("image_path") or row.get("image") or "")
        image_name = str(row.get("image_name") or row.get("dist_img") or get_image_name(image_path))
        if image_path:
            processed.add(image_path)
        if image_name:
            processed.add(image_name)
    return processed


def first_present(row: dict[str, Any], columns: tuple[str, ...]) -> Any:
    for column in columns:
        value = row.get(column)
        if value not in (None, ""):
            return value
    return None


def first_valid_numeric(row: dict[str, Any], columns: tuple[str, ...]) -> Optional[float]:
    for column in columns:
        score = parse_numeric_score(row.get(column))
        if score is not None:
            return score
    return None


def load_metric_scores(output_csv: str) -> tuple[list[dict[str, float]], list[dict[str, float]], int]:
    """返回 (预测四维列表, GT 四维列表, 总行数)。"""
    latest_rows: dict[str, dict[str, Any]] = {}
    for row in iter_output_rows(output_csv):
        latest_rows[row_key(row)] = row

    predictions: list[dict[str, float]] = []
    labels: list[dict[str, float]] = []
    for row in latest_rows.values():
        gt = row.get("ground_truth")
        if not gt:
            continue
        # Re-parse the saved raw model response instead of trusting the cached
        # pred_scores_json. Older CSVs were generated with broken decoding
        # constraints and may contain scores that are not present in the text.
        pred_scores = None
        raw_candidates = [row.get("final_response"), row.get("model_output"), row.get("initial_response")]
        for raw in raw_candidates:
            if not raw:
                continue
            values = [raw]
            try:
                decoded = json.loads(raw) if isinstance(raw, str) and raw.lstrip().startswith("[") else None
                if isinstance(decoded, list):
                    values = decoded
            except json.JSONDecodeError:
                pass
            for value in values:
                parsed, _ = extract_four_scores(value)
                if parsed is not None and all(dim in parsed for dim in DIM_NAMES):
                    pred_scores = parsed
                    break
            if pred_scores is not None:
                break
        if pred_scores is None:
            continue
        label_scores, _ = extract_label_scores(gt)
        if pred_scores and label_scores and all(dim in label_scores for dim in DIM_NAMES):
            predictions.append(pred_scores)
            labels.append(label_scores)
    return predictions, labels, len(latest_rows)


def compute_metrics(
    predictions: list[dict[str, float]], labels: list[dict[str, float]]
) -> dict[str, dict[str, float | int]]:
    metrics: dict[str, dict[str, float | int]] = {}
    for dim in DIM_NAMES:
        pairs = [(p[dim], label[dim]) for p, label in zip(predictions, labels) if dim in p and dim in label]
        if len(pairs) <= 1:
            continue
        preds, labs = zip(*pairs)
        metrics[dim] = {
            "plcc": float(pearsonr(preds, labs).statistic),
            "srcc": float(spearmanr(preds, labs).statistic),
            "n": len(pairs),
        }
    if metrics:
        metrics["Macro Average"] = {
            "plcc": sum(float(values["plcc"]) for values in metrics.values()) / len(metrics),
            "srcc": sum(float(values["srcc"]) for values in metrics.values()) / len(metrics),
            "n": min(int(values["n"]) for values in metrics.values()),
        }
    return metrics


def report_metrics(
    predictions: list[dict[str, float]],
    labels: list[dict[str, float]],
    output_csv: str,
    input_jsonl: str,
) -> dict[str, dict[str, float | int]]:
    metrics = compute_metrics(predictions, labels)
    for dim, values in metrics.items():
        log(f"[{dim}] PLCC: {values['plcc']:.6f} | SRCC: {values['srcc']:.6f} | n={values['n']}")

    report_base = os.path.splitext(output_csv)[0]
    json_path = report_base + "_metrics.json"
    md_path = report_base + "_metrics.md"
    payload = {
        "input_jsonl": os.path.abspath(input_jsonl),
        "score_range": [float(os.environ.get("INFER_SCORE_MIN", "0.01")), float(os.environ.get("INFER_SCORE_MAX", "5.0"))],
        "valid_samples": len(predictions),
        "metrics": metrics,
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("# RichHF-18K Multidimensional Test Metrics\n\n")
        handle.write(f"- Valid samples: {len(predictions)}\n")
        score_min = os.environ.get("INFER_SCORE_MIN", "0.01")
        score_max = os.environ.get("INFER_SCORE_MAX", "5.0")
        handle.write(f"- Score range: {score_min}-{score_max}\n\n")
        handle.write("| Dimension | PLCC | SRCC | N |\n|---|---:|---:|---:|\n")
        for dim, values in metrics.items():
            handle.write(f"| {dim} | {values['plcc']:.6f} | {values['srcc']:.6f} | {values['n']} |\n")
    log(f"Metrics JSON: {json_path}")
    log(f"Metrics Markdown: {md_path}")
    return metrics


def result_row_for_output(
    example: dict[str, Any],
    format_prompt: Optional[str],
    initial_responses: list[str],
    initial_scores: list[Optional[dict[str, float]]],
    retry_scores: Optional[dict[str, float]],
    retry_response: str,
    retry_history: list[str],
    retry_count: int,
    retry_lora_scale: float,
) -> dict[str, Any]:
    if initial_scores[0] is not None:
        final_scores = initial_scores[0]
        final_response = initial_responses[0]
        method = "sample_initial" if len(initial_responses) > 1 else "greedy_initial"
        status = "initial_ok"
    elif retry_scores is not None:
        final_scores = retry_scores
        final_response = retry_response
        method = f"reasoning_retry_lora_scale_{retry_lora_scale:g}_attempt_{retry_count}"
        status = "retry_ok"
    else:
        final_scores = None
        final_response = ""
        method = "unrecovered"
        status = "failed"

    image_path = get_image_path(example)
    input_images = [str(path) for path in example.get("images", [])]
    artifact_crop = next((path for path in input_images if "artifact" in Path(path).parts), "")
    misalignment_crop = next(
        (path for path in input_images if "misalignment" in Path(path).parts), ""
    )
    label_scores, _ = extract_label_scores(example.get("answer"))
    stored_output = final_response or (retry_history[-1] if retry_history else initial_responses[-1])
    overall_pred = final_scores.get("Overall Impression") if final_scores else None
    overall_label = label_scores.get("Overall Impression") if label_scores else None
    _, final_parse_source = extract_four_scores(stored_output)
    row = {
        "image_name": get_image_name(image_path),
        "image_path": image_path,
        "artifact_crop_path": artifact_crop,
        "misalignment_crop_path": misalignment_crop,
        "input_images_json": json.dumps(input_images, ensure_ascii=False),
        "prompt": get_prompt_text(example, format_prompt),
        "label_score": overall_label,
        "ground_truth": example.get("answer"),
        "pred_score": overall_pred,
        "mean_pred_score": overall_pred,
        "sample_count": len(initial_responses),
        "valid_pred_count": int(final_scores is not None),
        "initial_response": initial_responses[0] if len(initial_responses) == 1 else json.dumps(initial_responses, ensure_ascii=False),
        "retry_responses_json": json.dumps(retry_history, ensure_ascii=False),
        "final_response": final_response,
        "model_output": stored_output,
        "model_outputs_json": json.dumps(initial_responses, ensure_ascii=False),
        "pred_scores_json": json.dumps(final_scores, ensure_ascii=False) if final_scores else "",
        "pred_sources_json": json.dumps([final_parse_source], ensure_ascii=False),
        "decode_method": method,
        "retry_count": retry_count,
        "parse_status": status,
        "response": stored_output,
        "image": image_path,
        "problem": get_prompt_text(example, format_prompt),
        "gt_score": overall_label,
        "dist_img": get_image_name(image_path),
        "dmos": overall_label,
        "qwen_score": overall_pred,
    }
    return row


def run_worker(args: argparse.Namespace, rank: int, world_size: int, local_rank: int) -> None:
    started = time.perf_counter()
    inference_seed = int(os.environ.get("INFER_SEED", "20260824")) + rank
    torch.manual_seed(inference_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(inference_seed)
    log(f"Inference seed: {inference_seed}")
    rank_output_csv = get_rank_output_csv(args.output_csv, rank, world_size)
    format_prompt = load_format_prompt(args.format_prompt)
    examples = load_jsonl(args.input_jsonl)
    total_samples = len(examples)

    from transformers import AutoModelForImageTextToText, AutoProcessor

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        device_map: str | dict[str, str] = {"": f"cuda:{local_rank}"}
    else:
        device_map = "auto"
    attention_backend = os.environ.get("INFER_ATTN_IMPLEMENTATION", "").strip()
    model_dtype: str | torch.dtype = torch.bfloat16 if attention_backend == "flash_attention_2" else "auto"
    model_kwargs: dict[str, Any] = {"dtype": model_dtype, "device_map": device_map, "trust_remote_code": True}
    if attention_backend:
        model_kwargs["attn_implementation"] = attention_backend
    log(f"Loading {args.model_name} on {device_map}; attention={attention_backend or 'default'}")
    model = AutoModelForImageTextToText.from_pretrained(args.model_name, **model_kwargs).eval()
    model = load_lora_adapter(model, args.lora_ckpt_path)
    min_pixels = max(1, int(os.environ.get("INFER_MIN_PIXELS", str(MIN_PIXELS))))
    max_pixels = max(min_pixels, int(os.environ.get("INFER_MAX_PIXELS", str(MAX_PIXELS))))
    log(f"Processor min_pixels={min_pixels}, max_pixels={max_pixels}")
    try:
        # Qwen-VL training config names these values min_pixels/max_pixels;
        # passing them directly keeps inference preprocessing identical.
        processor = AutoProcessor.from_pretrained(
            args.model_name, trust_remote_code=True,
            min_pixels=min_pixels, max_pixels=max_pixels,
        )
    except TypeError:
        # Compatibility with older transformers processors that only expose
        # the generic size dictionary.
        processor = AutoProcessor.from_pretrained(
            args.model_name, trust_remote_code=True,
            size={"shortest_edge": min_pixels, "longest_edge": max_pixels},
        )
    processor.tokenizer.padding_side = "left"
    if torch.cuda.is_available():
        for device_idx in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(device_idx)

    if args.overwrite:
        # Each rank owns its shard; rank 0 additionally owns the merged file.
        for path in ({args.output_csv} if rank == 0 else set()):
            if os.path.isfile(path):
                os.remove(path)
        if os.path.isfile(rank_output_csv):
            os.remove(rank_output_csv)
        log("INFER_OVERWRITE=1: cleared previous inference output")
    if rank == 0:
        ensure_output_csv_schema(args.output_csv)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    rank_fieldnames = ensure_output_csv_schema(rank_output_csv)

    processed = get_processed_image_keys(args.output_csv)
    for other_rank in range(world_size):
        processed.update(get_processed_image_keys(get_rank_output_csv(args.output_csv, other_rank, world_size)))
    remaining = [example for example in examples if get_image_path(example) not in processed and get_image_name(get_image_path(example)) not in processed]
    remaining = remaining[rank::world_size]
    direct_strict = os.environ.get("INFER_DIRECT_STRICT", "0") == "1"
    log(
        f"Assigned samples: {len(remaining)}; dataset total: {total_samples}; "
        f"batch size: {args.batch_size}; direct_strict={direct_strict}"
    )

    for start in range(0, len(remaining), args.batch_size):
        candidates = remaining[start : start + args.batch_size]
        batch = []
        for example in candidates:
            missing = [path for path in example.get("images", []) if not os.path.isfile(path)]
            if missing:
                log(f"Skipping missing image: {missing[0]}")
            else:
                batch.append(example)
        if not batch:
            continue

        initial_responses = generate_responses(
            batch,
            processor,
            model,
            format_prompt,
            NORMAL_MAX_NEW_TOKENS,
            retry=direct_strict,
        )
        for index, response in enumerate(initial_responses):
            scores, source = extract_four_scores(response)
            log_model_response("initial", start + index, response, scores, source)
        grouped_responses = [[response] for response in initial_responses]
        grouped_scores = []
        for responses in grouped_responses:
            scores = []
            for response in responses:
                parsed, _ = extract_four_scores(response)
                scores.append(parsed)
            grouped_scores.append(scores)
        failed_indices = [index for index, scores in enumerate(grouped_scores) if scores[0] is None]

        retry_scores: list[Optional[dict[str, float]]] = [None] * len(batch)
        retry_responses = [""] * len(batch)
        retry_histories: list[list[str]] = [[] for _ in batch]
        retry_counts = [0] * len(batch)
        if failed_indices and RETRY_ATTEMPTS > 0:
            log(f"Batch has {len(failed_indices)} invalid outputs; starting targeted retries")
            failed_examples = [batch[index] for index in failed_indices]
            scores, responses, histories, counts = retry_failed_examples(failed_examples, processor, model, format_prompt, RETRY_MAX_NEW_TOKENS)
            for local_index, batch_index in enumerate(failed_indices):
                retry_scores[batch_index] = scores[local_index]
                retry_responses[batch_index] = responses[local_index]
                retry_histories[batch_index] = histories[local_index]
                retry_counts[batch_index] = counts[local_index]
        elif failed_indices:
            log(
                f"Batch has {len(failed_indices)} invalid outputs; retries are disabled "
                "for validation-aligned evaluation"
            )

        output_rows = []
        for index, example in enumerate(batch):
            row = result_row_for_output(
                example, format_prompt,
                grouped_responses[index], grouped_scores[index],
                retry_scores[index], retry_responses[index],
                retry_histories[index], retry_counts[index], RETRY_LORA_SCALE,
            )
            output_rows.append(row)
            preview = summarize_text(row["model_output"], LOG_RESPONSE_CHARS)
            log(f"{start + index + 1}/{len(remaining)} {row['image_name']} | score={row['pred_score']} status={row['parse_status']} retries={row['retry_count']} | {preview}")
        append_result_rows(rank_output_csv, output_rows, rank_fieldnames)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    log_cuda_peak_memory()
    if rank != 0:
        return
    if world_size > 1:
        merge_rank_csvs(args.output_csv, world_size)

    predictions, labels, output_count = load_metric_scores(args.output_csv)
    valid_count = len(predictions)
    failed_count = max(output_count - valid_count, 0)
    log(f"Evaluation | output rows={output_count} valid={valid_count} excluded={failed_count}")
    report_metrics(predictions, labels, args.output_csv, args.input_jsonl)
    log(f"Output CSV: {os.path.abspath(args.output_csv)}")
    log(f"Runtime: {format_seconds(time.perf_counter() - started)}")


def _mp_worker(local_rank: int, world_size: int, args: argparse.Namespace) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", init_method="env://", rank=local_rank, world_size=world_size)
    try:
        run_worker(args, local_rank, world_size, local_rank)
    finally:
        dist.destroy_process_group()


def infer(input_jsonl: str, model_path: str, lora_path: str) -> str:
    args = make_runtime_args(input_jsonl, model_path, lora_path)
    wait_for_gpu_free_memory(MIN_GPU_FREE_GB)

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if not dist.is_initialized():
            dist.init_process_group("nccl", init_method="env://")
        run_worker(args, rank, world_size, local_rank)
    elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
        world_size = torch.cuda.device_count()
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29501")
        log(f"Launching {world_size} data-parallel workers")
        mp.spawn(_mp_worker, args=(world_size, args), nprocs=world_size, join=True)
    else:
        run_worker(args, 0, 1, 0)
    return os.path.abspath(args.output_csv)


def main() -> None:
    cli = parse_args()
    output_csv = infer(cli.input_jsonl, cli.model_path, cli.lora_path)
    log(f"Done: {output_csv}")


if __name__ == "__main__":
    main()
