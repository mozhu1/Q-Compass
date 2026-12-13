#!/usr/bin/env python3
"""Run Q-Compass inference and evaluate a validation or test JSONL.

Images are scaled to the training area (1024 x 768), then aligned to a 32 px grid.
For the reference vLLM run, set INFER_VLLM_PYTHON to the Python executable with
vLLM 0.15.1. Set INFER_BACKEND=transformers to force the portable HF path.

Public API: ``infer(input_jsonl, model_path, lora_path)``.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Optional

# Keep the isolated vLLM workers (including spawned engines) on vLLM's own kernels.
if os.environ.get("QCOMPASS_VLLM_WORKER") == "1":
    sys.modules["flash_attn"] = None

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from jinja2 import Template
from PIL import Image
from scipy.stats import pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_FORMAT_PROMPT_PATH = str(PROJECT_ROOT / "examples/koniq_prompt.jinja")
DEFAULT_INPUT_JSONL = PROJECT_ROOT / "KONIQ/test.jsonl"

# Set the parent directory of the image filenames listed in KONIQ/*.jsonl.
KONIQ_PARENT = Path("/path/to/KONIQ")

# Default generation and retry settings.
NORMAL_MAX_NEW_TOKENS = 2048
RETRY_MAX_NEW_TOKENS = 2048
DEFAULT_BATCH_SIZE = 2
RETRY_ATTEMPTS = 3
RETRY_LORA_SCALE = 0.5
RETRY_TEMPERATURE = 0.6
RETRY_TOP_P = 0.9
RETRY_TOP_K = 40
MIN_GPU_FREE_GB = 20.0
TRAIN_AREA = 1024 * 768
IMAGE_GRID = 32
MAX_PIXELS = 819200
MIN_PIXELS = 3000
LOG_RESPONSE_CHARS = 400
RETRY_INSTRUCTION = (
    "Provide coherent quality reasoning and a score; "
    "do not output garbled or repetitive text."
)

ANSWER_BLOCK_PATTERN = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
FULL_NUMBER_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
KEYWORD_SCORE_PATTERN = re.compile(
    r"(?:answer|score|rating|prediction|pred|\u5206\u6570|\u8bc4\u5206)\s*[:\uff1a=]?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))",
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
    "original_size",
    "input_size",
    "image_tokens",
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
        log(
            f"GPU {device_idx} peak memory: allocated={allocated:.2f} GiB, "
            f"reserved={reserved:.2f} GiB"
        )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", help="Qwen-VL base model name or local path")
    parser.add_argument("lora_path", help="LoRA adapter directory")
    parser.add_argument("dataset_jsonl", nargs="?", help="Validation or test JSONL (default: KONIQ/test.jsonl)")
    parser.add_argument("--input-jsonl", help="Alternative to the third positional JSONL argument")
    args = parser.parse_args(argv)
    if args.dataset_jsonl is not None and args.input_jsonl is not None:
        parser.error("Pass the JSONL either as the third argument or with --input-jsonl, not both.")
    args.input_jsonl = args.input_jsonl or args.dataset_jsonl or str(DEFAULT_INPUT_JSONL)
    return args


def dataset_tag(input_jsonl: str) -> str:
    path = Path(input_jsonl).resolve()
    known = {
        "agiqa3k": "agiqa3k",
        "agiqa": "agiqa",
        "csiq": "csiq",
        "kadid": "kadid",
        "koniq": "koniq",
        "livec": "livec",
        "challengedb_release": "livec",
        "pipal": "pipal",
        "spaq": "spaq",
    }
    for part in reversed(path.parts):
        tag = known.get(part.lower())
        if tag:
            split = path.stem.lower()
            return tag if split == "all" else f"{tag}_{split}"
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
    output_dir = Path(
        os.environ.get("INFER_OUTPUT_DIR", str(PROJECT_ROOT / "outputs" / "csv"))
    ).expanduser()
    return str(
        output_dir
        / f"output_{model_tag}_{checkpoint_tag(lora_path)}_{dataset_tag(input_jsonl)}_area{TRAIN_AREA}.csv"
    )


def make_runtime_args(input_jsonl: str, model_path: str, lora_path: str) -> argparse.Namespace:
    if not os.path.isfile(input_jsonl):
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")
    if not os.path.isdir(lora_path):
        raise FileNotFoundError(f"LoRA adapter not found: {lora_path}")
    adapter = Path(lora_path)
    if (adapter / "lora_adapter/adapter_config.json").is_file() and not (adapter / "adapter_config.json").is_file():
        adapter = adapter / "lora_adapter"
    return argparse.Namespace(
        input_jsonl=str(input_jsonl),
        model_name=str(model_path),
        lora_ckpt_path=str(adapter),
        format_prompt=DEFAULT_FORMAT_PROMPT_PATH,
        output_csv=output_path(input_jsonl, model_path, lora_path),
        # Tune batch size without changing the generation policy.
        batch_size=max(1, int(os.environ.get("INFER_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)))),
    )


def wait_for_gpu_free_memory(min_free_gb: float, interval_seconds: float = 8.0) -> None:
    if min_free_gb <= 0 or not torch.cuda.is_available():
        return
    threshold = min_free_gb * 1024**3
    while True:
        stats = []
        ready = True
        for device_idx in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
            if threshold >= total_bytes:
                raise ValueError(
                    f"GPU {device_idx} has only {total_bytes / 1024**3:.1f} GiB total memory, "
                    f"below the {min_free_gb:g} GiB free-memory threshold. "
                    "Use a larger GPU or set INFER_MIN_FREE_GB to a lower value."
                )
            stats.append(f"GPU {device_idx}: {free_bytes / 1024**3:.1f}/{total_bytes / 1024**3:.1f} GiB free")
            ready &= free_bytes > threshold
        log(" | ".join(stats))
        if ready:
            return
        time.sleep(interval_seconds)


def is_valid_score(score: Optional[float]) -> bool:
    return score is not None and 0.0 <= float(score) <= 5.0


def parse_numeric_score(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not FULL_NUMBER_PATTERN.fullmatch(text):
        return None
    score = float(text)
    return score if is_valid_score(score) else None


def extract_score(text: Any) -> tuple[Optional[float], str]:
    """Parse a model score with the legacy three-stage fallback policy."""
    if text is None:
        return None, "none"

    normalized = html.unescape(str(text)).strip()
    matches = list(ANSWER_BLOCK_PATTERN.finditer(normalized))
    for match in reversed(matches):
        for candidate in reversed(NUMBER_PATTERN.findall(match.group(1).strip())):
            score = parse_numeric_score(candidate)
            if score is not None:
                return score, "answer_tag"

    for candidate in reversed(KEYWORD_SCORE_PATTERN.findall(normalized)):
        score = parse_numeric_score(candidate)
        if score is not None:
            return score, "keyword_fallback"

    for candidate in reversed(NUMBER_PATTERN.findall(normalized)):
        score = parse_numeric_score(candidate)
        if score is not None:
            return score, "last_number_fallback"

    return None, "invalid_or_missing_score"


def is_suspicious_prediction(text: Any, score: Optional[float], source: str) -> bool:
    """Reject scores accidentally parsed from repetitive or garbled output."""
    if score is None:
        return False
    normalized = html.unescape(str(text or ""))
    has_iqa_reasoning = IQA_REASONING_PATTERN.search(normalized) is not None
    if source in {"keyword_fallback", "last_number_fallback"}:
        return float(score) == 0.0 or not has_iqa_reasoning
    if float(score) != 0.0:
        return False
    if source != "answer_tag":
        return True
    return not has_iqa_reasoning


def extract_usable_score(text: Any) -> tuple[Optional[float], str]:
    score, source = extract_score(text)
    if is_suspicious_prediction(text, score, source):
        return None, "suspicious_zero_output"
    return score, source


def extract_label_score(value: Any) -> tuple[Optional[float], str]:
    """Labels may be plain numbers; model responses may not."""
    score, source = extract_score(value)
    if score is not None:
        return score, source
    direct = parse_numeric_score(value)
    if direct is not None:
        return direct, "plain_number"
    text = html.unescape(str(value or ""))
    keyword_matches = KEYWORD_SCORE_PATTERN.findall(text)
    candidates = keyword_matches or NUMBER_PATTERN.findall(text)
    for candidate in reversed(candidates):
        score = parse_numeric_score(candidate)
        if score is not None:
            return score, "label_fallback"
    return None, "none"


def mean_valid(values: list[Optional[float]]) -> Optional[float]:
    valid = [float(value) for value in values if is_valid_score(value)]
    return sum(valid) / len(valid) if valid else None


def summarize_text(text: str, max_chars: int) -> str:
    compact = text.replace("\n", "\\n")
    return compact if len(compact) <= max_chars else compact[:max_chars] + "..."


def load_format_prompt(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def load_jsonl(path: str) -> list[dict[str, Any]]:
    examples = []
    normalized_dmos = Path(path).name.lower() == "csiq_all_local.jsonl"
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
            image_root = Path(os.environ.get("KONIQ_PARENT", str(KONIQ_PARENT))).expanduser()
            images = []
            for image_path in example["images"]:
                image_path = Path(image_path).expanduser()
                if not image_path.is_absolute():
                    if not image_root.is_dir():
                        raise FileNotFoundError(
                            "Set KONIQ_PARENT in infer_iqa.py or the environment "
                            "to the directory containing the dataset images."
                        )
                    image_path = image_root / image_path
                images.append(str(image_path))
            example["images"] = images
            # Only this evaluation manifest stores normalized distortion (higher is worse).
            if normalized_dmos:
                example["_normalized_dmos"] = True
            examples.append(example)
    return examples


def get_prompt_text(example: dict[str, Any], format_prompt: Optional[str]) -> str:
    prompt = str(example["problem"])
    if format_prompt:
        prompt = Template(format_prompt.strip()).render(content=prompt)
    return prompt


def build_messages(
    example: dict[str, Any], format_prompt: Optional[str], retry: bool = False
) -> list[dict[str, Any]]:
    prompt = get_prompt_text(example, format_prompt)
    if retry:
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


def target_size(size: tuple[int, int]) -> tuple[int, int]:
    """Match training area, rounding each axis once to the Qwen3-VL visual grid."""
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size {size}")
    scale = math.sqrt(TRAIN_AREA / (width * height))
    u, v = width * scale / IMAGE_GRID, height * scale / IMAGE_GRID
    cols, rows = max(1, round(u)), max(1, round(v))
    max_cells = MAX_PIXELS // IMAGE_GRID**2
    if cols * rows > max_cells:
        # Round down when nearest-grid rounding exceeds the processor budget.
        cols = min(max_cells, max(1, math.floor(u)))
        rows = min(max_cells, max(1, math.floor(v)))
    return cols * IMAGE_GRID, rows * IMAGE_GRID


def resize_image(image: Image.Image) -> Image.Image:
    return image.convert("RGB").resize(target_size(image.size), Image.Resampling.BICUBIC)


def load_images(image_paths: list[str]) -> list[Image.Image]:
    images = []
    for image_path in image_paths:
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        with Image.open(image_path) as image:
            images.append(resize_image(image))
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


class AnswerSuffixLogitsProcessor:
    """Leave reasoning free, then enforce a legal 0.00-5.00 answer suffix."""

    terminal = -1

    def __init__(
        self,
        sequences: list[list[int]],
        answer_start_ids: list[int],
        input_len: int,
        eos_token_id: int,
    ) -> None:
        self.answer_start_ids = answer_start_ids
        self.input_len = input_len
        self.eos_token_id = eos_token_id
        self.trie: dict[int, Any] = {}
        for sequence in sequences:
            node = self.trie
            for token_id in sequence:
                node = node.setdefault(token_id, {})
            node[self.terminal] = {}

    def _answer_start(self, generated: list[int]) -> Optional[int]:
        width = len(self.answer_start_ids)
        for start in range(len(generated) - width, -1, -1):
            if generated[start : start + width] == self.answer_start_ids:
                return start
        return None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        for row_idx in range(input_ids.shape[0]):
            generated = input_ids[row_idx, self.input_len :].tolist()
            answer_start = self._answer_start(generated)
            if answer_start is None:
                continue

            node = self.trie
            for token_id in generated[answer_start:]:
                if token_id not in node:
                    node = {}
                    break
                node = node[token_id]
            allowed = [token_id for token_id in node if token_id != self.terminal]
            if self.terminal in node:
                allowed.append(self.eos_token_id)
            if not allowed:
                allowed = [self.eos_token_id]

            allowed_tensor = torch.tensor(allowed, device=scores.device, dtype=torch.long)
            allowed_scores = scores[row_idx, allowed_tensor].clone()
            scores[row_idx].fill_(torch.finfo(scores.dtype).min)
            scores[row_idx, allowed_tensor] = allowed_scores
        return scores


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
    if images and "image_grid_thw" in inputs:
        patch = processor.image_processor.patch_size
        actual = [(w * patch, h * patch) for _, h, w in inputs["image_grid_thw"].tolist()]
        if actual != [image.size for image in images]:
            raise RuntimeError(f"Processor resized the aligned input again: {actual}")
        if not getattr(processor, "_logged_grid", False):
            w, h = actual[0]
            log(f"Model input {w}x{h}, visual tokens={w*h//IMAGE_GRID**2}")
            processor._logged_grid = True
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
    }
    if retry:
        from transformers import LogitsProcessorList

        kwargs.update(
            do_sample=True,
            repetition_penalty=1.05,
            temperature=RETRY_TEMPERATURE,
            top_p=RETRY_TOP_P,
            top_k=RETRY_TOP_K,
        )
        tokenizer = processor.tokenizer
        if tokenizer.eos_token_id is None:
            raise ValueError("Answer suffix constraint requires tokenizer.eos_token_id")
        sequences = [
            tokenizer.encode(f"<answer>{score / 100:.2f}</answer>", add_special_tokens=False)
            for score in range(501)
        ]
        answer_start_ids = tokenizer.encode("<answer>", add_special_tokens=False)
        kwargs["logits_processor"] = LogitsProcessorList(
            [
                AnswerSuffixLogitsProcessor(
                    sequences,
                    answer_start_ids,
                    inputs["input_ids"].shape[1],
                    tokenizer.eos_token_id,
                )
            ]
        )
        kwargs["eos_token_id"] = tokenizer.eos_token_id
    else:
        kwargs.update(temperature=1.0, top_p=1.0, top_k=50, stop_strings=["</answer>"], tokenizer=processor.tokenizer)

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **kwargs)
    input_len = inputs["input_ids"].shape[1]
    responses = processor.batch_decode(output_ids[:, input_len:], skip_special_tokens=True)
    return [trim_after_answer(response) for response in responses]


def retry_failed_examples(
    examples: list[dict[str, Any]],
    processor: Any,
    model: torch.nn.Module,
    format_prompt: Optional[str],
    max_new_tokens: int,
) -> tuple[list[Optional[float]], list[str], list[list[str]], list[int]]:
    final_scores: list[Optional[float]] = [None] * len(examples)
    final_responses = [""] * len(examples)
    histories: list[list[str]] = [[] for _ in examples]
    attempts_used = [0] * len(examples)
    unresolved = list(range(len(examples)))

    for attempt in range(1, RETRY_ATTEMPTS + 1):
        if not unresolved:
            break
        retry_examples = [examples[index] for index in unresolved]
        with scaled_lora(model, RETRY_LORA_SCALE):
            responses = generate_responses(
                retry_examples,
                processor,
                model,
                format_prompt,
                max_new_tokens,
                retry=True,
            )

        still_unresolved = []
        for index, response in zip(unresolved, responses):
            histories[index].append(response)
            attempts_used[index] = attempt
            score, _ = extract_usable_score(response)
            if score is None:
                still_unresolved.append(index)
            else:
                final_scores[index] = score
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
    """Make NUL-bearing model text readable by Python 3.10's CSV parser."""
    if not isinstance(value, str):
        return value
    return value.replace(CSV_CONTROL_PREFIX, CSV_CONTROL_PREFIX * 2).replace(
        "\x00", CSV_CONTROL_PREFIX + "0"
    )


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
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
            quoting=csv.QUOTE_ALL,
            quotechar='"',
            doublequote=True,
            escapechar=CSV_ESCAPECHAR,
        )
        writer.writeheader()
        writer.writerows(encode_csv_row(row) for row in rows)


def append_result_rows(
    path: str, rows: list[dict[str, Any]], fieldnames: list[str]
) -> None:
    if not rows:
        return
    exists = os.path.isfile(path) and os.path.getsize(path) > 0
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
            quoting=csv.QUOTE_ALL,
            quotechar='"',
            doublequote=True,
            escapechar=CSV_ESCAPECHAR,
        )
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


def load_metric_scores(
    output_csv: str, exclude_names: frozenset[str] = frozenset()
) -> tuple[list[float], list[float], int]:
    latest_rows: dict[str, dict[str, Any]] = {}
    for row in iter_output_rows(output_csv):
        if row.get("image_name") not in exclude_names:
            latest_rows[row_key(row)] = row

    predictions = []
    labels = []
    for row in latest_rows.values():
        prediction = first_valid_numeric(row, ("mean_pred_score", "pred_score", "qwen_score"))
        label, _ = extract_label_score(
            first_present(row, ("label_score", "gt_score", "dmos", "ground_truth"))
        )
        if prediction is not None and label is not None:
            predictions.append(prediction)
            labels.append(label)
    return predictions, labels, len(latest_rows)


def compute_iqa_metrics(predictions: list[float], labels: list[float]) -> dict[str, Optional[float]]:
    """Calculate all metrics from the same unmodified prediction/label pairs."""
    if len(predictions) != len(labels):
        raise ValueError("Predictions and labels must have the same length.")
    if not all(math.isfinite(value) for value in predictions + labels):
        raise ValueError("Predictions and labels must be finite.")
    metrics: dict[str, Optional[float]] = {"PLCC": None, "SRCC": None, "MAE": None, "RMSE": None}
    if not predictions:
        return metrics
    errors = [prediction - label for prediction, label in zip(predictions, labels)]
    metrics["MAE"] = math.fsum(abs(error) for error in errors) / len(errors)
    metrics["RMSE"] = math.sqrt(math.fsum(error * error for error in errors) / len(errors))
    if len(predictions) > 1 and len(set(predictions)) > 1 and len(set(labels)) > 1:
        metrics["PLCC"] = float(pearsonr(predictions, labels).statistic)
        metrics["SRCC"] = float(spearmanr(predictions, labels).statistic)
    return metrics


def save_metric_summary(args: argparse.Namespace, total_samples: int) -> str:
    predictions, labels, output_count = load_metric_scores(args.output_csv)
    valid_count = len(predictions)
    excluded_count = output_count - valid_count
    metrics = compute_iqa_metrics(predictions, labels)
    log(f"Evaluation | dataset={args.input_jsonl} total={total_samples} output rows={output_count} valid={valid_count} excluded={excluded_count}")
    for name, value in metrics.items():
        log(f"{name}: {value:.6f}" if value is not None else f"{name}: undefined (insufficient data or constant scores)")
    summary = {
        "input_jsonl": os.path.abspath(args.input_jsonl),
        "model_path": args.model_name,
        "lora_path": os.path.abspath(args.lora_ckpt_path),
        "output_csv": os.path.abspath(args.output_csv),
        "backend": getattr(args, "backend", "transformers"),
        "training_area": TRAIN_AREA,
        "image_grid": IMAGE_GRID,
        "max_pixels": MAX_PIXELS,
        "total_samples": total_samples,
        "output_rows": output_count,
        "valid_pairs": valid_count,
        "excluded_rows": excluded_count,
        "missing_samples": max(total_samples - output_count, 0),
        **metrics,
    }
    # Keep all LIVE Challenge scores and report the same test split as the benchmark.
    if Path(args.input_jsonl).name.lower() == "livec_all_local.jsonl":
        practice = frozenset(f"t{i}.bmp" for i in range(1, 8))
        test_p, test_y, test_n = load_metric_scores(args.output_csv, practice)
        summary["livew_test"] = {
            "output_rows": test_n,
            "valid_pairs": len(test_p),
            **compute_iqa_metrics(test_p, test_y),
        }
        log(f"LiveW test excluding practice images | {summary['livew_test']}")
    summary_path = Path(args.output_csv).with_suffix(".metrics.json")
    ensure_parent_dir(str(summary_path))
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log(f"Metrics JSON: {summary_path.resolve()}")
    return str(summary_path.resolve())


def result_row_for_output(
    example: dict[str, Any],
    format_prompt: Optional[str],
    initial_responses: list[str],
    initial_infos: list[tuple[Optional[float], str]],
    retry_score: Optional[float],
    retry_response: str,
    retry_history: list[str],
    retry_count: int,
    retry_lora_scale: float,
) -> dict[str, Any]:
    initial_score = mean_valid([score for score, _ in initial_infos])
    if initial_score is not None:
        final_score = initial_score
        final_response, (_, source) = next(
            (response, info)
            for response, info in zip(initial_responses, initial_infos)
            if info[0] is not None
        )
        method = "sample_initial" if len(initial_responses) > 1 else "greedy_initial"
        status = "initial_ok"
    elif retry_score is not None:
        final_score = retry_score
        final_response = retry_response
        _, source = extract_usable_score(retry_response)
        method = f"reasoning_retry_lora_scale_{retry_lora_scale:g}_attempt_{retry_count}"
        status = "retry_ok"
    else:
        final_score = None
        final_response = ""
        source = "none"
        method = "unrecovered"
        status = "failed"

    image_path = get_image_path(example)
    label_score, _ = extract_label_score(example.get("answer"))
    if example.get("_normalized_dmos") and label_score is not None:
        label_score = round(5 - label_score, 2)
    original_size = input_size = ""
    tokens = None
    if image_path and os.path.isfile(image_path):
        with Image.open(image_path) as image:
            original_size = "%dx%d" % image.size
            w, h = target_size(image.size)
            input_size = f"{w}x{h}"
            tokens = w * h // IMAGE_GRID**2
    stored_output = final_response or (retry_history[-1] if retry_history else initial_responses[-1])
    row = {
        "image_name": get_image_name(image_path),
        "image_path": image_path,
        "original_size": original_size,
        "input_size": input_size,
        "image_tokens": tokens,
        "prompt": get_prompt_text(example, format_prompt),
        "label_score": label_score,
        "ground_truth": example.get("answer"),
        "pred_score": final_score,
        "mean_pred_score": final_score,
        "sample_count": len(initial_responses),
        "valid_pred_count": int(final_score is not None),
        "initial_response": (
            initial_responses[0]
            if len(initial_responses) == 1
            else json.dumps(initial_responses, ensure_ascii=False)
        ),
        "retry_responses_json": json.dumps(retry_history, ensure_ascii=False),
        "final_response": final_response,
        "model_output": stored_output,
        "model_outputs_json": json.dumps(initial_responses, ensure_ascii=False),
        "pred_scores_json": json.dumps([final_score], ensure_ascii=False),
        "pred_sources_json": json.dumps([source], ensure_ascii=False),
        "decode_method": method,
        "retry_count": retry_count,
        "parse_status": status,
        # Aliases retain compatibility when appending to an older custom schema.
        "response": stored_output,
        "image": image_path,
        "problem": get_prompt_text(example, format_prompt),
        "gt_score": label_score,
        "dist_img": get_image_name(image_path),
        "dmos": label_score,
        "qwen_score": final_score,
    }
    return row


def prepare_vllm_model(base: Path, adapter: Path, dest: Path) -> None:
    """Fuse standard Q-Compass linear LoRA tensors in FP32, rounding once to BF16."""
    from safetensors.torch import load_file, save_file

    cfg = json.loads((adapter / "adapter_config.json").read_text())
    unsupported = ("fan_in_fan_out", "use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "modules_to_save")
    if cfg.get("bias") != "none" or any(cfg.get(k) for k in unsupported):
        raise ValueError("This adapter needs INFER_BACKEND=transformers")
    scale = cfg["lora_alpha"] / cfg["r"]
    delta = dict(load_file(adapter / "adapter_model.safetensors"))
    if not delta:
        raise ValueError("Empty adapter")
    for src in base.iterdir():
        if src.suffix in {".json", ".txt", ".jinja", ".model"}:
            shutil.copyfile(src, dest / src.name)
    for shard in sorted(base.glob("model*.safetensors")):
        tensors = load_file(shard)
        for name, weight in tensors.items():
            prefix = "base_model.model." + name.removesuffix(".weight")
            a = delta.pop(prefix + ".lora_A.weight", None)
            if a is None:
                continue
            b = delta.pop(prefix + ".lora_B.weight")
            tensors[name] = torch.addmm(weight.float(), b.float(), a.float(), alpha=scale).to(torch.bfloat16)
        save_file(tensors, dest / shard.name, metadata={"format": "pt"})
        del tensors
    if delta:
        raise ValueError(f"Unmatched LoRA weights, e.g. {next(iter(delta))}")


def vllm_greedy_worker(model_dir: str, jobs_file: str, template_path: str) -> None:
    """Isolated process so the engine releases its GPU before PEFT retries."""
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    processor = AutoProcessor.from_pretrained(model_dir)
    template = load_format_prompt(template_path)
    params = SamplingParams(
        n=1, temperature=0.0, top_p=1, top_k=-1, repetition_penalty=1.0,
        max_tokens=NORMAL_MAX_NEW_TOKENS, stop=["</answer>"], include_stop_str_in_output=True,
    )
    engine = LLM(
        model=model_dir, dtype="bfloat16", tensor_parallel_size=1, max_model_len=3328,
        max_num_seqs=24, max_num_batched_tokens=4096, gpu_memory_utilization=0.94,
        limit_mm_per_prompt={"image": 1, "video": 0}, generation_config="vllm",
        mm_processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                            "cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16, 20, 24]},
        seed=42, disable_log_stats=True,
    )
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    with open(jobs_file, encoding="utf-8") as jobs:
        for line in jobs:
            job = json.loads(line)
            requests = []
            for example in job["examples"]:
                prompt = processor.apply_chat_template(
                    build_messages(example, template), tokenize=False, add_generation_prompt=True
                )
                image, = load_images(example["images"])
                requests.append({"prompt": prompt, "multi_modal_data": {"image": image}})
            outputs = engine.generate(requests, params, use_tqdm=False)
            records = []
            for request, output in zip(requests, outputs, strict=True):
                w, h = request["multi_modal_data"]["image"].size
                tokens = output.prompt_token_ids.count(image_token_id)
                if tokens != w * h // IMAGE_GRID**2:
                    raise RuntimeError(f"Unexpected visual token count {tokens} for {w}x{h}")
                records.append(output.outputs[0].text)
            path = Path(job["output"])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
            log(f"Finished {path.name} ({len(records)} images)")


def reference_python(args: argparse.Namespace) -> Optional[str]:
    """Use the experiment backend when available. Keep the HF path for other installs."""
    backend = os.environ.get("INFER_BACKEND", "auto")
    if backend not in {"auto", "vllm", "transformers"}:
        raise ValueError("INFER_BACKEND must be auto, vllm or transformers")
    if backend == "transformers":
        return None
    python = os.environ.get("INFER_VLLM_PYTHON")
    if backend == "auto" and not python:
        try:
            if metadata.version("vllm") != "0.15.1":
                return None
        except metadata.PackageNotFoundError:
            return None
    if not torch.cuda.is_available() or "RANK" in os.environ:
        if backend == "vllm":
            raise ValueError("Run vLLM directly with CUDA_VISIBLE_DEVICES, without torchrun")
        return None
    base = Path(args.model_name)
    if not (base / "config.json").is_file() or not list(base.glob("model*.safetensors")):
        if backend == "vllm":
            raise ValueError("Reference vLLM inference requires a local safetensors base model")
        return None
    return python or sys.executable


def run_vllm(args: argparse.Namespace, python: str) -> None:
    """Keep original 168-image batches and retry invalid outputs in dataset order."""
    examples = load_jsonl(args.input_jsonl)
    template = load_format_prompt(args.format_prompt)
    fields = ensure_output_csv_schema(args.output_csv)
    done = get_processed_image_keys(args.output_csv)
    pending = [i for i, example in enumerate(examples) if get_image_path(example) not in done]
    if not pending:
        save_metric_summary(args, len(examples))
        return
    if any(len(examples[i]["images"]) != 1 for i in pending):
        raise ValueError("Use INFER_BACKEND=transformers for multi-image requests")

    base = Path(args.model_name).resolve()
    adapter = Path(args.lora_ckpt_path).resolve()
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    cards = devices.split(",") if devices else [str(i) for i in range(torch.cuda.device_count())]
    chunk = 168
    batches = [pending[i:i+chunk] for i in range(0, len(pending), chunk)]
    cards = cards[:len(batches)]
    env = dict(os.environ, QCOMPASS_VLLM_WORKER="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
               TOKENIZERS_PARALLELISM="false")
    env.setdefault("OMP_NUM_THREADS", "6")
    env.setdefault("MKL_NUM_THREADS", "6")
    stubs = Path("/usr/local/cuda/lib64/stubs")
    if stubs.is_dir():
        env["LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(stubs), env.get("LIBRARY_PATH")]))
    workdir = os.environ.get("INFER_TEMP_DIR")
    required = sum(p.stat().st_size for p in base.glob("model*.safetensors")) + 2**30
    if not workdir:
        workdir = next((p for p in ("/dev/shm", tempfile.gettempdir(), str(Path(args.output_csv).parent))
                        if os.path.isdir(p) and os.access(p, os.W_OK) and shutil.disk_usage(p).free > required), None)
    if not workdir or shutil.disk_usage(workdir).free < required:
        raise OSError(f"Set INFER_TEMP_DIR to a directory with {required/2**30:.1f} GiB free for merged weights")
    log(f"vLLM greedy | GPUs={cards} images={len(pending)} area={TRAIN_AREA} grid={IMAGE_GRID}")
    with tempfile.TemporaryDirectory(dir=workdir, prefix="qcompass_area_") as tmp:
        root = Path(tmp)
        model_dir = root / "model"
        model_dir.mkdir()
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(min(8, previous_threads))
            prepare_vllm_model(base, adapter, model_dir)
        finally:
            torch.set_num_threads(previous_threads)
        processes = []
        try:
            for rank, card in enumerate(cards):
                jobs_file = root / f"jobs{rank}.jsonl"
                with jobs_file.open("w", encoding="utf-8") as jobs:
                    for j in range(rank, len(batches), len(cards)):
                        job = {"examples": [examples[i] for i in batches[j]], "output": str(root/f"{j}.json")}
                        print(json.dumps(job, ensure_ascii=False), file=jobs)
                command = [python, "-u", str(Path(__file__).resolve()), "--_vllm-worker",
                           str(model_dir), str(jobs_file), args.format_prompt]
                processes.append(subprocess.Popen(command, env=dict(env, CUDA_VISIBLE_DEVICES=card.strip())))
            for process in processes:
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, process.args)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                process.wait()
        responses = {}
        for j, indices in enumerate(batches):
            texts = json.loads((root/f"{j}.json").read_text(encoding="utf-8"))
            responses.update(zip(indices, texts, strict=True))

    infos = {i: extract_usable_score(text) for i, text in responses.items()}
    failed = [i for i in pending if infos[i][0] is None]
    retries = {}
    if failed:
        log(f"Retrying {len(failed)} invalid responses")
        torch.manual_seed(42)
        model, processor = load_hf_model(args, {"": "cuda:0"})
        for start in range(0, len(failed), 8):
            ids = failed[start:start+8]
            torch.manual_seed(42 + ids[0])
            results = retry_failed_examples([examples[i] for i in ids], processor, model, template, RETRY_MAX_NEW_TOKENS)
            retries.update(zip(ids, zip(*results, strict=True), strict=True))
    for indices in batches:
        rows = []
        for i in indices:
            retry = retries.get(i, (None, "", [], 0))
            rows.append(result_row_for_output(examples[i], template, [responses[i]], [infos[i]],
                                              *retry, RETRY_LORA_SCALE))
        append_result_rows(args.output_csv, rows, fields)
    save_metric_summary(args, len(examples))


def load_hf_model(args: argparse.Namespace, device_map: str | dict[str, str]):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    attention_backend = os.environ.get("INFER_ATTN_IMPLEMENTATION", "").strip()
    model_dtype: str | torch.dtype = (
        torch.bfloat16 if attention_backend == "flash_attention_2" else "auto"
    )
    model_kwargs: dict[str, Any] = {
        "dtype": model_dtype,
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if attention_backend:
        model_kwargs["attn_implementation"] = attention_backend
    log(
        f"Loading {args.model_name} on {device_map}; "
        f"attention={attention_backend or 'default'}"
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, **model_kwargs
    ).eval()
    model = load_lora_adapter(model, args.lora_ckpt_path)
    log(f"Aspect-preserving resize | area={TRAIN_AREA}, grid={IMAGE_GRID}, max_pixels={MAX_PIXELS}")
    processor = AutoProcessor.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS},
    )
    processor.tokenizer.padding_side = "left"
    return model, processor


def run_worker(args: argparse.Namespace, rank: int, world_size: int, local_rank: int) -> None:
    started = time.perf_counter()
    rank_output_csv = get_rank_output_csv(args.output_csv, rank, world_size)
    format_prompt = load_format_prompt(args.format_prompt)
    examples = load_jsonl(args.input_jsonl)
    total_samples = len(examples)

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        device_map: str | dict[str, str] = {"": f"cuda:{local_rank}"}
    else:
        device_map = "auto"
    model, processor = load_hf_model(args, device_map)
    if torch.cuda.is_available():
        for device_idx in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(device_idx)

    if rank == 0:
        ensure_output_csv_schema(args.output_csv)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    rank_fieldnames = ensure_output_csv_schema(rank_output_csv)

    processed = get_processed_image_keys(args.output_csv)
    for other_rank in range(world_size):
        processed.update(get_processed_image_keys(get_rank_output_csv(args.output_csv, other_rank, world_size)))
    remaining = [
        example
        for example in examples
        if get_image_path(example) not in processed
        and get_image_name(get_image_path(example)) not in processed
    ]
    remaining = remaining[rank::world_size]
    log(
        f"Assigned samples: {len(remaining)}; dataset total: {total_samples}; "
        f"batch size: {args.batch_size}"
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
        )
        grouped_responses = [[response] for response in initial_responses]
        grouped_infos = [
            [extract_usable_score(response) for response in responses]
            for responses in grouped_responses
        ]
        failed_indices = [
            index
            for index, infos in enumerate(grouped_infos)
            if mean_valid([score for score, _ in infos]) is None
        ]

        retry_scores: list[Optional[float]] = [None] * len(batch)
        retry_responses = [""] * len(batch)
        retry_histories: list[list[str]] = [[] for _ in batch]
        retry_counts = [0] * len(batch)
        if failed_indices:
            log(f"Batch has {len(failed_indices)} invalid outputs; starting targeted retries")
            failed_examples = [batch[index] for index in failed_indices]
            torch.manual_seed(42 + start + failed_indices[0])
            scores, responses, histories, counts = retry_failed_examples(
                failed_examples, processor, model, format_prompt, RETRY_MAX_NEW_TOKENS
            )
            for local_index, batch_index in enumerate(failed_indices):
                retry_scores[batch_index] = scores[local_index]
                retry_responses[batch_index] = responses[local_index]
                retry_histories[batch_index] = histories[local_index]
                retry_counts[batch_index] = counts[local_index]

        output_rows = []
        for index, example in enumerate(batch):
            row = result_row_for_output(
                example,
                format_prompt,
                grouped_responses[index],
                grouped_infos[index],
                retry_scores[index],
                retry_responses[index],
                retry_histories[index],
                retry_counts[index],
                RETRY_LORA_SCALE,
            )
            output_rows.append(row)
            preview = summarize_text(row["model_output"], LOG_RESPONSE_CHARS)
            log(
                f"{start + index + 1}/{len(remaining)} {row['image_name']} | "
                f"score={row['pred_score']} status={row['parse_status']} retries={row['retry_count']} | {preview}"
            )
        append_result_rows(rank_output_csv, output_rows, rank_fieldnames)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    log_cuda_peak_memory()
    if rank != 0:
        return
    if world_size > 1:
        merge_rank_csvs(args.output_csv, world_size)

    save_metric_summary(args, total_samples)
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
    """Run inference and return the generated CSV path."""
    args = make_runtime_args(input_jsonl, model_path, lora_path)
    python = reference_python(args)
    args.backend = "vllm" if python else "transformers"
    args.output_csv = str(Path(args.output_csv).with_suffix(f".{args.backend}.csv"))
    min_free = float(os.environ.get("INFER_MIN_FREE_GB", str(MIN_GPU_FREE_GB)))
    if python:
        # mem_get_info creates a CUDA context on every device. Release those
        # contexts before vLLM reserves its KV cache on 24 GiB GPUs.
        if min_free > 0:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_wait-gpu", str(min_free)], check=True)
        run_vllm(args, python)
        return os.path.abspath(args.output_csv)
    wait_for_gpu_free_memory(min_free)
    log("Using Transformers greedy decoding with training-area resize")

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
    if sys.argv[1:2] == ["--_wait-gpu"]:
        wait_for_gpu_free_memory(float(sys.argv[2]))
    elif sys.argv[1:2] == ["--_vllm-worker"]:
        vllm_greedy_worker(*sys.argv[2:])
    else:
        main()
