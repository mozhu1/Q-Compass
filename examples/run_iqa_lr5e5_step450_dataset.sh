#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    echo "Usage: $0 <physical_gpu_id> <dataset_name> <input_jsonl>" >&2
    exit 2
fi

ROOT_DIR=/root/cz/lq/Q-Compass-full
GPU_ID=$1
DATASET_NAME=$2
INPUT_JSONL=$3
PYTHON_BIN=/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python
MODEL_PATH=Qwen/Qwen3-VL-4B-Instruct
LORA_PATH="$ROOT_DIR/checkpoints/qcompass_koniq_qwen3vl4b_grpo_lr5e_5/koniq_qwen3vl4b_lora_grpo_b128_h100x2_lr5e_5/global_step_450/actor/lora_adapter"
RUN_ROOT="$ROOT_DIR/outputs/eval_qwen3vl4b_lr5e5_step450_20260815"
OUTPUT_DIR="$RUN_ROOT/csv"
LOG_DIR="$RUN_ROOT/logs"
LOG_PATH="$LOG_DIR/${DATASET_NAME}.log"

[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$INPUT_JSONL" ]] || { echo "Input JSONL not found: $INPUT_JSONL" >&2; exit 1; }
[[ -f "$LORA_PATH/adapter_model.safetensors" ]] || { echo "LoRA checkpoint is incomplete: $LORA_PATH" >&2; exit 1; }

mkdir -p "$OUTPUT_DIR" "$LOG_DIR" /tmp/qcompass-iqa-step450
exec > >(tee -a "$LOG_PATH") 2>&1

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-32}"
export INFER_ATTN_IMPLEMENTATION="${INFER_ATTN_IMPLEMENTATION:-flash_attention_2}"
export INFER_MIN_PIXELS="${INFER_MIN_PIXELS:-3000}"
export INFER_MAX_PIXELS="${INFER_MAX_PIXELS:-819200}"
export INFER_OUTPUT_DIR="$OUTPUT_DIR"
export HF_HOME="${HF_HOME:-/root/cz/lq/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/tmp/qcompass-iqa-step450

cd "$ROOT_DIR"
echo "Dataset: $DATASET_NAME"
echo "Physical GPU: $GPU_ID"
echo "Input: $INPUT_JSONL"
echo "LoRA: $LORA_PATH"
echo "Batch size: $INFER_BATCH_SIZE"
echo "Attention backend: $INFER_ATTN_IMPLEMENTATION"
echo "Min pixels: $INFER_MIN_PIXELS"
echo "Max pixels: $INFER_MAX_PIXELS"
echo "Output directory: $OUTPUT_DIR"

"$PYTHON_BIN" infer_iqa.py "$INPUT_JSONL" "$MODEL_PATH" "$LORA_PATH"
