#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
PYTHON_BIN="${PYTHON_BIN:-/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-4B-Instruct}"
TEST_JSONL="$ROOT_DIR/datasets/RichHF-18K/jsonl/overall/test.jsonl"
CHECKPOINT_ROOT="$ROOT_DIR/checkpoints/qcompass_richhf18k_overall_qwen3vl4b_grpo/richhf18k_overall_qwen3vl4b_lora_grpo_b128_h100x2_e8_plain"
OUTPUT_DIR="${INFER_OUTPUT_DIR:-$ROOT_DIR/outputs/richhf18k_overall_qwen3vl4b_eval}"
LOG_DIR="$ROOT_DIR/logs/richhf18k_overall_qwen3vl4b_infer"

resolve_adapter() {
    local requested="${1:-}"
    local checkpoint_dir
    if [[ -n "$requested" && "$requested" =~ ^[0-9]+$ ]]; then
        checkpoint_dir="$CHECKPOINT_ROOT/global_step_${requested}"
    elif [[ -n "$requested" ]]; then
        checkpoint_dir="$requested"
    else
        checkpoint_dir=$(find "$CHECKPOINT_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' -print 2>/dev/null | sort -V | tail -n 1)
        [[ -n "$checkpoint_dir" ]] || { echo "No checkpoint found under $CHECKPOINT_ROOT" >&2; return 1; }
    fi

    if [[ -d "$checkpoint_dir/actor/lora_adapter" ]]; then
        printf '%s\n' "$checkpoint_dir/actor/lora_adapter"
    elif [[ -f "$checkpoint_dir/adapter_config.json" ]]; then
        printf '%s\n' "$checkpoint_dir"
    else
        echo "LoRA adapter not found under: $checkpoint_dir" >&2
        return 1
    fi
}

[[ -x "$PYTHON_BIN" ]] || { echo "Python environment not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$TEST_JSONL" ]] || { echo "Test JSONL not found: $TEST_JSONL" >&2; exit 1; }

LORA_PATH=$(resolve_adapter "${1:-}")
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
RUN_LOG="${RUN_LOG:-$LOG_DIR/infer_$(date -u +%Y%m%dT%H%M%SZ).log}"

export CUDA_VISIBLE_DEVICES="${INFER_GPUS:-4}"
export INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-16}"
export INFER_OUTPUT_DIR="$OUTPUT_DIR"
export HF_HOME="${HF_HOME:-/root/cz/lq/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29607}"

cd "$ROOT_DIR"
echo "RichHF-18K overall test inference"
echo "GPUs: $CUDA_VISIBLE_DEVICES | batch per GPU: $INFER_BATCH_SIZE"
echo "LoRA: $LORA_PATH"
echo "Output: $OUTPUT_DIR"
exec "$PYTHON_BIN" "$ROOT_DIR/infer_iqa.py" \
    "$TEST_JSONL" \
    "$MODEL_PATH" \
    "$LORA_PATH" 2>&1 | tee -a "$RUN_LOG"
