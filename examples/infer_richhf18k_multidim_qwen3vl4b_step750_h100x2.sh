#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
PYTHON_BIN="${PYTHON_BIN:-/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/root/cz/lq/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17}"
TEST_JSONL="$ROOT_DIR/datasets/RichHF-18K/jsonl/multidimensional/test.jsonl"
LORA_PATH="$ROOT_DIR/checkpoints/qcompass_richhf18k_multidim_qwen3vl4b_grpo/richhf18k_multidim_qwen3vl4b_lora_grpo_b32_h100x2_s750/global_step_750/actor/lora_adapter"
OUTPUT_DIR="$ROOT_DIR/outputs/richhf18k_multidim_qwen3vl4b_step750_test"
LOG_DIR="$ROOT_DIR/logs/richhf18k_multidim_qwen3vl4b_step750_infer"

for gpu_id in 6 7; do
    used_mb=$(nvidia-smi -i "$gpu_id" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if (( used_mb > 1024 )); then
        echo "GPU $gpu_id is using ${used_mb} MiB; refusing to overlap another job." >&2
        exit 1
    fi
done

[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$TEST_JSONL" ]] || { echo "Test JSONL not found: $TEST_JSONL" >&2; exit 1; }
[[ -f "$LORA_PATH/adapter_model.safetensors" ]] || { echo "LoRA checkpoint incomplete: $LORA_PATH" >&2; exit 1; }

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
RUN_LOG="${RUN_LOG:-$LOG_DIR/infer_$(date -u +%Y%m%dT%H%M%SZ).log}"

export CUDA_VISIBLE_DEVICES=6,7
export INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-32}"
export INFER_OUTPUT_DIR="$OUTPUT_DIR"
export INFER_ATTN_IMPLEMENTATION=flash_attention_2
export INFER_DIRECT_STRICT=1
export INFER_MAX_PIXELS=819200
export INFER_MIN_PIXELS=3000
export HF_HOME="${HF_HOME:-/root/cz/lq/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29618

cd "$ROOT_DIR"
echo "RichHF-18K official test multidimensional inference"
echo "GPUs: 6,7 | batch per GPU: $INFER_BATCH_SIZE | samples: 955"
echo "LoRA: $LORA_PATH"
echo "Output: $OUTPUT_DIR"
exec "$PYTHON_BIN" "$ROOT_DIR/inf_iqa_richhf18k_all_dim.py" \
    "$TEST_JSONL" "$MODEL_PATH" "$LORA_PATH" 2>&1 | tee -a "$RUN_LOG"
