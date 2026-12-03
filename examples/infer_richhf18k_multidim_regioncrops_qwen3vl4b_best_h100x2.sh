#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
PYTHON_BIN="${PYTHON_BIN:-/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/root/cz/lq/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17}"
TEST_JSONL="$ROOT_DIR/datasets/RichHF-18K/jsonl/multidimensional_region_crops/test.jsonl"
CHECKPOINT_ROOT="$ROOT_DIR/checkpoints/qcompass_richhf18k_multidim_regioncrops_qwen3vl4b_lr1e6/richhf18k_md_regioncrops_qwen3vl4b_lora_b32_lr1e6_px401k_s1200"
BEST_STEP="${BEST_STEP:?Set BEST_STEP to the validation-selected checkpoint step}"
LORA_PATH="$CHECKPOINT_ROOT/global_step_${BEST_STEP}/actor/lora_adapter"
OUTPUT_DIR="${INFER_OUTPUT_DIR:-$ROOT_DIR/outputs/richhf18k_multidim_regioncrops_qwen3vl4b_best}"
LOG_DIR="${INFER_LOG_DIR:-$ROOT_DIR/logs/richhf18k_multidim_regioncrops_qwen3vl4b_infer}"

[[ -f "$LORA_PATH/adapter_model.safetensors" ]] || { echo "LoRA checkpoint incomplete: $LORA_PATH" >&2; exit 1; }
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5}"
export INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-12}"
export INFER_OUTPUT_DIR="$OUTPUT_DIR"
export INFER_ATTN_IMPLEMENTATION=flash_attention_2
export INFER_DIRECT_STRICT=1
export INFER_MAX_PIXELS=401408
export INFER_MIN_PIXELS=3000
export HF_HOME="${HF_HOME:-/root/cz/lq/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29628

cd "$ROOT_DIR"
exec "$PYTHON_BIN" "$ROOT_DIR/infer_直接输入伪影图.py" \
    "$LORA_PATH" \
    --input-jsonl "$TEST_JSONL" \
    --model-path "$MODEL_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --batch-size "$INFER_BATCH_SIZE" \
    2>&1 | tee -a "$LOG_DIR/infer_step${BEST_STEP}_$(date -u +%Y%m%dT%H%M%SZ).log"
