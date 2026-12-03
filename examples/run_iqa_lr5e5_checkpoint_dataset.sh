#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: $0 <checkpoint_step> <physical_gpu_id> <dataset_name> <input_jsonl>" >&2
    exit 2
fi

ROOT_DIR=/root/cz/lq/Q-Compass-full
STEP=$1
GPU_ID=$2
DATASET_NAME=$3
INPUT_JSONL=$4
PYTHON_BIN=/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python
MODEL_PATH=Qwen/Qwen3-VL-4B-Instruct
EXP_DIR="$ROOT_DIR/checkpoints/qcompass_koniq_qwen3vl4b_grpo_lr5e_5/koniq_qwen3vl4b_lora_grpo_b128_h100x2_lr5e_5"
LORA_PATH="$EXP_DIR/global_step_${STEP}/actor/lora_adapter"
SWEEP_ROOT="${IQA_SWEEP_ROOT:-$ROOT_DIR/outputs/eval_qwen3vl4b_lr5e5_sweep_450_600_20260816}"
RUN_ROOT="${IQA_RUN_ROOT:-$SWEEP_ROOT/step_${STEP}}"
OUTPUT_DIR="$RUN_ROOT/csv"
LOG_DIR="$RUN_ROOT/logs"
LOG_PATH="$LOG_DIR/${DATASET_NAME}.log"

[[ "$STEP" =~ ^[0-9]+$ ]] || { echo "Invalid checkpoint step: $STEP" >&2; exit 2; }
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$INPUT_JSONL" ]] || { echo "Input JSONL not found: $INPUT_JSONL" >&2; exit 1; }
[[ -f "$LORA_PATH/adapter_config.json" ]] || { echo "LoRA config missing: $LORA_PATH" >&2; exit 1; }
[[ -f "$LORA_PATH/adapter_model.safetensors" ]] || { echo "LoRA weights missing: $LORA_PATH" >&2; exit 1; }

mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "/tmp/qcompass-iqa-step${STEP}"
LOCK_PATH="$OUTPUT_DIR/.step${STEP}_${DATASET_NAME}.lock"
exec 9>"$LOCK_PATH"
flock 9
exec > >(tee -a "$LOG_PATH") 2>&1
echo "Acquired dataset lock: $LOCK_PATH"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
if [[ -z "${INFER_BATCH_SIZE:-}" ]]; then
    GPU_TOTAL_MIB=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')
    if (( GPU_TOTAL_MIB >= 75000 )); then
        INFER_BATCH_SIZE=128
    elif (( GPU_TOTAL_MIB >= 45000 )); then
        INFER_BATCH_SIZE=96
    elif (( GPU_TOTAL_MIB >= 30000 )); then
        INFER_BATCH_SIZE=64
    elif (( GPU_TOTAL_MIB >= 20000 )); then
        INFER_BATCH_SIZE=32
    else
        INFER_BATCH_SIZE=16
    fi
fi
export INFER_BATCH_SIZE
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
export TMPDIR="/tmp/qcompass-iqa-step${STEP}"

cd "$ROOT_DIR"
echo "Checkpoint step: $STEP"
echo "Dataset: $DATASET_NAME"
echo "Physical GPU: $GPU_ID"
echo "Input: $INPUT_JSONL"
echo "LoRA: $LORA_PATH"
echo "Batch size: $INFER_BATCH_SIZE"
echo "Attention backend: $INFER_ATTN_IMPLEMENTATION"
echo "Min pixels: $INFER_MIN_PIXELS"
echo "Max pixels: $INFER_MAX_PIXELS"
echo "Output directory: $OUTPUT_DIR"

MIN_BATCH_SIZE="${INFER_MIN_BATCH_SIZE:-16}"
while true; do
    LOG_OFFSET=$(wc -c < "$LOG_PATH")
    if "$PYTHON_BIN" infer_iqa.py "$INPUT_JSONL" "$MODEL_PATH" "$LORA_PATH"; then
        exit 0
    else
        status=$?
    fi
    if ! tail -c "+$((LOG_OFFSET + 1))" "$LOG_PATH" \
        | grep -Eq 'CUDA out of memory|OutOfMemoryError|CUDNN_STATUS_NOT_SUPPORTED'; then
        exit "$status"
    fi
    if (( INFER_BATCH_SIZE <= MIN_BATCH_SIZE )); then
        echo "CUDA OOM at minimum batch size $INFER_BATCH_SIZE" >&2
        exit "$status"
    fi
    INFER_BATCH_SIZE=$(( INFER_BATCH_SIZE / 2 ))
    (( INFER_BATCH_SIZE < MIN_BATCH_SIZE )) && INFER_BATCH_SIZE=$MIN_BATCH_SIZE
    export INFER_BATCH_SIZE
    echo "CUDA OOM detected; resuming from CSV with batch size $INFER_BATCH_SIZE" >&2
done
