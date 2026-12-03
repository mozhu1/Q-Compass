#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
PYTHON_BIN="${PYTHON_BIN:-/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/root/cz/lq/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17}"
TEST_JSONL="$ROOT_DIR/datasets/RichHF-18K/jsonl/multidimensional/test.jsonl"
CHECKPOINT_ROOT="$ROOT_DIR/checkpoints/qcompass_richhf18k_multidim_qwen3vl4b_grpo/richhf18k_multidim_qwen3vl4b_lora_grpo_b32_h100x2_s750"
SWEEP_ROOT="$ROOT_DIR/outputs/richhf18k_multidim_qwen3vl4b_checkpoint_sweep_seed20260824"
LOG_ROOT="$ROOT_DIR/logs/richhf18k_multidim_qwen3vl4b_checkpoint_sweep_seed20260824"

for gpu_id in 6 7; do
    used_mb=$(nvidia-smi -i "$gpu_id" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if (( used_mb > 1024 )); then
        echo "GPU $gpu_id is using ${used_mb} MiB; refusing to overlap another job." >&2
        exit 1
    fi
done

[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$TEST_JSONL" ]] || { echo "Test JSONL not found: $TEST_JSONL" >&2; exit 1; }
mkdir -p "$SWEEP_ROOT" "$LOG_ROOT"

export HF_HOME="${HF_HOME:-/root/cz/lq/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-48}"
export INFER_ATTN_IMPLEMENTATION=flash_attention_2
export INFER_DIRECT_STRICT=1
export INFER_MAX_PIXELS=819200
export INFER_MIN_PIXELS=3000
export INFER_SEED=20260824

run_checkpoint() {
    local gpu_id=$1
    local step=$2
    local lora_path="$CHECKPOINT_ROOT/global_step_${step}/actor/lora_adapter"
    local output_dir="$SWEEP_ROOT/step${step}"
    local log_file="$LOG_ROOT/step${step}.log"

    [[ -f "$lora_path/adapter_model.safetensors" ]] || {
        echo "Incomplete checkpoint: $lora_path" >&2
        return 1
    }
    mkdir -p "$output_dir"
    echo "[$(date -u +%FT%TZ)] GPU $gpu_id starting step $step (batch=$INFER_BATCH_SIZE)"
    CUDA_VISIBLE_DEVICES="$gpu_id" \
    INFER_OUTPUT_DIR="$output_dir" \
        "$PYTHON_BIN" "$ROOT_DIR/inf_iqa_richhf18k_all_dim.py" \
        "$TEST_JSONL" "$MODEL_PATH" "$lora_path" 2>&1 | tee "$log_file"
    echo "[$(date -u +%FT%TZ)] GPU $gpu_id finished step $step"
}

run_queue() {
    local gpu_id=$1
    shift
    local step
    for step in "$@"; do
        run_checkpoint "$gpu_id" "$step"
    done
}

cd "$ROOT_DIR"
echo "RichHF-18K official-test checkpoint sweep"
echo "GPU 6: steps 300,500,700 | GPU 7: steps 400,600,750"
echo "Per-GPU batch: $INFER_BATCH_SIZE | fixed seed: $INFER_SEED"

run_queue 6 300 500 700 &
pid_gpu6=$!
run_queue 7 400 600 750 &
pid_gpu7=$!

status=0
wait "$pid_gpu6" || status=1
wait "$pid_gpu7" || status=1
if (( status != 0 )); then
    echo "Checkpoint sweep failed; inspect $LOG_ROOT" >&2
    exit "$status"
fi

echo "[$(date -u +%FT%TZ)] All checkpoint evaluations completed"
