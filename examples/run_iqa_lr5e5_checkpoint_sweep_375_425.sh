#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
PYTHON_BIN=/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python
QUEUE_WORKER="$ROOT_DIR/examples/run_iqa_lr5e5_gpu_queue.sh"
SUMMARIZER="$ROOT_DIR/scripts/summarize_iqa_checkpoint.py"
AGGREGATOR="$ROOT_DIR/scripts/aggregate_iqa_checkpoint_sweep.py"
INPUT_DIR="$ROOT_DIR/outputs/eval_inputs/qwen3vl4b_lr5e5_step450_20260815"
SWEEP_ROOT="$ROOT_DIR/outputs/eval_qwen3vl4b_lr5e5_sweep_450_600_20260816"
STEP450_ROOT="$ROOT_DIR/outputs/eval_qwen3vl4b_lr5e5_step450_20260815"
EXP_DIR="$ROOT_DIR/checkpoints/qcompass_koniq_qwen3vl4b_grpo_lr5e_5/koniq_qwen3vl4b_lora_grpo_b128_h100x2_lr5e_5"
SWEEP_LOG="$SWEEP_ROOT/sweep_375_425.log"
REPORT_BACKUP="$SWEEP_ROOT/report_before_375_425"
STEPS=(375 400 425)

# Ordered by measured runtime from the completed 450-600 sweep. The weights are
# approximate H100 minutes and produce a substantially better queue balance than row counts.
DATASETS=(spaq pipal kadid agiqa3k koniq csiq livec)
WEIGHTS=(150 140 52 25 19 12 7)
INPUTS=(
    "$INPUT_DIR/spaq_all_local.jsonl"
    "$INPUT_DIR/pipal_all_local.jsonl"
    "$INPUT_DIR/kadid_all_local.jsonl"
    "$INPUT_DIR/agiqa3k_all_local.jsonl"
    "$INPUT_DIR/koniq_test_1024x768.jsonl"
    "$INPUT_DIR/csiq_all_local.jsonl"
    "$INPUT_DIR/livec_all_local.jsonl"
)
MAX_ATTEMPTS="${IQA_MAX_SWEEP_ATTEMPTS:-10}"
FREE_GPU_MAX_USED_MIB="${IQA_FREE_GPU_MAX_USED_MIB:-500}"

mkdir -p "$SWEEP_ROOT"
exec > >(tee -a "$SWEEP_LOG") 2>&1

[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
"$PYTHON_BIN" -c 'import scipy'

run_root_for_step() {
    printf '%s/step_%s\n' "$SWEEP_ROOT" "$1"
}

validate_checkpoint() {
    local checkpoint="$EXP_DIR/global_step_${1}/actor/lora_adapter"
    [[ -s "$checkpoint/adapter_config.json" ]] || {
        echo "Missing adapter config: $checkpoint" >&2
        return 1
    }
    [[ -s "$checkpoint/adapter_model.safetensors" ]] || {
        echo "Missing adapter weights: $checkpoint" >&2
        return 1
    }
}

summary_complete() {
    "$PYTHON_BIN" "$SUMMARIZER" --step "$1" --run-root "$2"
}

dataset_complete() {
    local run_root=$1
    local dataset=$2
    "$PYTHON_BIN" - "$run_root" "$dataset" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
dataset = sys.argv[2]
for name in ("metrics_summary.json", "metrics_summary_partial.json"):
    path = root / name
    if path.is_file():
        result = json.loads(path.read_text(encoding="utf-8"))["datasets"].get(dataset, {})
        raise SystemExit(0 if result.get("complete") else 1)
raise SystemExit(1)
PY
}

discover_gpus() {
    GPU_IDS=()
    if [[ -n "${IQA_GPU_IDS:-}" ]]; then
        read -r -a GPU_IDS <<< "$IQA_GPU_IDS"
    else
        mapfile -t GPU_IDS < <(
            nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
                | awk -F, -v limit="$FREE_GPU_MAX_USED_MIB" \
                    '{gsub(/ /, "", $1); gsub(/ /, "", $2); if ($2 < limit) print $1}'
        )
    fi
    (( ${#GPU_IDS[@]} > 0 )) || { echo "No free GPU found" >&2; return 1; }
    local gpu
    for gpu in "${GPU_IDS[@]}"; do
        [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "Invalid GPU ID: $gpu" >&2; return 1; }
    done
    echo "[$(date -u +'%F %T')] Selected free GPUs: ${GPU_IDS[*]}"
}

wait_for_sessions() {
    local sessions=("$@")
    while true; do
        local active=0
        local session
        for session in "${sessions[@]}"; do
            if tmux has-session -t "$session" 2>/dev/null; then
                active=1
                break
            fi
        done
        (( active == 0 )) && return 0
        sleep 20
    done
}

build_and_launch_plans() {
    local attempt=$1
    shift
    local steps=("$@")
    local plan_dir="$SWEEP_ROOT/plans_375_425/attempt_${attempt}"
    mkdir -p "$plan_dir"

    local gpu_count=${#GPU_IDS[@]}
    local -a loads=()
    local -a plans=()
    local index
    for (( index=0; index<gpu_count; index++ )); do
        loads[index]=0
        plans[index]="$plan_dir/gpu_${GPU_IDS[index]}.tsv"
        : > "${plans[index]}"
    done

    local dataset_index step target candidate run_root
    for (( dataset_index=0; dataset_index<${#DATASETS[@]}; dataset_index++ )); do
        for step in "${steps[@]}"; do
            run_root=$(run_root_for_step "$step")
            if dataset_complete "$run_root" "${DATASETS[dataset_index]}"; then
                continue
            fi
            target=0
            for (( candidate=1; candidate<gpu_count; candidate++ )); do
                if (( loads[candidate] < loads[target] )); then
                    target=$candidate
                fi
            done
            printf '%s\t%s\t%s\t%s\n' \
                "$step" "${DATASETS[dataset_index]}" "${INPUTS[dataset_index]}" "$run_root" \
                >> "${plans[target]}"
            loads[target]=$(( loads[target] + WEIGHTS[dataset_index] ))
        done
    done

    local -a sessions=()
    local session
    for (( index=0; index<gpu_count; index++ )); do
        [[ -s "${plans[index]}" ]] || continue
        session="iqaearly_g${GPU_IDS[index]}"
        tmux has-session -t "$session" 2>/dev/null && tmux kill-session -t "$session"
        tmux new-session -d -s "$session" \
            "bash '$QUEUE_WORKER' '${GPU_IDS[index]}' '${plans[index]}'"
        sessions+=("$session")
        echo "[$(date -u +'%F %T')] Launched $session estimated_minutes=${loads[index]} plan=${plans[index]}"
    done
    (( ${#sessions[@]} > 0 )) || { echo "No incomplete dataset jobs found" >&2; return 1; }
    wait_for_sessions "${sessions[@]}"
}

aggregate_all() {
    "$PYTHON_BIN" "$AGGREGATOR" \
        --output-dir "$SWEEP_ROOT" \
        --checkpoint "375=$SWEEP_ROOT/step_375" \
        --checkpoint "400=$SWEEP_ROOT/step_400" \
        --checkpoint "425=$SWEEP_ROOT/step_425" \
        --checkpoint "450=$STEP450_ROOT" \
        --checkpoint "500=$SWEEP_ROOT/step_500" \
        --checkpoint "525=$SWEEP_ROOT/step_525" \
        --checkpoint "550=$SWEEP_ROOT/step_550" \
        --checkpoint "575=$SWEEP_ROOT/step_575" \
        --checkpoint "600=$SWEEP_ROOT/step_600"
}

for step in "${STEPS[@]}"; do
    validate_checkpoint "$step"
done

if [[ ! -d "$REPORT_BACKUP" ]]; then
    mkdir -p "$REPORT_BACKUP"
    cp -a "$SWEEP_ROOT"/metrics_by_checkpoint.* "$REPORT_BACKUP"/
fi

for (( attempt=1; attempt<=MAX_ATTEMPTS; attempt++ )); do
    incomplete_steps=()
    for step in "${STEPS[@]}"; do
        run_root=$(run_root_for_step "$step")
        if summary_complete "$step" "$run_root"; then
            echo "[$(date -u +'%F %T')] Checkpoint $step complete"
        else
            incomplete_steps+=("$step")
        fi
    done

    if (( ${#incomplete_steps[@]} == 0 )); then
        aggregate_all
        echo "[$(date -u +'%F %T')] Early-checkpoint sweep complete"
        exit 0
    fi

    echo "[$(date -u +'%F %T')] Attempt $attempt incomplete checkpoints: ${incomplete_steps[*]}"
    discover_gpus
    build_and_launch_plans "$attempt" "${incomplete_steps[@]}"
done

echo "Early-checkpoint sweep remains incomplete after $MAX_ATTEMPTS attempts" >&2
exit 1
