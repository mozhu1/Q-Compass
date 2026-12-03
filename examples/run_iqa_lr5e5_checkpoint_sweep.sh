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
SWEEP_LOG="$SWEEP_ROOT/sweep.log"
STEPS=(450 500 550 600)
DATASETS=(pipal spaq kadid agiqa3k koniq livec csiq)
WEIGHTS=(23200 11125 10125 2982 2010 1169 866)
INPUTS=(
    "$INPUT_DIR/pipal_all_local.jsonl"
    "$INPUT_DIR/spaq_all_local.jsonl"
    "$INPUT_DIR/kadid_all_local.jsonl"
    "$INPUT_DIR/agiqa3k_all_local.jsonl"
    "$INPUT_DIR/koniq_test_1024x768.jsonl"
    "$INPUT_DIR/livec_all_local.jsonl"
    "$INPUT_DIR/csiq_all_local.jsonl"
)
MAX_ATTEMPTS="${IQA_MAX_SWEEP_ATTEMPTS:-10}"
FREE_GPU_MAX_USED_MIB="${IQA_FREE_GPU_MAX_USED_MIB:-500}"

mkdir -p "$SWEEP_ROOT"
exec > >(tee -a "$SWEEP_LOG") 2>&1

[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
"$PYTHON_BIN" -c 'import scipy' || { echo "scipy is unavailable in $PYTHON_BIN" >&2; exit 1; }

run_root_for_step() {
    local step=$1
    if (( step == 450 )); then
        printf '%s\n' "$STEP450_ROOT"
    else
        printf '%s\n' "$SWEEP_ROOT/step_${step}"
    fi
}

validate_checkpoint() {
    local step=$1
    local checkpoint="$EXP_DIR/global_step_${step}/actor/lora_adapter"
    [[ -s "$checkpoint/adapter_config.json" ]] || { echo "Missing adapter config: $checkpoint" >&2; return 1; }
    [[ -s "$checkpoint/adapter_model.safetensors" ]] || { echo "Missing adapter weights: $checkpoint" >&2; return 1; }
}

summary_complete() {
    local step=$1
    local run_root=$2
    "$PYTHON_BIN" "$SUMMARIZER" --step "$step" --run-root "$run_root"
}

discover_gpus() {
    GPU_IDS=()
    if [[ -n "${IQA_GPU_IDS:-}" ]]; then
        read -r -a GPU_IDS <<< "$IQA_GPU_IDS"
    else
        mapfile -t GPU_IDS < <(
            nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
                | awk -F, -v limit="$FREE_GPU_MAX_USED_MIB" '{gsub(/ /, "", $1); gsub(/ /, "", $2); if ($2 < limit) print $1}'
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
    local plan_dir="$SWEEP_ROOT/plans/attempt_${attempt}"
    rm -rf "$plan_dir"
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

    local step dataset_index target candidate run_root
    for step in "${steps[@]}"; do
        run_root=$(run_root_for_step "$step")
        for (( dataset_index=0; dataset_index<${#DATASETS[@]}; dataset_index++ )); do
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
        session="iqasweep_g${GPU_IDS[index]}"
        tmux has-session -t "$session" 2>/dev/null && tmux kill-session -t "$session"
        tmux new-session -d -s "$session" \
            "bash '$QUEUE_WORKER' '${GPU_IDS[index]}' '${plans[index]}'"
        sessions+=("$session")
        echo "[$(date -u +'%F %T')] Launched $session load=${loads[index]} plan=${plans[index]}"
    done
    wait_for_sessions "${sessions[@]}"
}

discover_gpus
for step in "${STEPS[@]}"; do
    validate_checkpoint "$step"
done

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
        "$PYTHON_BIN" "$AGGREGATOR" \
            --output-dir "$SWEEP_ROOT" \
            --checkpoint "450=$STEP450_ROOT" \
            --checkpoint "500=$SWEEP_ROOT/step_500" \
            --checkpoint "550=$SWEEP_ROOT/step_550" \
            --checkpoint "600=$SWEEP_ROOT/step_600"
        echo "[$(date -u +'%F %T')] Sweep complete"
        exit 0
    fi

    echo "[$(date -u +'%F %T')] Sweep attempt $attempt incomplete checkpoints: ${incomplete_steps[*]}"
    build_and_launch_plans "$attempt" "${incomplete_steps[@]}"
done

echo "Sweep remains incomplete after $MAX_ATTEMPTS attempts" >&2
exit 1
