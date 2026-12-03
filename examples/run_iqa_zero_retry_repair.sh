#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
PYTHON_BIN=/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python
QUEUE_WORKER="$ROOT_DIR/examples/run_iqa_lr5e5_gpu_queue.sh"
PREPARE="$ROOT_DIR/scripts/prepare_iqa_zero_retry_repair.py"
FINALIZE="$ROOT_DIR/scripts/finalize_iqa_zero_retry_repair.py"
SUMMARIZER="$ROOT_DIR/scripts/summarize_iqa_checkpoint.py"
AGGREGATOR="$ROOT_DIR/scripts/aggregate_iqa_checkpoint_sweep.py"
SWEEP_ROOT="$ROOT_DIR/outputs/eval_qwen3vl4b_lr5e5_sweep_450_600_20260816"
STEP450_ROOT="$ROOT_DIR/outputs/eval_qwen3vl4b_lr5e5_step450_20260815"
REPAIR_ROOT="$SWEEP_ROOT/zero_retry_repair_20260816"
LOG_PATH="$SWEEP_ROOT/zero_retry_repair.log"
FREE_GPU_MAX_USED_MIB="${IQA_FREE_GPU_MAX_USED_MIB:-500}"
JOB_FILE="${IQA_REPAIR_JOB_FILE:-$REPAIR_ROOT/repair_jobs.tsv}"
PLAN_DIR="${IQA_REPAIR_PLAN_DIR:-$REPAIR_ROOT/plans}"

exec > >(tee -a "$LOG_PATH") 2>&1

if [[ ! -f "$REPAIR_ROOT/audit_before.json" ]]; then
    "$PYTHON_BIN" "$PREPARE" --repair-root "$REPAIR_ROOT" --apply
fi

if [[ -n "${IQA_GPU_IDS:-}" ]]; then
    read -r -a GPU_IDS <<< "$IQA_GPU_IDS"
else
    mapfile -t GPU_IDS < <(
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
            | awk -F, -v limit="$FREE_GPU_MAX_USED_MIB" \
                '{gsub(/ /, "", $1); gsub(/ /, "", $2); if ($2 < limit) print $1}'
    )
fi
(( ${#GPU_IDS[@]} > 0 )) || { echo "No free GPU found" >&2; exit 1; }
echo "[$(date -u +'%F %T')] Selected GPUs: ${GPU_IDS[*]}"

mkdir -p "$PLAN_DIR"
gpu_count=${#GPU_IDS[@]}
loads=()
plans=()
for (( index=0; index<gpu_count; index++ )); do
    loads[index]=0
    plans[index]="$PLAN_DIR/gpu_${GPU_IDS[index]}.tsv"
    : > "${plans[index]}"
done

while IFS=$'\t' read -r step dataset input_jsonl run_root count; do
    target=0
    for (( candidate=1; candidate<gpu_count; candidate++ )); do
        if (( loads[candidate] < loads[target] )); then
            target=$candidate
        fi
    done
    printf '%s\t%s\t%s\t%s\n' "$step" "$dataset" "$input_jsonl" "$run_root" \
        >> "${plans[target]}"
    loads[target]=$(( loads[target] + count + 8 ))
done < "$JOB_FILE"

sessions=()
for (( index=0; index<gpu_count; index++ )); do
    [[ -s "${plans[index]}" ]] || continue
    session="iqazero_g${GPU_IDS[index]}"
    tmux has-session -t "$session" 2>/dev/null && tmux kill-session -t "$session"
    tmux new-session -d -s "$session" \
        "bash '$QUEUE_WORKER' '${GPU_IDS[index]}' '${plans[index]}'"
    sessions+=("$session")
    echo "[$(date -u +'%F %T')] Launched $session load=${loads[index]}"
done

while true; do
    active=0
    for session in "${sessions[@]}"; do
        if tmux has-session -t "$session" 2>/dev/null; then
            active=1
            break
        fi
    done
    (( active == 0 )) && break
    sleep 15
done

for step in 450 500 525 550 575 600; do
    if (( step == 450 )); then
        run_root="$STEP450_ROOT"
    else
        run_root="$SWEEP_ROOT/step_${step}"
    fi
    "$PYTHON_BIN" "$SUMMARIZER" --step "$step" --run-root "$run_root"
done

"$PYTHON_BIN" "$AGGREGATOR" \
    --output-dir "$SWEEP_ROOT" \
    --checkpoint "450=$STEP450_ROOT" \
    --checkpoint "500=$SWEEP_ROOT/step_500" \
    --checkpoint "525=$SWEEP_ROOT/step_525" \
    --checkpoint "550=$SWEEP_ROOT/step_550" \
    --checkpoint "575=$SWEEP_ROOT/step_575" \
    --checkpoint "600=$SWEEP_ROOT/step_600"

"$PYTHON_BIN" "$FINALIZE" --repair-root "$REPAIR_ROOT"
echo "[$(date -u +'%F %T')] Zero-score repair complete"
