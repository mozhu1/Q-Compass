#!/usr/bin/env bash
set -uo pipefail

if (( $# != 2 )); then
    echo "Usage: $0 <physical_gpu_id> <plan.tsv>" >&2
    exit 2
fi

ROOT_DIR=/root/cz/lq/Q-Compass-full
WORKER="$ROOT_DIR/examples/run_iqa_lr5e5_checkpoint_dataset.sh"
GPU_ID=$1
PLAN_PATH=$2
FAILED=0

[[ "$GPU_ID" =~ ^[0-9]+$ ]] || { echo "Invalid GPU ID: $GPU_ID" >&2; exit 2; }
[[ -f "$PLAN_PATH" ]] || { echo "Plan not found: $PLAN_PATH" >&2; exit 1; }

while IFS=$'\t' read -r step dataset input_jsonl run_root; do
    [[ -n "$step" ]] || continue
    echo "[$(date -u +'%F %T')] GPU $GPU_ID starting step=$step dataset=$dataset"
    if IQA_RUN_ROOT="$run_root" bash "$WORKER" "$step" "$GPU_ID" "$dataset" "$input_jsonl"; then
        echo "[$(date -u +'%F %T')] GPU $GPU_ID finished step=$step dataset=$dataset"
    else
        status=$?
        FAILED=1
        echo "[$(date -u +'%F %T')] GPU $GPU_ID failed step=$step dataset=$dataset status=$status" >&2
    fi
done < "$PLAN_PATH"

exit "$FAILED"
