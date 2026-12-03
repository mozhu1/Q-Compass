#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
WORKER="$ROOT_DIR/examples/run_iqa_lr5e5_checkpoint_dataset.sh"
INPUT_JSONL="$ROOT_DIR/outputs/eval_inputs/qwen3vl4b_lr5e5_step450_20260815/pipal_all_local.jsonl"
RUN_ROOT="$ROOT_DIR/outputs/eval_qwen3vl4b_lr5e5_sweep_450_600_20260816/step_425"
CANDIDATE_GPUS=(0 3 5)
FREE_GPU_MAX_USED_MIB=500

while true; do
    for gpu in "${CANDIDATE_GPUS[@]}"; do
        if tmux has-session -t "iqaearly_g${gpu}" 2>/dev/null; then
            continue
        fi
        used_mib=$(
            nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits \
                | tr -d ' '
        )
        if (( used_mib < FREE_GPU_MAX_USED_MIB )); then
            echo "[$(date -u +'%F %T')] Accelerating step=425 dataset=pipal on GPU $gpu"
            export IQA_RUN_ROOT="$RUN_ROOT"
            exec bash "$WORKER" 425 "$gpu" pipal "$INPUT_JSONL"
        fi
    done
    sleep 30
done
