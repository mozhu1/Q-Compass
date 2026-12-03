#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
WORKER="$ROOT_DIR/examples/run_iqa_lr5e5_step450_dataset.sh"
INPUT_DIR="$ROOT_DIR/outputs/eval_inputs/qwen3vl4b_lr5e5_step450_20260815"

launch() {
    local session=$1
    local command=$2
    if tmux has-session -t "$session" 2>/dev/null; then
        echo "tmux session already exists: $session" >&2
        return 1
    fi
    tmux new-session -d -s "$session" "$command"
    echo "Launched $session"
}

launch iqa450_pipal_g0 \
    "INFER_BATCH_SIZE=64 bash '$WORKER' 0 pipal '$INPUT_DIR/pipal_all_local.jsonl'"
launch iqa450_spaq_g5 \
    "INFER_BATCH_SIZE=64 INFER_MAX_PIXELS=819200 bash '$WORKER' 5 spaq '$INPUT_DIR/spaq_all_local.jsonl'"
launch iqa450_kadid_g6 \
    "bash '$WORKER' 6 kadid '$INPUT_DIR/kadid_all_local.jsonl'"
launch iqa450_small_g7 \
    "bash '$WORKER' 7 agiqa3k '$INPUT_DIR/agiqa3k_all_local.jsonl' && bash '$WORKER' 7 koniq '$INPUT_DIR/koniq_test_1024x768.jsonl' && bash '$WORKER' 7 livec '$INPUT_DIR/livec_all_local.jsonl' && bash '$WORKER' 7 csiq '$INPUT_DIR/csiq_all_local.jsonl'"
