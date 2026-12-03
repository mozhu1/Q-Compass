#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export Q_COMPASS_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${Q_COMPASS_ROOT}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-4B-Instruct}"
TRAIN_JSONL="${TRAIN_JSONL:-${Q_COMPASS_ROOT}/KONIQ/train.jsonl}"
VAL_JSONL="${VAL_JSONL:-${Q_COMPASS_ROOT}/KONIQ/test.jsonl}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${Q_COMPASS_ROOT}/checkpoints/Q-Compass/koniq-qwen3-vl-4b}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -ra VISIBLE_GPUS <<< "${CUDA_VISIBLE_DEVICES}"
    NUM_GPUS="${NUM_GPUS:-${#VISIBLE_GPUS[@]}}"
else
    NUM_GPUS="${NUM_GPUS:-2}"
fi
if ! [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_GPUS must be a positive integer." >&2
    exit 1
fi
for DATA_FILE in "${TRAIN_JSONL}" "${VAL_JSONL}"; do
    if [[ ! -f "${DATA_FILE}" ]]; then
        echo "Dataset JSONL not found: ${DATA_FILE}" >&2
        exit 1
    fi
done

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

"${PYTHON:-python}" -m verl.trainer.main \
    "config=${Q_COMPASS_ROOT}/examples/koniq.yaml" \
    "data.train_files=${TRAIN_JSONL}" \
    "data.val_files=${VAL_JSONL}" \
    "data.format_prompt=${Q_COMPASS_ROOT}/examples/format_prompt/koniq.jinja" \
    "worker.reward.reward_function=${Q_COMPASS_ROOT}/examples/reward_function/reason_koniq.py:compute_score" \
    "worker.actor.model.model_path=${MODEL_PATH}" \
    "trainer.n_gpus_per_node=${NUM_GPUS}" \
    "trainer.save_checkpoint_path=${CHECKPOINT_DIR}" \
    "trainer.pcpr_local_log_dir=${CHECKPOINT_DIR}/pcpr_log" \
    "$@"
