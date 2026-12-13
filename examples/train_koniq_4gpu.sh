#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Set the parent directory of the image filenames listed in KONIQ/*.jsonl.
KONIQ_PARENT="${KONIQ_PARENT:-/path/to/KONIQ}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${PROJECT_ROOT}/checkpoints/Q-Compass/koniq-qwen3-vl-8b}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -ra VISIBLE_GPUS <<< "${CUDA_VISIBLE_DEVICES}"
if [[ "${#VISIBLE_GPUS[@]}" -ne 4 ]]; then
    echo "Select exactly four GPUs with CUDA_VISIBLE_DEVICES." >&2
    exit 1
fi
if [[ ! -d "${KONIQ_PARENT}" ]]; then
    echo "Set KONIQ_PARENT to the directory containing the dataset images." >&2
    exit 1
fi
for DATA_FILE in "${PROJECT_ROOT}/KONIQ/train.jsonl" "${PROJECT_ROOT}/KONIQ/test.jsonl"; do
    if [[ ! -f "${DATA_FILE}" ]]; then
        echo "Dataset JSONL not found: ${DATA_FILE}" >&2
        exit 1
    fi
done

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

"${PYTHON:-python}" -m verl.trainer.main \
    "config=${PROJECT_ROOT}/examples/koniq_4gpu.yaml" \
    "data.train_files=${PROJECT_ROOT}/KONIQ/train.jsonl" \
    "data.val_files=${PROJECT_ROOT}/KONIQ/test.jsonl" \
    "data.image_dir=${KONIQ_PARENT}" \
    "data.format_prompt=${PROJECT_ROOT}/examples/koniq_prompt.jinja" \
    "worker.reward.reward_function=${PROJECT_ROOT}/examples/koniq_reward.py:compute_score" \
    "worker.actor.model.model_path=${MODEL_PATH}" \
    "trainer.n_gpus_per_node=4" \
    "trainer.save_checkpoint_path=${CHECKPOINT_DIR}" \
    "trainer.pcpr_local_log_dir=${CHECKPOINT_DIR}/pcpr_log" \
    "$@"
