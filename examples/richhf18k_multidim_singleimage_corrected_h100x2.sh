#!/usr/bin/env bash
set -euo pipefail

# 仅创建配置，默认不自动执行；需要时由用户手动启动。
ROOT_DIR=/root/cz/lq/Q-Compass-full
CONFIG_PATH="$ROOT_DIR/examples/config_richhf18k_multidim_qwen3vl4b_singleimage_corrected.yaml"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv-infer/bin/python}"
DATA_DIR="$ROOT_DIR/datasets/RichHF-18K/jsonl_all_dim_已修正原始caption"
MODEL_PATH="${MODEL_PATH:-/root/cz/lq/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17}"

for split in train dev test; do
  [[ -s "$DATA_DIR/$split.jsonl" ]] || { echo "Missing $DATA_DIR/$split.jsonl" >&2; exit 1; }
done
[[ -d "$MODEL_PATH" ]] || { echo "Missing model: $MODEL_PATH" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6,7}"
export HF_HOME="${HF_HOME:-/root/cz/lq/.cache/huggingface}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_SOCKET_IFNAME=lo
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$ROOT_DIR"
exec "$PYTHON_BIN" -m verl.trainer.main \
  "config=$CONFIG_PATH" \
  "worker.actor.model.model_path=$MODEL_PATH"
