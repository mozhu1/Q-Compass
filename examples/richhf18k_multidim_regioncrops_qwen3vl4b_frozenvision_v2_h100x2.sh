#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
CONFIG_PATH="$ROOT_DIR/examples/config_richhf18k_multidim_regioncrops_qwen3vl4b_frozenvision_v2.yaml"
WANDB_ENV_FILE="$ROOT_DIR/examples/wandb.sh"
PYTHON_BIN="${PYTHON_BIN:-/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/root/cz/lq/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17}"
DATA_DIR="$ROOT_DIR/datasets/RichHF-18K/jsonl/multidimensional_region_crops_v2"
LOG_DIR="$ROOT_DIR/logs/richhf18k_regioncrops_qwen3vl4b_frozenvision_v2_lora_b32_lr1e6_s1200"
RUN_LOG="${RUN_LOG:-$LOG_DIR/train_$(date -u +%Y%m%dT%H%M%SZ).log}"
RUN_TMPDIR=/tmp/qcrhfrc_v2

for gpu_id in 4 5; do
    used_mb=$(nvidia-smi -i "$gpu_id" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if (( used_mb > 1024 )); then
        echo "GPU $gpu_id is using ${used_mb} MiB; refusing to overlap another job." >&2
        exit 1
    fi
done

[[ -x "$PYTHON_BIN" ]] || { echo "Python environment not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$CONFIG_PATH" ]] || { echo "Config not found: $CONFIG_PATH" >&2; exit 1; }
[[ -f "$WANDB_ENV_FILE" ]] || { echo "W&B environment file not found: $WANDB_ENV_FILE" >&2; exit 1; }
[[ -d "$MODEL_PATH" ]] || { echo "Local Qwen3-VL snapshot not found: $MODEL_PATH" >&2; exit 1; }
for split in train dev test; do
    [[ -s "$DATA_DIR/$split.jsonl" ]] || { echo "Prepared JSONL missing: $split" >&2; exit 1; }
done

source "$WANDB_ENV_FILE"
[[ -n "${WANDB_API_KEY:-}" ]] || { echo "WANDB_API_KEY is not set by $WANDB_ENV_FILE" >&2; exit 1; }

mkdir -p "$LOG_DIR" "$ROOT_DIR/.cache/triton" "$RUN_TMPDIR"
exec > >(tee -a "$RUN_LOG") 2>&1
export PATH="$(dirname "$PYTHON_BIN"):/usr/local/cuda/bin:$PATH"
command -v ninja >/dev/null || { echo "ninja is required for FlashInfer JIT" >&2; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc is required for FlashInfer JIT" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES=4,5
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAY_NUM_CPUS=8
export RAY_INCLUDE_DASHBOARD=0
export RAY_enable_worker_prestart=0
export RAY_num_grpc_internal_threads=1
export RAY_worker_num_grpc_internal_threads=1
export HF_HOME="${HF_HOME:-/root/cz/lq/.cache/huggingface}"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="$ROOT_DIR/.cache/triton"
export TMPDIR="$RUN_TMPDIR"
export WANDB_MODE=online
export http_proxy=http://10.127.48.11:3128
export https_proxy=http://10.127.48.11:3128
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
export no_proxy=localhost,127.0.0.1,::1
export NO_PROXY="$no_proxy"

cd "$ROOT_DIR"
echo "Launching frozen-vision RichHF-18K region-crop GRPO on physical GPUs 4,5"
echo "Config: $CONFIG_PATH"
echo "Log: $RUN_LOG"
echo "Inputs: original + only annotated artifact/misalignment crops"
echo "Global batch: 32 | per-device update: 4 | experience: 8 | LR: 1e-6"
echo "Max steps: 1200 | Validation/save: every 100 | save_limit: 60"
echo "Vision tower: frozen | QCRD: off | PCPR: off | W&B: online"

exec taskset -c 0-7 "$PYTHON_BIN" -m verl.trainer.main \
    "config=$CONFIG_PATH" \
    "worker.actor.model.model_path=$MODEL_PATH"
