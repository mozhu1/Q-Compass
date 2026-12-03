#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
CONFIG_PATH="$ROOT_DIR/examples/config_richhf18k_overall_qwen3vl4b_grpo_lora_batch128_h100x2_multi_dim.yaml"
WANDB_ENV_FILE="$ROOT_DIR/examples/wandb.sh"
PYTHON_BIN="${PYTHON_BIN:-/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-4B-Instruct}"
LOG_DIR="$ROOT_DIR/logs/richhf18k_multidim_qwen3vl4b_lora_grpo_b128_h100x2_e8_plain"
RUN_LOG="${RUN_LOG:-$LOG_DIR/train_$(date -u +%Y%m%dT%H%M%SZ).log}"
RUN_TMPDIR=/tmp/qcompass-richhf18k-multidim-b128-e8

for gpu_id in 6 7; do
    used_mb=$(nvidia-smi -i "$gpu_id" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if (( used_mb > 1024 )); then
        echo "GPU $gpu_id is using ${used_mb} MiB; refusing to overlap another job." >&2
        exit 1
    fi
done

[[ -x "$PYTHON_BIN" ]] || { echo "Python environment not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$CONFIG_PATH" ]] || { echo "Config not found: $CONFIG_PATH" >&2; exit 1; }
[[ -f "$WANDB_ENV_FILE" ]] || { echo "W&B environment file not found: $WANDB_ENV_FILE" >&2; exit 1; }

set +x
# shellcheck disable=SC1090
source "$WANDB_ENV_FILE"
[[ -n "${WANDB_API_KEY:-}" ]] || { echo "WANDB_API_KEY is not set by $WANDB_ENV_FILE" >&2; exit 1; }

mkdir -p "$LOG_DIR" "$ROOT_DIR/.cache/triton" "$RUN_TMPDIR"
exec > >(tee -a "$RUN_LOG") 2>&1

export PATH="$(dirname "$PYTHON_BIN"):/usr/local/cuda/bin:$PATH"
command -v ninja >/dev/null || { echo "ninja is required for FlashInfer JIT" >&2; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc is required for FlashInfer JIT" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES=6,7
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
export HF_HUB_ETAG_TIMEOUT=120
export HF_HUB_DOWNLOAD_TIMEOUT=120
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
echo "Launching plain Qwen3-VL-4B RichHF-18K multi-dim GRPO on physical GPUs 6,7"
echo "Config: $CONFIG_PATH"
echo "Log: $RUN_LOG"
echo "Global batch: 128 | Epochs: 8 | QCRD: off | PCPR: off"

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Ensuring the complete base model is cached before distributed initialization"
    "$PYTHON_BIN" -c \
        'from huggingface_hub import snapshot_download; import sys; print(snapshot_download(repo_id=sys.argv[1]))' \
        "$MODEL_PATH"
fi

exec taskset -c 0-7 "$PYTHON_BIN" -m verl.trainer.main \
    "config=$CONFIG_PATH" \
    "worker.actor.model.model_path=$MODEL_PATH"