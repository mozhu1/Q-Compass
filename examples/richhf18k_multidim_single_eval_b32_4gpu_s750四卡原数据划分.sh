#!/usr/bin/env bash
set -euo pipefail

# RichHF-18K 多维一次评价：四卡训练启动脚本。
# 默认使用物理 GPU 4、5、6、7；仅创建/检查运行环境，不在配置阶段自动执行。

ROOT_DIR=/root/cz/lq/Q-Compass-full
CONFIG_PATH="$ROOT_DIR/examples/config_richhf18k_multidim_single_eval_b32_4gpu_s750.yaml"
WANDB_ENV_FILE="$ROOT_DIR/examples/wandb.sh"
DATA_DIR="$ROOT_DIR/datasets/RichHF-18K/原划分多维一次评价数据"
CHECKPOINT_DIR="$ROOT_DIR/checkpoints/richhf18k_multidim_single_eval_b32_4gpu_lr5e-5_px1048576_s750"
LOG_DIR="$ROOT_DIR/logs/richhf18k_multidim_single_eval_b32_4gpu_lr5e-5_px1048576_s750"
RUN_LOG="${RUN_LOG:-$LOG_DIR/train_$(date -u +%Y%m%dT%H%M%SZ).log}"
RUN_TMPDIR=/tmp/qcompass-richhf18k-single-eval-b32-s750
PYTHON_BIN="${PYTHON_BIN:-/root/cz/lq/lq_dashuaige/EasyR1_LQ/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/root/cz/lq/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17}"

for split in train dev test; do
    [[ -s "$DATA_DIR/$split.jsonl" ]] || { echo "缺少数据文件：$DATA_DIR/$split.jsonl" >&2; exit 1; }
done
[[ -f "$CONFIG_PATH" ]] || { echo "缺少配置文件：$CONFIG_PATH" >&2; exit 1; }
[[ -f "$WANDB_ENV_FILE" ]] || { echo "缺少 W&B 环境文件：$WANDB_ENV_FILE" >&2; exit 1; }
[[ -x "$PYTHON_BIN" ]] || { echo "Python 环境不存在：$PYTHON_BIN" >&2; exit 1; }
[[ -d "$MODEL_PATH" ]] || { echo "本地模型不存在：$MODEL_PATH" >&2; exit 1; }

# 加载项目统一的 W&B 密钥和环境变量。
source "$WANDB_ENV_FILE"
[[ -n "${WANDB_API_KEY:-}" ]] || { echo "wandb.sh 未设置 WANDB_API_KEY" >&2; exit 1; }

# 可通过 CUDA_VISIBLE_DEVICES 覆盖；默认严格使用 4、5、6、7 四张卡。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export HF_HOME="${HF_HOME:-/root/cz/lq/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-online}"
# W&B 访问使用项目服务器上的统一代理。
export http_proxy="${http_proxy:-http://10.127.48.11:3128}"
export https_proxy="${https_proxy:-http://10.127.48.11:3128}"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
export no_proxy="${no_proxy:-localhost,127.0.0.1,::1}"
export NO_PROXY="$no_proxy"
export TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAY_NUM_CPUS=16
export RAY_INCLUDE_DASHBOARD=0
export RAY_enable_worker_prestart=0

mkdir -p "$LOG_DIR" "$CHECKPOINT_DIR" "$ROOT_DIR/.cache/triton" "$RUN_TMPDIR"
[[ -s "$CHECKPOINT_DIR/训练参数说明.txt" ]] || {
    echo "检查点目录中的中文参数说明文件不存在：$CHECKPOINT_DIR/训练参数说明.txt" >&2
    exit 1
}

exec > >(tee -a "$RUN_LOG") 2>&1
export PATH="$(dirname "$PYTHON_BIN"):/usr/local/cuda/bin:$PATH"
command -v ninja >/dev/null || { echo "需要 ninja 以编译 FlashInfer" >&2; exit 1; }
command -v nvcc >/dev/null || { echo "需要 nvcc 以编译 FlashInfer" >&2; exit 1; }

cd "$ROOT_DIR"
echo "启动 RichHF-18K 多维一次评价四卡训练"
echo "物理 GPU：$CUDA_VISIBLE_DEVICES"
echo "配置：$CONFIG_PATH"
echo "全局 batch：32 | 学习率：5e-5 | 最大 step：750 | 最大像素：1024*1024"
echo "检查点：$CHECKPOINT_DIR"
echo "日志：$RUN_LOG"

exec taskset -c 0-15 "$PYTHON_BIN" -m verl.trainer.main \
    "config=$CONFIG_PATH" \
    "worker.actor.model.model_path=$MODEL_PATH"
