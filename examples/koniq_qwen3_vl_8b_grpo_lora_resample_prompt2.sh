#!/bin/bash
# =============================================================================
# Qwen3-VL-4B x KonIQ GRPO + LoRA with Hindsight Trajectory Reconstruction
# =============================================================================

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3,4}
IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS=${#GPUS[@]}

# Triton links its CUDA driver helper with `-lcuda`; this user-local link
# directory supplies the 64-bit development linker name missing system-wide.
export LIBRARY_PATH=/home/data1/lq/libcuda-link:${LIBRARY_PATH:-}
export LD_LIBRARY_PATH=/home/data1/lq/libcuda-link:${LD_LIBRARY_PATH:-}

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_SOCKET_IFNAME=lo

export NCCL_DEBUG=INFO

set -x

cd /home/data1/lq/Q-Compass-code
# W&B reads WANDB_API_KEY from your environment or local login.
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-4B-Instruct}"
PYTHON_BIN="${PYTHON_BIN:-/home/data1/lq/envs/verl/bin/python}"
# W&B reads WANDB_API_KEY from your environment or local login.

"${PYTHON_BIN}" -m verl.trainer.main \
    config=/home/data1/lq/Q-Compass-code/examples/config_koniq_resample_prompt2_qwen3vl.yaml \
    data.train_files=/home/data1/lq/Q-Compass-code/datasets/Koniq/train.jsonl \
    data.val_files=/home/data1/lq/Q-Compass-code/datasets/Koniq/test.jsonl \
    "worker.actor.model.model_path=${MODEL_PATH}" \
    worker.actor.model.lora.rank=32 \
    worker.actor.optim.lr=5e-5 \
    trainer.save_lora_only=true \
    trainer.experiment_name=koniq_iqat1_split_batch64 \
    trainer.n_gpus_per_node=${NUM_GPUS} \
    trainer.find_last_checkpoint=true
