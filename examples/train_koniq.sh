IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS=${#GPUS[@]}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export Q_COMPASS_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# Keep same-node GPU P2P enabled. Socket fallback needs more than the
# container's 64 MB /dev/shm for four NCCL ranks.
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_SOCKET_IFNAME=lo

export NCCL_DEBUG=INFO

set -x

MODEL_PATH="Qwen/Qwen3-VL-8B-Instruct"
# W&B reads credentials from WANDB_API_KEY or the local login.

python3 -m verl.trainer.main \
    config="${Q_COMPASS_ROOT}/examples/config_koniq_resample_prompt2_qwen3vl.yaml" \
    data.train_files="${Q_COMPASS_ROOT}/KONIQ/train.jsonl" \
    data.val_files="${Q_COMPASS_ROOT}/KONIQ/test.jsonl" \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.model.lora.rank=32 \
    worker.actor.optim.lr=5e-5 \
    trainer.experiment_name=koniq-qwen3-vl-8b \
    trainer.n_gpus_per_node=4 \
    trainer.find_last_checkpoint=false \
    # trainer.load_checkpoint_path="${Q_COMPASS_ROOT}/checkpoints/<project>/<experiment>/global_step_<N>"
