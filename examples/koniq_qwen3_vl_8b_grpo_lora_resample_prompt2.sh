IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS=${#GPUS[@]}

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
    config=/root/cz/lq/lq_dashuaige/EasyR1_LQ/examples/config_koniq_resample_prompt2_qwen3vl.yaml \
    data.train_files=/root/cz/lq/lq_dashuaige/EasyR1_LQ/easyr1_prompt2_qcompass/train.jsonl \
    data.val_files=/root/cz/lq/lq_dashuaige/EasyR1_LQ/easyr1_prompt2_qcompass/test.jsonl \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.model.lora.rank=32 \
    worker.actor.optim.lr=5e-5 \
    trainer.experiment_name=koniq_8b_qcrd0d02_pcpr_start_8_g0_3_v2_2 \
    trainer.n_gpus_per_node=4 \
    trainer.find_last_checkpoint=true \
    # trainer.load_checkpoint_path=/home/data1/lq/ZhangXJ/EasyR1_LQ/checkpoints/koniq_3b_congtouxun_resample_prompt2_qwen3vl4b/koniq_self_distill/global_step_5
