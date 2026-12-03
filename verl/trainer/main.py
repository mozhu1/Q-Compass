# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json

import ray
import torch.multiprocessing
from omegaconf import OmegaConf

# This container has a 64 MB /dev/shm. Keep DataLoader tensors on the
# filesystem-backed /tmp mount so worker prefetching cannot exhaust it.
torch.multiprocessing.set_sharing_strategy("file_system")

from ..single_controller.ray import RayWorkerGroup
from ..utils.tokenizer import get_processor, get_tokenizer
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import AutoRewardManager
from .config import PPOConfig
from .data_loader import create_dataloader
from .ray_trainer import RayPPOTrainer, ResourcePoolManager, Role

import os

# Supply conservative defaults while allowing the launcher to enable P2P on
# same-node GPUs and select the transport for the current machine.
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("NCCL_SHM_DISABLE", "1")

# please make sure main_task is not scheduled on head
@ray.remote(num_cpus=1)
class Runner:
    """A runner for RL training."""

    def run(self, config: PPOConfig):
        import json
        from transformers import AutoProcessor
        
        # print config
        print(json.dumps(config.to_dict(), indent=2))

        # Load the tokenizer.
        tokenizer = get_tokenizer(
            config.worker.actor.model.model_path,
            override_chat_template=config.data.override_chat_template,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )

        # Load the multimodal processor.
        processor = get_processor(
            config.worker.actor.model.model_path,
            override_chat_template=config.data.override_chat_template,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )

        # Fall back to AutoProcessor when Qwen3-VL is not detected.
        if processor is None:
            print(f"DEBUG: get_processor returned None. Manually loading for {config.worker.actor.model.model_path}")
            processor = AutoProcessor.from_pretrained(
                config.worker.actor.model.model_path,
                trust_remote_code=True
            )
            print(f"DEBUG: Manual load success: {type(processor)}")

        # Define resource pools and worker roles.
        ray_worker_group_cls = RayWorkerGroup
        role_worker_mapping = {
            Role.ActorRolloutRef: ray.remote(FSDPWorker),
            Role.Critic: ray.remote(FSDPWorker),
        }
        
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRolloutRef: global_pool_id,
            Role.Critic: global_pool_id,
        }
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        # Reward workers use the tokenizer without the multimodal processor.
        RemoteRewardManager = ray.remote(AutoRewardManager).options(num_cpus=config.worker.reward.num_cpus)
        reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer)
        val_reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer) 

        # Create data loaders.
        print(f"DEBUG: Creating dataloader with processor: {processor is not None}")
        train_dataloader, val_dataloader = create_dataloader(config.data, tokenizer, processor)

        # Initialize workers and start training.
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
        )
        trainer.init_workers()
        trainer.fit()

def main():
    cli_args = OmegaConf.from_cli()
    default_config = OmegaConf.structured(PPOConfig())

    if hasattr(cli_args, "config"):
        config_path = cli_args.pop("config", None)
        file_config = OmegaConf.load(config_path)
        default_config = OmegaConf.merge(default_config, file_config)

    ppo_config = OmegaConf.merge(default_config, cli_args)
    ppo_config: PPOConfig = OmegaConf.to_object(ppo_config)
    ppo_config.deep_post_init()

    if not ray.is_initialized():
        import os
        env_vars = {
            "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM", "false"),
            "NCCL_DEBUG": "WARN",
            "VLLM_LOGGING_LEVEL": "WARN",
            "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": os.environ.get(
                "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False"
            ),
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "VLLM_ALLREDUCE_USE_SYMM_MEM": "0",
        }
        # Propagate API key and OpenAI compatible model settings to Ray workers
        for key in ["DASHSCOPE_API_KEY", "OPENAI_API_KEY", "OPENAI_API_BASE_URL", "OPENAI_API_MODEL"]:
            if key in os.environ:
                env_vars[key] = os.environ[key]
                
        runtime_env = {
            "env_vars": env_vars
        }
        ray_num_cpus = int(os.environ.get("RAY_NUM_CPUS", "0"))
        ray.init(
            runtime_env=runtime_env,
            include_dashboard=os.environ.get("RAY_INCLUDE_DASHBOARD", "1") != "0",
            **({"num_cpus": ray_num_cpus} if ray_num_cpus > 0 else {}),
        )

    runner = Runner.remote()
    ray.get(runner.run.remote(ppo_config))

    if ppo_config.trainer.ray_timeline is not None:
        # use `export RAY_PROFILING=1` to record the ray timeline
        ray.timeline(filename=ppo_config.trainer.ray_timeline)


if __name__ == "__main__":
    main()
