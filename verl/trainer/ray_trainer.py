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
"""
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface.
"""

import json
import os
import re
import time
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import Any, Optional, Type


import numpy as np
import ray
import torch
from ray.experimental.tqdm_ray import tqdm
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PreTrainedTokenizer, ProcessorMixin

from ..protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto
from ..single_controller.base import Worker
from ..single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from ..single_controller.ray.base import create_colocated_worker_cls
from ..utils import torch_functional as VF
from ..utils.checkpoint import CHECKPOINT_TRACKER, find_latest_ckpt, remove_obsolete_ckpt
from ..utils.logger import Tracker
from ..utils.logger.gen_logger import log_alignment_generations_to_wandb, log_pcpr_record_to_wandb
from ..utils.py_functional import convert_dict_to_str, timer, unflatten_dict
from ..utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import AutoRewardManager
from .config import PPOConfig
from .core_algos import (
    AdvantageEstimator,
    FixedKLController,
    KLController,
    compute_advantage_return,
    compute_kl,
    get_kl_controller,
)
from .metrics import (
    compute_data_metrics,
    compute_length_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)


_SCORE_PATTERN = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_SCORE_TEXT_LEFT_BOUNDARY = r"(?<![\d.])"
_SCORE_TEXT_RIGHT_BOUNDARY = r"(?!\d)"
_STRICT_THINK_ANSWER_PATTERN = re.compile(
    rf"^(\s*<think>.*?</think>\s*<answer>\s*)({_SCORE_PATTERN})(\s*</answer>\s*)$",
    re.DOTALL,
)
_GROUND_TRUTH_ANSWER_PATTERN = re.compile(rf"<answer>\s*({_SCORE_PATTERN})\s*</answer>", re.DOTALL)
_ANSWER_REWRITE_LOG_EXAMPLES = 5
_ANSWER_REWRITE_DEBUG_GROUPS = 6
_ANSWER_REWRITE_DEBUG_RESPONSES_PER_GROUP = 4
_ANSWER_REWRITE_DEBUG_TEXT_CHARS = 180
_ANSWER_REWRITE_SCORE_MIN = 0.0
_ANSWER_REWRITE_SCORE_MAX = 5.0
_ANSWER_REWRITE_LENGTH_RESERVE_TOKENS = 16
_QWEN_DECIMAL_TOKEN_ID = 13
_QWEN_DIGIT_TOKEN_ID_BASE = 15
_SELF_DISTILL_SCORE_PROMPT_ANCHOR = "Provide a score from 0.00 to 5.00. "
_SELF_DISTILL_SCORE_HINT_TEMPLATE = (
    "For training calibration only, use the target quality level {label}/5.00 to calibrate "
    "the severity of the visual flaws. Do not mention the target score, label, ground truth, "
    "or calibration signal in your reasoning. Justify the judgment only from visible image evidence. "
)
_SELF_DISTILL_LABEL_LEAK_PATTERNS = (
    r"\btrue\s+score\b",
    r"\btarget\s+score\b",
    r"\btarget\s+quality\s+level\b",
    r"\bground\s+truth\b",
    r"\b(?:the\s+)?label\b",
    r"\bcalibration(?:\s+signal)?\b",
    r"\bcalibrat(?:e|ed|es|ing)\b",
    r"\bgiven\s+score\b",
    r"\bprovided\s+score\b",
    r"\bknown\s+score\b",
    r"\bactual\s+score\b",
)


class Role(IntEnum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = auto()
    Rollout = auto()
    ActorRollout = auto()
    Critic = auto()
    RefPolicy = auto()
    RewardModel = auto()
    ActorRolloutRef = auto()


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        """Create ray resource pools for distributed training."""
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1 that can utilize different WorkerGroup for different models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker."""
        return self.resource_pool_dict[self.mapping[role]]

    def get_num_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        gpus_available = ray.available_resources().get("GPU", 0)
        gpus_required = self.get_num_gpus()
        if gpus_available < gpus_required:
            raise ValueError(f"Total available GPUs {gpus_available} is less than total desired GPUs {gpus_required}.")


def apply_kl_penalty(data: DataProto, kl_ctrl: KLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards."""
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]
    response_mask = data.batch["response_mask"]

    # compute kl between ref_policy and current policy
    kld = compute_kl(data.batch["old_log_probs"], data.batch["ref_log_probs"], kl_penalty=kl_penalty)
    kld = kld * response_mask  # (batch_size, response_length)

    data.batch["token_level_rewards"] = token_level_scores - kl_ctrl.kl_coef * kld

    current_kl = torch.mean(VF.masked_mean(kld, mask=response_mask, dim=-1)).item()
    metrics = {"actor/kl_penalty": current_kl, "actor/kl_coef": kl_ctrl.kl_coef}

    # According to https://github.com/huggingface/trl/blob/v0.11.0/trl/trainer/ppo_trainer.py#L880
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    return data, metrics


def compute_advantage(data: DataProto, adv_estimator: AdvantageEstimator, gamma: float = 1.0, lam: float = 1.0):
    """Compute advantage estimates for policy optimization."""
    adv_inputs = {
        "token_level_rewards": data.batch["token_level_rewards"],
        "response_mask": data.batch["response_mask"],
        "index": data.non_tensor_batch["uid"],
        "gamma": gamma,
        "lam": lam,
    }
    if "values" in data.batch:
        adv_inputs["values"] = data.batch["values"]

    if "reward_baselines" in data.batch:
        adv_inputs["reward_baselines"] = data.batch["reward_baselines"]

    advantages, returns = compute_advantage_return(adv_estimator, **adv_inputs)
    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def __init__(
        self,
        config: PPOConfig,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        train_dataloader: StatefulDataLoader,
        val_dataloader: StatefulDataLoader,
        role_worker_mapping: dict[Role, Type[Worker]],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: Type[RayWorkerGroup] = RayWorkerGroup,
        reward_fn: Optional[AutoRewardManager] = None,
        val_reward_fn: Optional[AutoRewardManager] = None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.val_reward_score = 0.0
        self.best_val_reward_score = -1.0
        self.best_global_step = None

        self.hybrid_engine = config.worker.hybrid_engine
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reward_model = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls

        # define KL control
        if config.algorithm.disable_kl:
            self.use_reference_policy = False
            self.kl_ctrl = FixedKLController(init_kl_coef=0.0)
            print("KL is disabled, no KL metrics will be logged. Please set `kl_coef=0` to log KL metrics.")
        else:
            self.use_reference_policy = True
            self.kl_ctrl = get_kl_controller(config.algorithm)

        if config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        else:
            self.use_critic = False

        if config.algorithm.adv_estimator not in list(AdvantageEstimator):
            raise NotImplementedError(f"Unknown advantage estimator: {config.algorithm.adv_estimator}.")

        if config.data.rollout_batch_size % config.worker.actor.global_batch_size != 0:
            raise ValueError("Rollout batch size must be divisible by actor global batch size.")

        if (
            config.data.rollout_batch_size * config.worker.rollout.n
        ) % config.worker.actor.micro_batch_size_per_device_for_experience != 0:
            raise ValueError(
                "Rollout batch size * rollout.n must be divisible by actor micro batch size for experience."
            )

        if self.use_critic:
            if config.data.rollout_batch_size % config.worker.critic.global_batch_size != 0:
                raise ValueError("Rollout batch size must be divisible by critic global batch size.")

            if (
                config.data.rollout_batch_size * config.worker.rollout.n
            ) % config.worker.critic.micro_batch_size_per_device_for_experience != 0:
                raise ValueError(
                    "Rollout batch size * rollout.n must be divisible by critic micro batch size for experience."
                )

        if (
            config.algorithm.adv_estimator in (AdvantageEstimator.GRPO, AdvantageEstimator.RLOO)
            and config.worker.rollout.n == 1
        ):
            raise ValueError("GRPO and RLOO algorithm need `config.worker.rollout.n > 1`.")

        if config.trainer.max_steps is not None:
            self.training_steps = config.trainer.max_steps
        elif config.data.mini_rollout_batch_size is not None:
            num_examples = len(train_dataloader) * config.data.mini_rollout_batch_size
            self.training_steps = num_examples // config.data.rollout_batch_size * config.trainer.total_epochs
        else:
            self.training_steps = len(train_dataloader) * config.trainer.total_epochs

        config.worker.actor.optim.training_steps = self.training_steps
        config.worker.critic.optim.training_steps = self.training_steps
        print(f"Total training steps: {self.training_steps}")

    def init_workers(self) -> None:
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor, rollout and ref
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRolloutRef)
            actor_rollout_ref_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRolloutRef], config=self.config.worker, role="actor_rollout_ref"
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout_ref"] = actor_rollout_ref_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.Critic], config=self.config.worker, role="critic"
            )
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create a reward model if reward_fn is None
        if self.use_reward_model:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.RewardModel], config=self.config.worker, role="reward"
            )
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`. Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg: dict[str, FSDPWorker] = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reward_model:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_ref_wg = all_wg["actor_rollout_ref"]
        self.actor_rollout_ref_wg.init_model()

    def _save_checkpoint(self) -> None:
        # path: {save_checkpoint_path}/global_step_{global_step}/{actor,critic}
        if self.val_reward_score > self.best_val_reward_score:
            self.best_val_reward_score = self.val_reward_score
            self.best_global_step = self.global_step

        remove_obsolete_ckpt(
            self.config.trainer.save_checkpoint_path,
            self.global_step,
            self.best_global_step,
            self.config.trainer.save_limit,
        )
        folder_path = os.path.join(self.config.trainer.save_checkpoint_path, f"global_step_{self.global_step}")
        actor_path = os.path.join(folder_path, "actor")
        self.actor_rollout_ref_wg.save_checkpoint(
            actor_path,
            save_model_only=self.config.trainer.save_model_only,
            save_lora_only=self.config.trainer.save_lora_only,
        )

        if self.use_critic:
            critic_path = os.path.join(folder_path, "critic")
            self.critic_wg.save_checkpoint(
                critic_path,
                save_model_only=self.config.trainer.save_model_only,
                save_lora_only=False,
            )

        dataloader_path = os.path.join(folder_path, "dataloader.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_path)

        checkpointer_tracker_info = {
            "best_global_step": self.best_global_step,
            "best_val_reward_score": round(self.best_val_reward_score, 4),
            "last_global_step": self.global_step,
            "last_actor_path": os.path.abspath(actor_path),
        }
        checkpointer_tracker_path = os.path.join(self.config.trainer.save_checkpoint_path, CHECKPOINT_TRACKER)
        with open(checkpointer_tracker_path, "w") as f:
            json.dump(checkpointer_tracker_info, f, ensure_ascii=False, indent=2)

    def _load_checkpoint(self) -> None:
        if self.config.trainer.load_checkpoint_path is not None:
            load_checkpoint_path = self.config.trainer.load_checkpoint_path
        elif self.config.trainer.find_last_checkpoint:
            load_checkpoint_path, tracker_info = find_latest_ckpt(self.config.trainer.save_checkpoint_path)
            if tracker_info is not None:
                self.best_val_reward_score = tracker_info.get("best_val_reward_score", 0.0)
                self.best_global_step = tracker_info.get("best_global_step", 0)
        else:
            load_checkpoint_path = None

        if load_checkpoint_path is None:
            return

        if "global_step_" not in load_checkpoint_path.strip(os.path.sep).split(os.path.sep)[-1]:
            raise ValueError("`load_checkpoint_path` should end with `global_step_*`.")

        print(f"Load from checkpoint: {load_checkpoint_path}.")
        self.global_step = int(load_checkpoint_path.strip(os.path.sep).split("global_step_")[-1])
        actor_path = os.path.join(load_checkpoint_path, "actor")
        self.actor_rollout_ref_wg.load_checkpoint(actor_path)
        if self.use_critic:
            critic_path = os.path.join(load_checkpoint_path, "critic")
            self.critic_wg.load_checkpoint(critic_path)

        dataloader_path = os.path.join(load_checkpoint_path, "dataloader.pt")
        if os.path.exists(dataloader_path):
            dataloader_state_dict = torch.load(dataloader_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"No dataloader state found at {dataloader_path}, will start from scratch.")

    def _maybe_log_val_generations(
        self, inputs: list[str], outputs: list[str], labels: list[str], scores: list[float]
    ) -> None:
        """Log a table of validation samples"""
        if self.config.trainer.val_generations_to_log <= 0:
            return

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, labels, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        samples = samples[: self.config.trainer.val_generations_to_log]
        self.logger.log_generation(samples, self.global_step)

    def _validate(self) -> dict[str, Any]:
        reward_tensor_lst = []
        # Lists to collect samples for the table
        sample_inputs, sample_outputs, sample_labels, sample_scores = [], [], [], []
        reward_metrics_lst = defaultdict(list)
        length_metrics_lst = defaultdict(list)
        print("Start validation...")
        self.actor_rollout_ref_wg.prepare_rollout_engine()
        for batch_dict in self.val_dataloader:
            test_batch = DataProto.from_single_dict(batch_dict)
            test_gen_batch = test_batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
            )
            repeat_times = self.config.worker.rollout.val_override_config.get("n", 1)
            test_gen_batch.meta_info = self.config.worker.rollout.val_override_config
            test_gen_batch.meta_info["min_pixels"] = self.config.data.min_pixels
            test_gen_batch.meta_info["max_pixels"] = self.config.data.max_pixels
            test_gen_batch.meta_info["video_fps"] = self.config.data.video_fps

            test_gen_batch, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_ref_wg.world_size)
            test_output_gen_batch = self.actor_rollout_ref_wg.generate_sequences(test_gen_batch)
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch, pad_size=pad_size * repeat_times)

            # repeat to align with repeated responses in rollout
            test_batch = test_batch.repeat(repeat_times=repeat_times, interleave=True)
            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            reward_tensor, reward_metrics = ray.get(self.val_reward_fn.compute_reward.remote(test_batch))

            # store generations
            input_ids = test_batch.batch["prompts"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            output_ids = test_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_inputs.extend(input_texts)
            sample_outputs.extend(output_texts)
            sample_labels.extend(test_batch.non_tensor_batch["ground_truth"].tolist())
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            for key, value in reward_metrics.items():
                reward_metrics_lst[key].extend(value)

            for key, value in compute_length_metrics(test_batch).items():
                length_metrics_lst[key].append(value)

        self.actor_rollout_ref_wg.release_rollout_engine()
        self._maybe_log_val_generations(sample_inputs, sample_outputs, sample_labels, sample_scores)
        self.val_reward_score = torch.cat(reward_tensor_lst, dim=0).sum(-1).mean().item()
        val_reward_metrics = {f"val/{key}_reward": value for key, value in reduce_metrics(reward_metrics_lst).items()}
        val_length_metrics = {f"val_{key}": value for key, value in reduce_metrics(length_metrics_lst).items()}
        print("Finish validation.")
        return {"val/reward_score": self.val_reward_score, **val_reward_metrics, **val_length_metrics}

    def _balance_batch(self, batch: DataProto, metrics: dict[str, Any], logging_prefix: str = "global_seqlen") -> None:
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_ref_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    @staticmethod
    def _extract_answer_score(text: Any) -> Optional[float]:
        text = str(text)
        matches = list(_GROUND_TRUTH_ANSWER_PATTERN.finditer(text))
        if matches:
            score_text = matches[-1].group(1)
        else:
            match = re.fullmatch(rf"\s*({_SCORE_PATTERN})\s*", text)
            if match is None:
                return None
            score_text = match.group(1)

        try:
            return float(score_text)
        except ValueError:
            return None

    @staticmethod
    def _move_score_toward_target(pred_score: float, target_score: float) -> float:
        gap = target_score - pred_score
        step = min(abs(gap) * 0.5, 0.6)
        if step == 0:
            return float(np.clip(pred_score, _ANSWER_REWRITE_SCORE_MIN, _ANSWER_REWRITE_SCORE_MAX))

        return float(np.clip(pred_score + np.sign(gap) * step, _ANSWER_REWRITE_SCORE_MIN, _ANSWER_REWRITE_SCORE_MAX))

    @staticmethod
    def _move_score_near_target(pred_score: float, target_score: float) -> float:
        return float(np.clip(target_score + 0.2 * (pred_score - target_score), _ANSWER_REWRITE_SCORE_MIN, _ANSWER_REWRITE_SCORE_MAX))

    @staticmethod
    def _qwen_score_text_to_token_ids(score_text: str) -> Optional[list[int]]:
        if re.fullmatch(r"\d\.\d\d", score_text) is None:
            return None

        token_ids = []
        for char in score_text:
            if char == ".":
                token_ids.append(_QWEN_DECIMAL_TOKEN_ID)
            else:
                token_ids.append(_QWEN_DIGIT_TOKEN_ID_BASE + int(char))
        return token_ids

    @classmethod
    def _replace_qwen_score_tokens(
        cls, original_response_ids: list[int], old_score_text: str, new_score_text: str
    ) -> tuple[Optional[list[int]], str]:
        old_score_ids = cls._qwen_score_text_to_token_ids(old_score_text)
        new_score_ids = cls._qwen_score_text_to_token_ids(new_score_text)
        if old_score_ids is None or new_score_ids is None:
            return None, "score_not_two_decimal"
        if len(old_score_ids) != len(new_score_ids):
            return None, "score_token_length_changed"

        last_start = None
        span_len = len(old_score_ids)
        for start in range(len(original_response_ids) - span_len + 1):
            if original_response_ids[start : start + span_len] == old_score_ids:
                last_start = start
        if last_start is None:
            return None, "score_tokens_not_found"

        new_response_ids = list(original_response_ids)
        new_response_ids[last_start : last_start + span_len] = new_score_ids
        return new_response_ids, "ok"

    def _tokenizer_id_upper_bound(self) -> int:
        vocab_size = getattr(self.tokenizer, "vocab_size", 0) or 0
        return max(len(self.tokenizer), int(vocab_size))

    def _validate_token_ids_before_logprob(self, batch: DataProto) -> None:
        token_id_upper_bound = self._tokenizer_id_upper_bound()

        for key in ("input_ids", "responses"):
            tensor = batch.batch[key]
            min_token_id = int(tensor.min().item())
            max_token_id = int(tensor.max().item())
            if min_token_id < 0 or max_token_id >= token_id_upper_bound:
                raise ValueError(
                    f"Invalid token ids before compute_log_probs: {key} has "
                    f"min={min_token_id}, max={max_token_id}, allowed=[0, {token_id_upper_bound})."
                )

    @staticmethod
    def _append_and_sync(path: str, text: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

    def _fit_response_text_under_safe_length(
        self,
        response_text: str,
        max_response_len: int,
        eos_token_ids: list[int],
    ) -> tuple[str, bool, int]:
        reserve = max(0, int(globals().get("_ANSWER_REWRITE_LENGTH_RESERVE_TOKENS", 16)))
        safe_len = max(1, max_response_len - reserve)
        response_text = str(response_text or "").strip()

        def final_token_len(text: str) -> int:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 0 or not eos_token_ids or int(ids[-1]) not in eos_token_ids:
                return len(ids) + 1
            return len(ids)

        if final_token_len(response_text) <= safe_len:
            return response_text, False, final_token_len(response_text)

        answer_matches = list(
            re.finditer(
                r"<answer>\s*(?:\\boxed\{)?([+-]?(?:\d+(?:\.\d*)?|\.\d+))\}?\s*</answer>",
                response_text,
                re.DOTALL,
            )
        )
        if answer_matches:
            answer_match = answer_matches[-1]
            prefix_text = response_text[: answer_match.start()].rstrip()
            suffix_text = response_text[answer_match.start():].strip()
            suffix_ids = self.tokenizer.encode(suffix_text, add_special_tokens=False)
            prefix_budget = max(0, safe_len - len(suffix_ids) - 1)
            prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=False)
            if len(prefix_ids) > prefix_budget:
                prefix_ids = prefix_ids[-prefix_budget:] if prefix_budget > 0 else []
                prefix_text = self.tokenizer.decode(prefix_ids, skip_special_tokens=True).strip()
            fitted = f"{prefix_text}\n{suffix_text}" if prefix_text else suffix_text
            if final_token_len(fitted) <= safe_len:
                return fitted, True, final_token_len(fitted)
            return suffix_text, True, final_token_len(suffix_text)

        ids = self.tokenizer.encode(response_text, add_special_tokens=False)
        truncated_ids = ids[: max(1, safe_len - 1)]
        fitted = self.tokenizer.decode(truncated_ids, skip_special_tokens=True).strip()
        return fitted, True, final_token_len(fitted)

    def _inject_self_distill_score_hint(self, raw_prompt_ids: Any, target_score: float) -> tuple[list[int], str]:
        prompt_text = self.tokenizer.decode(list(raw_prompt_ids), skip_special_tokens=False)
        label = f"{float(target_score):.2f}"
        hint = _SELF_DISTILL_SCORE_HINT_TEMPLATE.format(label=label)
        anchor = _SELF_DISTILL_SCORE_PROMPT_ANCHOR

        pos = prompt_text.rfind(anchor)
        if pos >= 0:
            insert_at = pos + len(anchor)
            prompt_text = prompt_text[:insert_at] + hint + prompt_text[insert_at:]
            status = f"anchor_injected label={label}"
        else:
            assistant_markers = ("<|im_start|>assistant", "<|assistant|>", "<|Assistant|>")
            marker_positions = [(prompt_text.rfind(marker), marker) for marker in assistant_markers]
            marker_positions = [(idx, marker) for idx, marker in marker_positions if idx >= 0]
            if marker_positions:
                insert_at, _ = max(marker_positions, key=lambda item: item[0])
                prompt_text = prompt_text[:insert_at].rstrip() + "\n" + hint + prompt_text[insert_at:]
                status = f"anchor_missing_inserted_before_assistant label={label}"
            else:
                prompt_text = prompt_text.rstrip() + "\n" + hint
                status = f"anchor_missing_appended label={label}"

        return self.tokenizer.encode(prompt_text, add_special_tokens=False), status

    def _build_self_distill_prompt_batch(
        self,
        original_gen_batch: Optional[DataProto],
        resample_items: list[dict[str, Any]],
    ) -> tuple[Optional[DataProto], list[str]]:
        if original_gen_batch is None or "raw_prompt_ids" not in original_gen_batch.non_tensor_batch:
            return None, ["missing_original_raw_prompt_ids"] * len(resample_items)

        group_indices = [int(item["group_idx"]) for item in resample_items]
        selected = original_gen_batch.index_select(group_indices)
        tensors = {key: selected.batch[key].clone() for key in selected.batch.keys()}
        non_tensors = {key: np.array(value, dtype=object).copy() for key, value in selected.non_tensor_batch.items()}
        meta_info = deepcopy(selected.meta_info)
        meta_info["n"] = 1

        prompt_statuses = []
        raw_prompt_ids_source = selected.non_tensor_batch.get("raw_prompt_ids")
        raw_prompt_ids = np.empty(len(raw_prompt_ids_source), dtype=object)
        for i, prompt_ids in enumerate(raw_prompt_ids_source):
            raw_prompt_ids[i] = list(prompt_ids)
        non_tensors["raw_prompt_ids"] = raw_prompt_ids

        for i, item in enumerate(resample_items):
            new_prompt_ids, status = self._inject_self_distill_score_hint(raw_prompt_ids[i], item["target_score"])
            raw_prompt_ids[i] = list(new_prompt_ids)
            prompt_statuses.append(status)

        return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors, meta_info=meta_info), prompt_statuses

    def _compute_think_mask(self, response_ids: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
        """Build the token mask used by QCRD when ``token_selection=think_only``.

        The mask covers reasoning tokens only. For Qwen-VL style outputs that
        omit ``<think>`` tags, everything before ``<answer>`` is treated as the
        reasoning span. Answer boundary tags are controlled separately by
        ``consistency_think_only_include_answer_tag``; numeric answer scores are
        never included by this mask.
        """
        think_open_ids = self.tokenizer.encode("<think>", add_special_tokens=False)
        think_close_ids = self.tokenizer.encode("</think>", add_special_tokens=False)
        answer_open_ids = self.tokenizer.encode("<answer>", add_special_tokens=False)
        
        batch_size, seq_len = response_ids.shape
        think_mask = torch.zeros_like(response_mask, dtype=response_mask.dtype)

        for b in range(batch_size):
            ids = response_ids[b].tolist()
            valid_len = int(response_mask[b].sum().item())
            in_think = False
            i = 0
            has_think_tags = False
            
            # 1. Try standard <think>...</think> tag parsing
            while i < valid_len:
                if not in_think and ids[i: i + len(think_open_ids)] == think_open_ids:
                    in_think = True
                    has_think_tags = True
                    i += len(think_open_ids)
                    continue
                if in_think and ids[i: i + len(think_close_ids)] == think_close_ids:
                    in_think = False
                    i += len(think_close_ids)
                    continue
                if in_think:
                    think_mask[b, i] = 1.0
                i += 1
                
            # 2. Fallback: If no <think> tags were found, treat everything before <answer> as reasoning.
            if not has_think_tags and valid_len > 0:
                answer_idx = -1
                for j in range(valid_len):
                    if ids[j: j + len(answer_open_ids)] == answer_open_ids:
                        answer_idx = j
                        break
                if answer_idx != -1:
                    think_mask[b, :answer_idx] = 1.0
                else:
                    # If even <answer> is not found, treat the entire response as reasoning.
                    think_mask[b, :valid_len] = 1.0

        return think_mask

    def _compute_answer_tag_mask(self, response_ids: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
        """Build a mask for the ``<answer>`` and ``</answer>`` boundary tags only."""
        answer_open_ids = self.tokenizer.encode("<answer>", add_special_tokens=False)
        answer_close_ids = self.tokenizer.encode("</answer>", add_special_tokens=False)

        batch_size, seq_len = response_ids.shape
        tag_mask = torch.zeros_like(response_mask, dtype=response_mask.dtype)
        if not answer_open_ids or not answer_close_ids:
            return tag_mask

        for b in range(batch_size):
            ids = response_ids[b].tolist()
            valid_len = int(response_mask[b].sum().item())
            j = 0
            while j < valid_len:
                if ids[j: j + len(answer_open_ids)] == answer_open_ids:
                    tag_mask[b, j: j + len(answer_open_ids)] = 1.0
                    j += len(answer_open_ids)
                    continue
                if ids[j: j + len(answer_close_ids)] == answer_close_ids:
                    tag_mask[b, j: j + len(answer_close_ids)] = 1.0
                    j += len(answer_close_ids)
                    continue
                j += 1

        return tag_mask

    def _build_consistency_alignment_batches(
        self,
        alignment_candidates: list[dict[str, Any]],
        original_gen_batch: Optional[DataProto],
        original_responses: torch.Tensor,
        original_response_mask: torch.Tensor,
        rollout_batch: DataProto,
    ) -> tuple[Optional[DataProto], Optional[DataProto]]:
        """Build two DataProto batches for consistency alignment.

        Returns ``(orig_align_batch, hint_align_batch)`` where:
        - ``orig_align_batch``: original prompt + original response  (for computing reference logprobs, no grad)
        - ``hint_align_batch``: hint prompt + original response  (for alignment forward with grad)

        Both share the same *response* tokens (the pre-PCPR originals) so that
        token-level KL can be computed position-by-position.
        """
        if not alignment_candidates or original_gen_batch is None:
            return None, None
        if "raw_prompt_ids" not in original_gen_batch.non_tensor_batch:
            return None, None

        n = self.config.worker.rollout.n
        eos_token_id = rollout_batch.meta_info.get("eos_token_id", self.tokenizer.eos_token_id)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
            if isinstance(pad_token_id, (list, tuple)):
                pad_token_id = pad_token_id[0]
        pad_token_id = int(pad_token_id)

        # Collect per-candidate data
        orig_prompt_ids_list = []
        hint_prompt_ids_list = []
        response_ids_list = []
        response_mask_list = []
        multi_modal_data_list = []

        for cand in alignment_candidates:
            sample_idx = cand["sample_idx"]
            group_idx = cand["group_idx"]
            target_score = cand["target_score"]

            # Original prompt ids
            raw_prompt_ids = original_gen_batch.non_tensor_batch["raw_prompt_ids"][group_idx]
            orig_prompt_ids_list.append(list(raw_prompt_ids))

            # Hint-augmented prompt ids
            hint_ids, _status = self._inject_self_distill_score_hint(raw_prompt_ids, target_score)
            hint_prompt_ids_list.append(hint_ids)

            # Original (pre-PCPR) response
            valid_len = int(original_response_mask[sample_idx].sum().item())
            resp_ids = original_responses[sample_idx][:valid_len].tolist()
            resp_mask = [1] * valid_len
            response_ids_list.append(resp_ids)
            response_mask_list.append(resp_mask)

            # Multi-modal data (image)
            mm_data = None
            if "multi_modal_data" in original_gen_batch.non_tensor_batch:
                try:
                    mm_data = original_gen_batch.non_tensor_batch["multi_modal_data"][group_idx]
                except Exception:
                    pass
            multi_modal_data_list.append(mm_data)

        # Determine max lengths for padding
        max_resp_len = max(len(r) for r in response_ids_list)
        max_orig_prompt_len = max(len(p) for p in orig_prompt_ids_list)
        max_hint_prompt_len = max(len(p) for p in hint_prompt_ids_list)
        max_orig_seq_len = max_orig_prompt_len + max_resp_len
        max_hint_seq_len = max_hint_prompt_len + max_resp_len
        num_align = len(alignment_candidates)

        def _build_batch(prompt_ids_list, max_prompt_len, max_seq_len):
            """Construct padded input_ids, attention_mask, position_ids, responses, response_mask."""
            input_ids = torch.full((num_align, max_seq_len), pad_token_id, dtype=torch.long)
            attn_mask = torch.zeros((num_align, max_seq_len), dtype=torch.long)
            resp_tensor = torch.full((num_align, max_resp_len), pad_token_id, dtype=torch.long)
            resp_mask_t = torch.zeros((num_align, max_resp_len), dtype=torch.float32)

            for i in range(num_align):
                prompt = prompt_ids_list[i]
                resp = response_ids_list[i]
                p_len = len(prompt)
                r_len = len(resp)
                total = p_len + r_len

                # Left-pad prompt, right-pad response
                pad_left = max_prompt_len - p_len
                input_ids[i, pad_left: pad_left + p_len] = torch.tensor(prompt, dtype=torch.long)
                input_ids[i, max_prompt_len: max_prompt_len + r_len] = torch.tensor(resp, dtype=torch.long)
                attn_mask[i, pad_left: pad_left + total] = 1

                resp_tensor[i, :r_len] = torch.tensor(resp, dtype=torch.long)
                resp_mask_t[i, :r_len] = 1.0

            # Position ids: cumulative sum of attention_mask - 1 (standard left-padded position ids)
            position_ids = attn_mask.cumsum(dim=-1) - 1
            position_ids = position_ids.clamp(min=0)
            # Handle 3D mrope if needed (check original rollout_batch)
            orig_pos = rollout_batch.batch.get("position_ids")
            if orig_pos is not None and orig_pos.ndim == 3:
                # Expand to (batch, n_heads, seq_len) for mrope
                n_heads = orig_pos.size(1)
                position_ids = position_ids.unsqueeze(1).expand(-1, n_heads, -1).contiguous()

            # Prompts tensor for the actor (prompt portion of input_ids)
            prompts_tensor = input_ids[:, :max_prompt_len].clone()

            return {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "position_ids": position_ids,
                "responses": resp_tensor,
                "response_mask": resp_mask_t,
                "prompts": prompts_tensor,
            }

        orig_tensors = _build_batch(orig_prompt_ids_list, max_orig_prompt_len, max_orig_seq_len)
        hint_tensors = _build_batch(hint_prompt_ids_list, max_hint_prompt_len, max_hint_seq_len)

        # Compute think_mask on the response tokens (same for both batches)
        think_mask = self._compute_think_mask(orig_tensors["responses"], orig_tensors["response_mask"])
        answer_tag_mask = self._compute_answer_tag_mask(orig_tensors["responses"], orig_tensors["response_mask"])

        # Build non-tensor data
        non_tensors = {}
        if any(m is not None for m in multi_modal_data_list):
            non_tensors["multi_modal_data"] = np.array(multi_modal_data_list, dtype=object)
        # UIDs for cache keying
        non_tensors["uid"] = np.array([str(uuid.uuid4()) for _ in range(num_align)], dtype=object)

        # Meta info
        base_meta = deepcopy(rollout_batch.meta_info)
        base_meta["min_pixels"] = self.config.data.min_pixels
        base_meta["max_pixels"] = self.config.data.max_pixels
        base_meta["video_fps"] = self.config.data.video_fps

        orig_meta = deepcopy(base_meta)
        hint_meta = deepcopy(base_meta)

        # Both batches carry think_mask (orig batch will also later carry align_ref_log_probs)
        orig_tensors["align_think_mask"] = think_mask
        orig_tensors["align_answer_tag_mask"] = answer_tag_mask
        orig_align_batch = DataProto.from_dict(tensors=orig_tensors, non_tensors=deepcopy(non_tensors), meta_info=orig_meta)
        hint_tensors["align_think_mask"] = think_mask
        hint_tensors["align_answer_tag_mask"] = answer_tag_mask
        hint_align_batch = DataProto.from_dict(tensors=hint_tensors, non_tensors=deepcopy(non_tensors), meta_info=hint_meta)

        print(
            f"[consistency_alignment] built alignment batches: "
            f"n_candidates={num_align}, "
            f"orig_seq_len={max_orig_seq_len}, hint_seq_len={max_hint_seq_len}, "
            f"resp_len={max_resp_len}, "
            f"think_tokens_total={int(think_mask.sum().item())}, "
            f"answer_tag_tokens_total={int(answer_tag_mask.sum().item())}",
            flush=True,
        )

        return orig_align_batch, hint_align_batch

    def _count_consistency_alignment_tokens(self, align_batch: Optional[DataProto]) -> int:
        """Count tokens that will actually be used by the configured QCRD/PRCD mask."""
        if align_batch is None:
            return 0
        try:
            response_mask = align_batch.batch["response_mask"]
            think_mask = align_batch.batch.get("align_think_mask")
            if think_mask is None:
                think_mask = torch.zeros_like(response_mask)
            answer_tag_mask = align_batch.batch.get("align_answer_tag_mask")
            if answer_tag_mask is None:
                answer_tag_mask = torch.zeros_like(response_mask)

            think_mask = think_mask.to(device=response_mask.device, dtype=response_mask.dtype)
            answer_tag_mask = answer_tag_mask.to(device=response_mask.device, dtype=response_mask.dtype)
            token_selection = str(getattr(self.config.trainer, "consistency_token_selection", "think_only"))
            include_answer_tag = bool(
                getattr(self.config.trainer, "consistency_think_only_include_answer_tag", False)
            )

            if token_selection == "think_only":
                align_mask = think_mask * response_mask
                if include_answer_tag:
                    align_mask = torch.clamp(align_mask + answer_tag_mask * response_mask, max=1.0)
            elif token_selection == "answer_only":
                align_mask = (1.0 - think_mask) * response_mask
            elif token_selection == "full_trajectory":
                align_mask = response_mask
            else:
                align_mask = think_mask * response_mask

            return int(align_mask.sum().item())
        except Exception as e:
            print(
                f"[consistency_alignment] failed to pre-count selected tokens: {type(e).__name__}: {e}",
                flush=True,
            )
            return 0

    @staticmethod
    def _format_two_decimal_score(score: float) -> str:
        score_min = float(globals().get("_ANSWER_REWRITE_SCORE_MIN", 0.0))
        score_max = float(globals().get("_ANSWER_REWRITE_SCORE_MAX", 5.0))
        return f"{float(np.clip(float(score), score_min, score_max)):.2f}"

    @staticmethod
    def _validate_policy_resampled_response_format(
        response_text: str,
        expected_score: Optional[float] = None,
    ) -> tuple[bool, str, Optional[float]]:
        response_text = str(response_text or "")
        matches = list(_GROUND_TRUTH_ANSWER_PATTERN.finditer(response_text))
        if not matches:
            return False, "missing_answer_tag", None

        final_match = matches[-1]
        if response_text[final_match.end():].strip():
            return False, "answer_tag_not_final", None

        reasoning_text = response_text[: final_match.start()]
        for pattern in _SELF_DISTILL_LABEL_LEAK_PATTERNS:
            if re.search(pattern, reasoning_text, flags=re.IGNORECASE):
                return False, f"label_leak={pattern}", None

        score_text = final_match.group(1).strip()
        try:
            score = float(score_text)
        except ValueError:
            return False, f"bad_answer_score={score_text!r}", None

        if not (
            globals().get("_ANSWER_REWRITE_SCORE_MIN", 0.0)
            <= score
            <= globals().get("_ANSWER_REWRITE_SCORE_MAX", 5.0)
        ):
            return False, f"answer_score_out_of_range={score:.4f}", score

        if expected_score is not None:
            expected_score_text = RayPPOTrainer._format_two_decimal_score(expected_score)
            if score_text != expected_score_text:
                return False, f"answer_score_mismatch expected={expected_score_text} got={score_text!r}", score
            expected_score_pattern = (
                rf"{_SCORE_TEXT_LEFT_BOUNDARY}{re.escape(expected_score_text)}{_SCORE_TEXT_RIGHT_BOUNDARY}"
            )
            if re.search(expected_score_pattern, reasoning_text):
                return False, f"anchor_score_leak_outside_answer={expected_score_text}", score

        return True, "ok", score

    def _pcpr_is_enabled(self) -> bool:
        return bool(getattr(self.config.trainer, "pcpr_enabled", False))

    def _pcpr_modify_count(
        self, group_size: int, parsed_count: int, fraction: Optional[float] = None
    ) -> int:
        if fraction is None:
            fraction = float(getattr(self.config.trainer, "pcpr_modify_fraction", 0.5))
        fraction = float(np.clip(fraction, 0.0, 1.0))
        requested = int(group_size * fraction)
        if requested <= 0 and fraction > 0:
            requested = 1
        return max(0, min(int(parsed_count), requested))

    @staticmethod
    def _pcpr_clip_score(score: float) -> float:
        score_min = float(globals().get("_ANSWER_REWRITE_SCORE_MIN", 0.0))
        score_max = float(globals().get("_ANSWER_REWRITE_SCORE_MAX", 5.0))
        return float(np.clip(float(score), score_min, score_max))

    def _pcpr_sample_anchor_score(self, target_score: float) -> float:
        std = max(0.0, float(getattr(self.config.trainer, "pcpr_anchor_std", 0.7)))
        truncation_sigma = max(0.0, float(getattr(self.config.trainer, "pcpr_anchor_truncation_sigma", 1.0)))
        target_score = self._pcpr_clip_score(target_score)
        if std == 0:
            return target_score

        lower = self._pcpr_clip_score(float(target_score) - truncation_sigma * std)
        upper = self._pcpr_clip_score(float(target_score) + truncation_sigma * std)
        for _ in range(64):
            sampled = float(np.random.normal(float(target_score), std))
            if lower <= sampled <= upper:
                return float(self._format_two_decimal_score(sampled))

        return float(self._format_two_decimal_score(target_score))

    def _pcpr_sample_score_closer_to_label(self, target_score: float, original_error: float) -> float:
        original_error = abs(float(original_error))
        if original_error <= 1e-6:
            return self._pcpr_clip_score(target_score)

        std = max(0.0, float(getattr(self.config.trainer, "pcpr_score_rewrite_std", 0.3)))
        if std == 0:
            return self._pcpr_clip_score(target_score)

        best_score = self._pcpr_clip_score(target_score)
        best_error = abs(best_score - target_score)
        for _ in range(32):
            candidate = self._pcpr_clip_score(np.random.normal(float(target_score), std))
            candidate_error = abs(candidate - target_score)
            if candidate_error < original_error - 1e-8:
                return candidate
            if candidate_error < best_error:
                best_score = candidate
                best_error = candidate_error

        direction = -1.0 if np.random.random() < 0.5 else 1.0
        fallback_gap = min(std, original_error * 0.5)
        fallback_score = self._pcpr_clip_score(float(target_score) + direction * fallback_gap)
        if abs(fallback_score - target_score) < original_error - 1e-8:
            return fallback_score
        return best_score

    def _pcpr_sample_near_label_score(
        self,
        target_score: float,
        original_error: Optional[float] = None,
        require_improvement: bool = True,
    ) -> tuple[Optional[float], str]:
        std = max(0.0, float(getattr(self.config.trainer, "pcpr_score_rewrite_std", 0.3)))
        truncation_sigma = max(0.0, float(getattr(self.config.trainer, "pcpr_score_rewrite_truncation_sigma", 1.0)))
        target_score = self._pcpr_clip_score(target_score)
        original_error = None if original_error is None else abs(float(original_error))
        lower = self._pcpr_clip_score(float(target_score) - truncation_sigma * std)
        upper = self._pcpr_clip_score(float(target_score) + truncation_sigma * std)

        best_score = None
        best_error = float("inf")
        for _ in range(64):
            sampled = target_score if std == 0 else float(np.random.normal(float(target_score), std))
            if not (lower <= sampled <= upper):
                continue
            score_text = self._format_two_decimal_score(sampled)
            sampled = float(score_text)
            sampled_error = abs(sampled - target_score)
            if sampled_error < best_error:
                best_score = sampled
                best_error = sampled_error
            if require_improvement and original_error is not None and sampled_error >= original_error - 1e-8:
                continue
            return sampled, f"sampled_near_label std={std:.4f}; trunc_sigma={truncation_sigma:.2f}"

        if require_improvement and original_error is not None:
            return None, (
                f"near_label_sample_failed std={std:.4f}; trunc_sigma={truncation_sigma:.2f}; "
                f"best_error={best_error:.4f}; original_error={original_error:.4f}"
            )

        if best_score is None:
            best_score = float(self._format_two_decimal_score(target_score))

        return best_score, f"sampled_near_label_best_effort std={std:.4f}; trunc_sigma={truncation_sigma:.2f}"

    @staticmethod
    def _pcpr_preserves_score_order(before_scores: list[float], after_scores: list[float]) -> bool:
        if len(before_scores) != len(after_scores):
            return False

        for i in range(len(before_scores)):
            for j in range(i + 1, len(before_scores)):
                before_delta = float(before_scores[i]) - float(before_scores[j])
                after_delta = float(after_scores[i]) - float(after_scores[j])
                if before_delta < -1e-8 and after_delta > 1e-8:
                    return False
                if before_delta > 1e-8 and after_delta < -1e-8:
                    return False

        return True

    def _pcpr_local_log_dir(self) -> str:
        configured = getattr(self.config.trainer, "pcpr_local_log_dir", None)
        if configured:
            log_dir = os.path.abspath(os.path.expanduser(str(configured)))
        else:
            log_dir = os.path.join(self.config.trainer.save_checkpoint_path, "pcpr_records")
        os.makedirs(log_dir, exist_ok=True)
        return log_dir

    def _pcpr_record_paths(self) -> tuple[str, str]:
        log_dir = self._pcpr_local_log_dir()
        return (
            os.path.join(log_dir, "pcpr_records.jsonl"),
            os.path.join(log_dir, "pcpr_records.txt"),
        )

    @staticmethod
    def _pcpr_image_name(image: Any) -> str:
        """Return a compact image identifier without writing image snapshots."""
        if image is None:
            return ""
        if isinstance(image, str):
            return os.path.basename(image) or image
        filename = getattr(image, "filename", None)
        if filename:
            return os.path.basename(str(filename)) or str(filename)
        return type(image).__name__

    def _pcpr_prompt_texts(
        self,
        original_gen_batch: Optional[DataProto],
        group_idx: int,
        anchor_score: Optional[float] = None,
    ) -> tuple[str, str, str]:
        if original_gen_batch is None or "raw_prompt_ids" not in original_gen_batch.non_tensor_batch:
            return "", "", "missing_original_raw_prompt_ids"

        try:
            raw_prompt_ids = original_gen_batch.non_tensor_batch["raw_prompt_ids"][int(group_idx)]
            original_prompt = self.tokenizer.decode(list(raw_prompt_ids), skip_special_tokens=False)
            if anchor_score is None:
                return original_prompt, "", "no_score_conditioned_prompt"
            hint_ids, prompt_status = self._inject_self_distill_score_hint(raw_prompt_ids, float(anchor_score))
            score_prompt = self.tokenizer.decode(list(hint_ids), skip_special_tokens=False)
            return original_prompt, score_prompt, prompt_status
        except Exception as e:
            return "", "", f"prompt_decode_failed:{type(e).__name__}:{e}"

    @staticmethod
    def _format_pcpr_record(entry: dict[str, Any], n: int) -> str:
        def fmt(value: Any) -> str:
            if value is None:
                return "None"
            if isinstance(value, float):
                return f"{value:.6f}"
            return str(value)

        return (
            "========================= PCPR RECORD =========================\n"
            f"Global Step: {entry.get('global_step')}\n"
            f"Mode: {entry.get('mode')}\n"
            f"Trajectory Resample Reason: {entry.get('resample_reason', '')}\n"
            f"Group Index: {entry.get('group_idx')} | Group Response No.: {entry.get('group_offset')} / {n} | "
            f"Sample Index: {entry.get('sample_idx')}\n"
            f"Image Info: {entry.get('image_info', '')}\n"
            f"Ground Truth Score: {fmt(entry.get('ground_truth_score'))}\n"
            f"Pred Score Before: {fmt(entry.get('pred_score_before'))}\n"
            f"Score After: {fmt(entry.get('score_after'))}\n"
            f"Absolute Error Before: {fmt(entry.get('error_before'))}\n"
            f"Absolute Error After: {fmt(entry.get('error_after'))}\n"
            f"Anchor Score: {fmt(entry.get('anchor_score'))}\n"
            f"Policy Avg LogProb: {fmt(entry.get('policy_avg_logprob'))}\n"
            f"Elapsed Seconds: {fmt(entry.get('elapsed_s'))}\n"
            f"Image Name: {entry.get('image_name', '')}\n"
            f"Status: {entry.get('status', '')}\n"
            f"Prompt Status: {entry.get('prompt_status', '')}\n"
            f"Accepted PCPR Modified Responses This Step: {entry.get('step_accepted_pcpr_modified_responses', 'NA')}\n"
            f"Cumulative PCPR Modified Responses: {entry.get('cumulative_pcpr_modified_responses', 'NA')}\n"
            f"Original Prompt:\n"
            f"--------------------------------------------------\n"
            f"{entry.get('original_prompt', '')}\n"
            f"--------------------------------------------------\n"
            f"Score-Conditioned Prompt:\n"
            f"--------------------------------------------------\n"
            f"{entry.get('score_conditioned_prompt', '')}\n"
            f"--------------------------------------------------\n"
            f"Original Output:\n"
            f"--------------------------------------------------\n"
            f"{entry.get('original_output', '')}\n"
            f"--------------------------------------------------\n"
            f"Modified Output:\n"
            f"--------------------------------------------------\n"
            f"{entry.get('modified_output', '')}\n"
            f"===============================================================\n\n"
        )

    def _save_pcpr_record_immediately(self, entry: dict[str, Any], n: int) -> None:
        jsonl_path, txt_path = self._pcpr_record_paths()
        try:
            self._append_and_sync(jsonl_path, json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[Logging Error] failed to write PCPR jsonl record immediately: {e}", flush=True)

        try:
            self._append_and_sync(txt_path, self._format_pcpr_record(entry, n))
        except Exception as e:
            print(f"[Logging Error] failed to write PCPR text record immediately: {e}", flush=True)

    def _build_pcpr_policy_logprob_batch(
        self,
        candidates: list[dict[str, Any]],
        original_gen_batch: Optional[DataProto],
        rollout_batch: DataProto,
        eos_token_id: Any,
        eos_token_to_append: int,
        pad_token_id: int,
    ) -> Optional[DataProto]:
        if not candidates or original_gen_batch is None:
            return None
        if "raw_prompt_ids" not in original_gen_batch.non_tensor_batch:
            return None

        prompt_ids_list = []
        response_ids_list = []
        multi_modal_data_list = []
        uid_list = []
        for idx, cand in enumerate(candidates):
            group_idx = int(cand["group_idx"])
            raw_prompt_ids = original_gen_batch.non_tensor_batch["raw_prompt_ids"][group_idx]
            response_ids = list(cand.get("response_ids") or [])
            if not response_ids:
                response_ids = self.tokenizer.encode(str(cand.get("response_text", "")), add_special_tokens=False)
            if len(response_ids) == 0 or int(response_ids[-1]) not in cand.get("eos_token_ids", []):
                response_ids.append(eos_token_to_append)

            prompt_ids_list.append(list(raw_prompt_ids))
            response_ids_list.append(response_ids)
            mm_data = None
            if "multi_modal_data" in original_gen_batch.non_tensor_batch:
                try:
                    mm_data = original_gen_batch.non_tensor_batch["multi_modal_data"][group_idx]
                except Exception:
                    mm_data = None
            multi_modal_data_list.append(mm_data)
            uid_list.append(f"pcpr-g{group_idx}")

        num_items = len(candidates)
        max_prompt_len = max(len(p) for p in prompt_ids_list)
        max_resp_len = max(len(r) for r in response_ids_list)
        max_seq_len = max_prompt_len + max_resp_len

        input_ids = torch.full((num_items, max_seq_len), pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((num_items, max_seq_len), dtype=torch.long)
        resp_tensor = torch.full((num_items, max_resp_len), pad_token_id, dtype=torch.long)
        resp_mask = torch.zeros((num_items, max_resp_len), dtype=torch.float32)

        for i, (prompt_ids, response_ids) in enumerate(zip(prompt_ids_list, response_ids_list)):
            p_len = len(prompt_ids)
            r_len = len(response_ids)
            pad_left = max_prompt_len - p_len
            input_ids[i, pad_left : pad_left + p_len] = torch.tensor(prompt_ids, dtype=torch.long)
            input_ids[i, max_prompt_len : max_prompt_len + r_len] = torch.tensor(response_ids, dtype=torch.long)
            attn_mask[i, pad_left : max_prompt_len + r_len] = 1
            resp_tensor[i, :r_len] = torch.tensor(response_ids, dtype=torch.long)
            resp_mask[i, :r_len] = 1.0

        position_ids = attn_mask.cumsum(dim=-1) - 1
        position_ids = position_ids.clamp(min=0)
        original_position_ids = rollout_batch.batch.get("position_ids")
        if original_position_ids is not None and original_position_ids.ndim == 3:
            n_heads = original_position_ids.size(1)
            position_ids = position_ids.unsqueeze(1).expand(-1, n_heads, -1).contiguous()

        tensors = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "position_ids": position_ids,
            "responses": resp_tensor,
            "response_mask": resp_mask,
            "prompts": input_ids[:, :max_prompt_len].clone(),
        }
        non_tensors = {"uid": np.array(uid_list, dtype=object)}
        if any(mm is not None for mm in multi_modal_data_list):
            non_tensors["multi_modal_data"] = np.array(multi_modal_data_list, dtype=object)

        meta_info = deepcopy(rollout_batch.meta_info)
        meta_info["min_pixels"] = self.config.data.min_pixels
        meta_info["max_pixels"] = self.config.data.max_pixels
        meta_info["video_fps"] = self.config.data.video_fps
        return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors, meta_info=meta_info)

    def _score_pcpr_candidates_under_original_prompt(
        self,
        candidates: list[dict[str, Any]],
        original_gen_batch: Optional[DataProto],
        rollout_batch: DataProto,
        eos_token_id: Any,
        eos_token_to_append: int,
        pad_token_id: int,
        stats: dict[str, Any],
    ) -> None:
        if not candidates:
            return
        policy_batch = self._build_pcpr_policy_logprob_batch(
            candidates=candidates,
            original_gen_batch=original_gen_batch,
            rollout_batch=rollout_batch,
            eos_token_id=eos_token_id,
            eos_token_to_append=eos_token_to_append,
            pad_token_id=pad_token_id,
        )
        if policy_batch is None:
            for cand in candidates:
                cand["policy_status"] = "missing_original_prompt_for_logprob"
            stats["policy_logprob_skipped"] += len(candidates)
            return

        release_rollout = bool(getattr(self.config.trainer, "pcpr_release_rollout_for_logprob", True))
        released_rollout = False
        started = time.perf_counter()
        try:
            if release_rollout:
                try:
                    self.actor_rollout_ref_wg.release_rollout_engine()
                    released_rollout = True
                except Exception as e:
                    print(
                        f"[PCPR][policy_logprob] rollout release skipped/failed: {type(e).__name__}: {e}",
                        flush=True,
                    )

            self._validate_token_ids_before_logprob(policy_batch)
            policy_batch_padded, pad_size = pad_dataproto_to_divisor(
                policy_batch, self.actor_rollout_ref_wg.world_size
            )
            logprob_output = self.actor_rollout_ref_wg.compute_log_probs(policy_batch_padded)
            logprob_output = unpad_dataproto(logprob_output, pad_size=pad_size)
            old_log_probs = logprob_output.batch["old_log_probs"]
            response_mask = policy_batch.batch["response_mask"].to(dtype=old_log_probs.dtype)
            token_counts = response_mask.sum(dim=-1).clamp(min=1.0)
            avg_log_probs = (old_log_probs * response_mask).sum(dim=-1) / token_counts
            sum_log_probs = (old_log_probs * response_mask).sum(dim=-1)
            for cand, avg_lp, sum_lp, tok_count in zip(candidates, avg_log_probs, sum_log_probs, token_counts):
                cand["policy_avg_logprob"] = float(avg_lp.item())
                cand["policy_sum_logprob"] = float(sum_lp.item())
                cand["policy_token_count"] = int(tok_count.item())
                cand["policy_status"] = "ok"
            stats["policy_logprob_scored"] += len(candidates)
        except Exception as e:
            for cand in candidates:
                cand["policy_status"] = f"logprob_failed:{type(e).__name__}:{e}"
            stats["policy_logprob_failed"] += len(candidates)
            print(f"[PCPR][policy_logprob] failed: {type(e).__name__}: {e}", flush=True)
        finally:
            stats["policy_logprob_time_s"] += time.perf_counter() - started
            if released_rollout:
                self._rollout_engine_released_in_make_batch = True

    def _process_pcpr_resample_items(
        self,
        resample_items: list[dict[str, Any]],
        original_gen_batch: Optional[DataProto],
        rollout_batch: DataProto,
        max_response_len: int,
        eos_token_id: Any,
        eos_token_ids: list[int],
        eos_token_to_append: int,
        pad_token_id: int,
        stats: dict[str, Any],
    ) -> dict[int, dict[str, Any]]:
        if not resample_items:
            return {}

        started = time.perf_counter()
        candidates_per_sample = max(1, int(getattr(self.config.trainer, "pcpr_candidates_per_sample", 1)))
        max_attempts = max(1, int(getattr(self.config.trainer, "pcpr_max_resample_attempts", 1)))
        require_improvement = bool(getattr(self.config.trainer, "pcpr_require_score_improvement", True))

        pending_items = []
        for item in resample_items:
            for candidate_idx in range(candidates_per_sample):
                candidate_item = dict(item)
                candidate_item["candidate_idx"] = candidate_idx
                candidate_item["anchor_score"] = self._pcpr_sample_anchor_score(item["label_score"])
                candidate_item["target_score"] = candidate_item["anchor_score"]
                candidate_item["expected_score_text"] = self._format_two_decimal_score(candidate_item["target_score"])
                pending_items.append(candidate_item)

        valid_candidates: list[dict[str, Any]] = []
        for attempt in range(1, max_attempts + 1):
            if not pending_items:
                break

            prompt_batch, prompt_statuses = self._build_self_distill_prompt_batch(original_gen_batch, pending_items)
            if prompt_batch is None:
                stats["resample_missing_prompt"] += len(pending_items)
                break

            gen_started = time.perf_counter()
            attempt_prompt_batch, pad_size = pad_dataproto_to_divisor(
                prompt_batch, self.actor_rollout_ref_wg.world_size
            )
            resampled_output = self.actor_rollout_ref_wg.generate_sequences(attempt_prompt_batch)
            resampled_output = unpad_dataproto(resampled_output, pad_size=pad_size)
            stats["resample_generate_time_s"] += time.perf_counter() - gen_started

            responses = resampled_output.batch["responses"]
            response_mask = resampled_output.batch["response_mask"]
            next_pending_items = []
            skip_special_tokens = self.config.worker.reward.skip_special_tokens

            for i, item in enumerate(pending_items):
                valid_response_len = int(response_mask[i].sum().item())
                valid_response_ids = responses[i][:valid_response_len]
                last_token_id = int(valid_response_ids[-1].item()) if len(valid_response_ids) > 0 else None
                has_eos = last_token_id in eos_token_ids if last_token_id is not None else False
                response_text = self.tokenizer.decode(valid_response_ids, skip_special_tokens=skip_special_tokens)
                expected_score = float(item["target_score"])
                expected_score_text = self._format_two_decimal_score(expected_score)
                is_valid, format_status, answer_score = self._validate_policy_resampled_response_format(
                    response_text,
                    expected_score=expected_score,
                )
                if not is_valid:
                    stats["resample_invalid_format"] += 1
                    item["last_pcpr_status"] = (
                        f"attempt={attempt}; {prompt_statuses[i]}; {format_status}; "
                        f"generated_len={valid_response_len}/{max_response_len}"
                    )
                    if attempt < max_attempts:
                        retry_item = dict(item)
                        retry_item["anchor_score"] = self._pcpr_sample_anchor_score(item["label_score"])
                        retry_item["target_score"] = retry_item["anchor_score"]
                        retry_item["expected_score_text"] = self._format_two_decimal_score(retry_item["target_score"])
                        next_pending_items.append(retry_item)
                    continue

                response_text, was_truncated, final_len = self._fit_response_text_under_safe_length(
                    response_text=response_text,
                    max_response_len=max_response_len,
                    eos_token_ids=eos_token_ids,
                )
                is_valid_after_fit, fit_status, fit_answer_score = self._validate_policy_resampled_response_format(
                    response_text,
                    expected_score=expected_score,
                )
                if not is_valid_after_fit:
                    stats["resample_invalid_after_fit"] += 1
                    item["last_pcpr_status"] = (
                        f"attempt={attempt}; {prompt_statuses[i]}; format_ok_before_fit={answer_score:.4f}; "
                        f"after_fit={fit_status}; final_len={final_len}/{max_response_len}"
                    )
                    if attempt < max_attempts:
                        retry_item = dict(item)
                        retry_item["anchor_score"] = self._pcpr_sample_anchor_score(item["label_score"])
                        retry_item["target_score"] = retry_item["anchor_score"]
                        retry_item["expected_score_text"] = self._format_two_decimal_score(retry_item["target_score"])
                        next_pending_items.append(retry_item)
                    continue

                label_score = float(item["label_score"])
                pred_score = float(item["pred_score"])
                error_before = abs(pred_score - label_score)
                error_after = abs(float(fit_answer_score) - label_score)
                if require_improvement and error_after >= error_before - 1e-8:
                    stats["resample_not_improved"] += 1
                    item["last_pcpr_status"] = (
                        f"attempt={attempt}; {prompt_statuses[i]}; not_improved "
                        f"error_before={error_before:.4f}; error_after={error_after:.4f}; "
                        f"answer_score={fit_answer_score:.4f}"
                    )
                    if attempt < max_attempts:
                        retry_item = dict(item)
                        retry_item["anchor_score"] = self._pcpr_sample_anchor_score(item["label_score"])
                        retry_item["target_score"] = retry_item["anchor_score"]
                        retry_item["expected_score_text"] = self._format_two_decimal_score(retry_item["target_score"])
                        next_pending_items.append(retry_item)
                    continue

                response_ids = self.tokenizer.encode(response_text, add_special_tokens=False)
                if len(response_ids) == 0 or int(response_ids[-1]) not in eos_token_ids:
                    response_ids.append(eos_token_to_append)
                if len(response_ids) > max_response_len:
                    stats["resample_overlong"] += 1
                    continue

                status = (
                    f"pcpr_resampled; {prompt_statuses[i]}; attempt={attempt}/{max_attempts}; "
                    f"candidate={item.get('candidate_idx', 0) + 1}/{candidates_per_sample}; "
                    f"anchor={float(item['anchor_score']):.4f}; pred_before={pred_score:.4f}; "
                    f"label={label_score:.4f}; expected_answer={expected_score_text}; "
                    f"answer_score={float(fit_answer_score):.4f}; "
                    f"error={error_before:.4f}->{error_after:.4f}; generated_len={valid_response_len}/{max_response_len}"
                )
                if was_truncated:
                    status = f"{status}; length_safe_truncated final_len={final_len}/{max_response_len}"

                valid_candidates.append(
                    {
                        **item,
                        "response_text": response_text,
                        "response_ids": response_ids,
                        "has_eos": has_eos,
                        "score_after": float(fit_answer_score),
                        "error_before": error_before,
                        "error_after": error_after,
                        "status": status,
                        "prompt_status": prompt_statuses[i],
                        "eos_token_ids": eos_token_ids,
                    }
                )
                stats["resample_valid_candidates"] += 1

            pending_items = next_pending_items

        if bool(getattr(self.config.trainer, "pcpr_policy_logprob_filter", True)) and valid_candidates:
            self._score_pcpr_candidates_under_original_prompt(
                candidates=valid_candidates,
                original_gen_batch=original_gen_batch,
                rollout_batch=rollout_batch,
                eos_token_id=eos_token_id,
                eos_token_to_append=eos_token_to_append,
                pad_token_id=pad_token_id,
                stats=stats,
            )

        min_avg_logprob = getattr(self.config.trainer, "pcpr_min_policy_avg_logprob", None)
        if min_avg_logprob is not None:
            min_avg_logprob = float(min_avg_logprob)

        sample_to_candidates: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for cand in valid_candidates:
            if min_avg_logprob is not None:
                avg_logprob = cand.get("policy_avg_logprob")
                if avg_logprob is None or float(avg_logprob) < min_avg_logprob:
                    stats["policy_logprob_rejected"] += 1
                    continue
            sample_to_candidates[int(cand["sample_idx"])].append(cand)

        selected: dict[int, dict[str, Any]] = {}
        for sample_idx, cands in sample_to_candidates.items():
            cands = sorted(
                cands,
                key=lambda cand: (
                    cand.get("policy_avg_logprob", float("-inf")),
                    -float(cand.get("error_after", float("inf"))),
                ),
                reverse=True,
            )
            selected[sample_idx] = cands[0]
            stats["trajectory_resampled"] += 1

        stats["resample_total_time_s"] += time.perf_counter() - started
        if pending_items:
            stats["resample_unresolved_candidates"] += len(pending_items)
            skipped = []
            for item in pending_items[:5]:
                skipped.append(
                    f"sample={item['sample_idx']} label={float(item['label_score']):.4f} "
                    f"last_status={item.get('last_pcpr_status', 'unknown')}"
                )
            print(
                "[PCPR][resample] "
                f"skipped {len(pending_items)} candidate attempts after {max_attempts} rounds: "
                + " | ".join(skipped),
                flush=True,
            )

        return selected

    def _decode_first_generated_response(self, output_batch: DataProto) -> str:
        responses = output_batch.batch["responses"]
        response_mask = output_batch.batch["response_mask"]
        valid_len = int(response_mask[0].sum().item())
        valid_response_ids = responses[0][:valid_len]
        skip_special_tokens = self.config.worker.reward.skip_special_tokens
        return self.tokenizer.decode(valid_response_ids, skip_special_tokens=skip_special_tokens)

    def _maybe_log_alignment_generation_comparison(
        self,
        alignment_candidates: list[dict[str, Any]],
        original_gen_batch: Optional[DataProto],
        pre_surgery_responses: Optional[torch.Tensor],
        pre_surgery_response_mask: Optional[torch.Tensor],
    ) -> None:
        if not bool(getattr(self.config.trainer, "qcrd_log_generations_to_wandb", False)):
            return
        if (self.global_step - 1) % 10 != 0:
            return
        if not alignment_candidates or original_gen_batch is None:
            return
        if pre_surgery_responses is None or pre_surgery_response_mask is None:
            return
        if "raw_prompt_ids" not in original_gen_batch.non_tensor_batch:
            return

        cand = alignment_candidates[0]
        group_idx = int(cand["group_idx"])
        sample_idx = int(cand["sample_idx"])
        target_score = float(cand["target_score"])

        try:
            rollout_was_released = bool(getattr(self, "_rollout_engine_released_in_make_batch", False))
            if rollout_was_released:
                self.actor_rollout_ref_wg.prepare_rollout_engine()
                self._rollout_engine_released_in_make_batch = False

            original_prompt_batch = original_gen_batch.index_select([group_idx])
            score_prompt_batch, prompt_statuses = self._build_self_distill_prompt_batch(
                original_gen_batch,
                [
                    {
                        "group_idx": group_idx,
                        "sample_idx": sample_idx,
                        "target_score": target_score,
                    }
                ],
            )
            if score_prompt_batch is None:
                return

            original_prompt_batch.meta_info = deepcopy(original_prompt_batch.meta_info)
            score_prompt_batch.meta_info = deepcopy(score_prompt_batch.meta_info)
            original_prompt_batch.meta_info["n"] = 1
            score_prompt_batch.meta_info["n"] = 1

            raw_prompt_ids = original_gen_batch.non_tensor_batch["raw_prompt_ids"][group_idx]
            original_prompt = self.tokenizer.decode(list(raw_prompt_ids), skip_special_tokens=False)
            score_prompt_ids = score_prompt_batch.non_tensor_batch["raw_prompt_ids"][0]
            score_prompt = self.tokenizer.decode(list(score_prompt_ids), skip_special_tokens=False)

            original_output = self.actor_rollout_ref_wg.generate_sequences(original_prompt_batch)
            score_output = self.actor_rollout_ref_wg.generate_sequences(score_prompt_batch)
            original_generation = self._decode_first_generated_response(original_output)
            score_generation = self._decode_first_generated_response(score_output)

            valid_len = int(pre_surgery_response_mask[sample_idx].sum().item())
            on_policy_ids = pre_surgery_responses[sample_idx][:valid_len]
            on_policy_rollout = self.tokenizer.decode(
                on_policy_ids,
                skip_special_tokens=self.config.worker.reward.skip_special_tokens,
            )

            image_info = ""
            if "multi_modal_data" in original_gen_batch.non_tensor_batch:
                try:
                    image_info = str(original_gen_batch.non_tensor_batch["multi_modal_data"][group_idx])
                except Exception:
                    image_info = ""

            log_alignment_generations_to_wandb(
                {
                    "sample_idx": sample_idx,
                    "group_idx": group_idx,
                    "label": f"{target_score:.2f}",
                    "image_info": image_info,
                    "original_prompt": original_prompt,
                    "score_conditioned_prompt": score_prompt,
                    "on_policy_rollout": on_policy_rollout,
                    "original_prompt_generation": original_generation,
                    "score_conditioned_generation": score_generation,
                    "prompt_status": prompt_statuses[0] if prompt_statuses else "",
                },
                step=self.global_step,
            )
            print(
                f"[consistency_alignment][wandb_generations] step={self.global_step} "
                f"group={group_idx} sample={sample_idx} label={target_score:.2f}",
                flush=True,
            )
        except Exception as e:
            print(
                f"[consistency_alignment][wandb_generations] failed at step={self.global_step}: "
                f"{type(e).__name__}: {e}",
                flush=True,
            )

    def _rewrite_answer_scores_toward_ground_truth(
        self,
        rollout_batch: DataProto,
        source_batch: DataProto,
        metrics: dict[str, Any],
        original_gen_batch: Optional[DataProto] = None,
    ) -> DataProto:
        n = self.config.worker.rollout.n
        ground_truth = source_batch.non_tensor_batch.get("ground_truth")
        if n <= 1 or ground_truth is None:
            return rollout_batch

        responses = rollout_batch.batch["responses"]
        response_mask = rollout_batch.batch["response_mask"]
        max_response_len = responses.size(1)
        attention_mask = rollout_batch.batch["attention_mask"]
        # Save originals before PCPR modifications for consistency alignment.
        # These are needed for consistency alignment later
        _pre_pcpr_responses = responses.clone().detach()
        _pre_pcpr_response_mask = response_mask.clone().detach()
        prompts = rollout_batch.batch["prompts"]
        eos_token_id = rollout_batch.meta_info.get("eos_token_id", self.tokenizer.eos_token_id)
        eos_token_ids = eos_token_id if isinstance(eos_token_id, (list, tuple, set)) else [eos_token_id]
        eos_token_ids = [int(token_id) for token_id in eos_token_ids if token_id is not None]
        tokenizer_pad_token_id = self.tokenizer.pad_token_id
        tokenizer_eos_token_id = self.tokenizer.eos_token_id
        if isinstance(tokenizer_eos_token_id, (list, tuple, set)):
            tokenizer_eos_token_id = next(iter(tokenizer_eos_token_id), None)
        fallback_token_id = tokenizer_pad_token_id if tokenizer_pad_token_id is not None else tokenizer_eos_token_id
        eos_token_to_append = eos_token_ids[0] if eos_token_ids else int(fallback_token_id)
        pad_token_id = tokenizer_pad_token_id if tokenizer_pad_token_id is not None else eos_token_to_append
        pad_token_id = int(pad_token_id)
        
        num_groups = len(source_batch)
        if responses.size(0) != num_groups * n:
            return rollout_batch

        skip_special_tokens = self.config.worker.reward.skip_special_tokens
        all_samples_info = {}
        modified_sample_indices = set()
        
        # Maps for logging
        sample_to_group_idx = {}
        sample_to_original_text = {}
        sample_to_group_offset = {}
        group_idx_to_image_info = {}
        group_idx_to_target_score = {}
        
        stats = {
            "groups": 0,
            "parsed_groups": 0,
            "parsed_responses": 0,
            "skipped_invalid_score_groups": 0,
            "skipped_invalid_score_responses": 0,
            "skipped_format_groups": 0,
            "skipped_answer_groups": 0,
            "skipped_eos_groups": 0,
            "skipped_overlong_rewrites": 0,
            "length_safe_final_truncations": 0,
            "final_hit_max_unmodified": 0,
            "final_hit_max_modified": 0,
            "final_hit_max_pcpr_trajectory_resample": 0,
            "final_hit_max_pcpr_score_rewrite": 0,
            "skipped_label_groups": 0,
            "pcpr_enabled": 0,
            "pcpr_candidate_bad_groups": 0,
            "pcpr_candidate_low_range_groups": 0,
            "pcpr_candidate_near_groups": 0,
            "pcpr_bad_groups_selected": 0,
            "pcpr_bad_groups_capped": 0,
            "pcpr_low_range_groups_selected": 0,
            "pcpr_low_range_groups_capped": 0,
            "pcpr_trajectory_samples_selected": 0,
            "pcpr_bad_trajectory_samples_selected": 0,
            "pcpr_low_range_trajectory_samples_selected": 0,
            "pcpr_trajectory_resampled": 0,
            "pcpr_bad_trajectory_resampled": 0,
            "pcpr_low_range_trajectory_resampled": 0,
            "pcpr_near_score_rewrite_groups": 0,
            "pcpr_near_score_rewrite_responses": 0,
            "pcpr_modified_responses": 0,
            "pcpr_accepted_modified_responses": 0,
            "pcpr_local_records_written": 0,
            "pcpr_wandb_records_logged": 0,
            "resample_missing_prompt": 0,
            "resample_invalid_format": 0,
            "resample_invalid_after_fit": 0,
            "resample_not_improved": 0,
            "resample_overlong": 0,
            "resample_valid_candidates": 0,
            "resample_unresolved_candidates": 0,
            "trajectory_resampled": 0,
            "resample_generate_time_s": 0.0,
            "resample_total_time_s": 0.0,
            "policy_logprob_scored": 0,
            "policy_logprob_skipped": 0,
            "policy_logprob_failed": 0,
            "policy_logprob_rejected": 0,
            "policy_logprob_time_s": 0.0,
        }
        
        pcpr_enabled = self._pcpr_is_enabled()
        pcpr_start_step = int(getattr(self.config.trainer, "pcpr_start_step", 0))
        pcpr_runtime_enabled = pcpr_enabled and self.global_step >= pcpr_start_step
        stats["pcpr_enabled"] = int(pcpr_enabled)
        pcpr_bad_group_error_threshold = float(
            getattr(self.config.trainer, "pcpr_bad_group_error_threshold", 0.7)
        )
        pcpr_near_group_mae_threshold = float(
            getattr(self.config.trainer, "pcpr_near_group_mae_threshold", 0.3)
        )
        pcpr_low_range_group_score_range_threshold = float(
            getattr(self.config.trainer, "pcpr_low_range_group_score_range_threshold", 0.0)
        )
        pcpr_trajectory_resample_fraction = float(
            getattr(self.config.trainer, "pcpr_trajectory_resample_fraction", 0.25)
        )
        pcpr_max_resample_groups_per_step = int(
            getattr(self.config.trainer, "pcpr_max_resample_groups_per_step", 4)
        )
        pcpr_log_examples_limit = int(getattr(self.config.trainer, "pcpr_log_examples", 5))
        pcpr_resample_groups_selected = 0
        log_examples_limit = int(globals().get("_ANSWER_REWRITE_LOG_EXAMPLES", 5))
        debug_group_limit = int(globals().get("_ANSWER_REWRITE_DEBUG_GROUPS", 6))
        debug_response_limit = int(globals().get("_ANSWER_REWRITE_DEBUG_RESPONSES_PER_GROUP", 4))
        debug_text_chars = int(globals().get("_ANSWER_REWRITE_DEBUG_TEXT_CHARS", 180))
        score_rewrite_examples: list[str] = []
        debug_examples: list[str] = []
        pcpr_resample_items: list[dict[str, Any]] = []
        pending_pcpr_log_entries: dict[int, dict[str, Any]] = {}
        pcpr_modified_sample_indices: set[int] = set()
        pcpr_trajectory_resampled_sample_indices: set[int] = set()
        consistency_align_enabled = bool(getattr(self.config.trainer, "consistency_align_enabled", False))
        alignment_candidates: list[dict[str, Any]] = []
        
        for group_idx in range(num_groups):
            stats["groups"] += 1
            target_score = self._extract_answer_score(ground_truth[group_idx])
            if target_score is None:
                stats["skipped_label_groups"] += 1
                if len(debug_examples) < debug_group_limit:
                    debug_examples.append(
                        f"g={group_idx} label_parse_failed ground_truth={str(ground_truth[group_idx])[:debug_text_chars]!r}"
                    )
                for offset in range(n):
                    sample_idx = group_idx * n + offset
                    valid_response_len = int(response_mask[sample_idx].sum().item())
                    valid_response_ids = responses[sample_idx][:valid_response_len]
                    last_token_id = int(valid_response_ids[-1].item()) if len(valid_response_ids) > 0 else None
                    has_eos = last_token_id in eos_token_ids if last_token_id is not None else False
                    response_text = self.tokenizer.decode(
                        valid_response_ids,
                        skip_special_tokens=skip_special_tokens,
                    )
                    all_samples_info[sample_idx] = (response_text, has_eos)
                continue

            target_score = float(np.clip(target_score, _ANSWER_REWRITE_SCORE_MIN, _ANSWER_REWRITE_SCORE_MAX))
            group_idx_to_target_score[group_idx] = target_score
            
            # Fetch image info safely
            multi_modal_data = None
            sample_idx_for_image = group_idx * n
            if "multi_modal_data" in rollout_batch.non_tensor_batch:
                try:
                    multi_modal_data = rollout_batch.non_tensor_batch["multi_modal_data"][sample_idx_for_image]
                except Exception:
                    pass
            if multi_modal_data is None and "multi_modal_data" in source_batch.non_tensor_batch:
                try:
                    multi_modal_data = source_batch.non_tensor_batch["multi_modal_data"][group_idx]
                except Exception:
                    pass
                    
            images_info = "None"
            group_image = None
            if isinstance(multi_modal_data, dict) and "images" in multi_modal_data:
                images_info = str(multi_modal_data["images"])
                if len(multi_modal_data["images"]) > 0:
                    group_image = multi_modal_data["images"][0]
            group_idx_to_image_info[group_idx] = images_info

            group_parsed_items = []
            group_unparsed_items = []
            group_debug_rows = []
            group_has_format_skip = False
            group_has_missing_answer = False
            group_has_missing_eos = False
            group_has_invalid_score = False
            
            for offset in range(n):
                sample_idx = group_idx * n + offset
                sample_to_group_idx[sample_idx] = group_idx
                
                valid_response_len = int(response_mask[sample_idx].sum().item())
                if valid_response_len <= 0:
                    group_has_format_skip = True
                    all_samples_info[sample_idx] = ("", False)
                    group_unparsed_items.append(
                        {
                            "sample_idx": sample_idx,
                            "has_eos": False,
                            "response_text": "",
                            "reason": "empty_response",
                        }
                    )
                    if len(group_debug_rows) < debug_response_limit:
                        group_debug_rows.append(f"#{offset + 1}:empty")
                    continue
                
                valid_response_ids = responses[sample_idx][:valid_response_len]
                last_token_id = int(valid_response_ids[-1].item()) if len(valid_response_ids) > 0 else None
                has_eos = last_token_id in eos_token_ids if last_token_id is not None else False
                response_text = self.tokenizer.decode(
                    valid_response_ids,
                    skip_special_tokens=skip_special_tokens,
                )
                sample_to_original_text[sample_idx] = response_text
                all_samples_info[sample_idx] = (response_text, has_eos)
                if not has_eos:
                    group_has_missing_eos = True
                 
                think_match = re.search(r"<think>(.*?)</think>", response_text, re.DOTALL)
                answer_matches = list(
                    re.finditer(
                        r"<answer>\s*(?:\\boxed\{)?([+-]?(?:\d+(?:\.\d*)?|\.\d+))\}?\s*</answer>",
                        response_text,
                        re.DOTALL,
                    )
                )
                answer_match = answer_matches[-1] if answer_matches else None

                if answer_match is None:
                    group_has_missing_answer = True
                    group_unparsed_items.append(
                        {
                            "sample_idx": sample_idx,
                            "has_eos": has_eos,
                            "response_text": response_text,
                            "reason": "missing_answer",
                        }
                    )
                    if len(group_debug_rows) < debug_response_limit:
                        tail = response_text[-debug_text_chars:].replace("\n", "\\n")
                        group_debug_rows.append(
                            f"#{offset + 1}:no_answer eos={has_eos} len={valid_response_len} tail={tail!r}"
                        )
                    continue

                try:
                    pred_score = float(answer_match.group(1).strip())
                except ValueError:
                    group_has_missing_answer = True
                    group_unparsed_items.append(
                        {
                            "sample_idx": sample_idx,
                            "has_eos": has_eos,
                            "response_text": response_text,
                            "reason": "bad_score",
                        }
                    )
                    if len(group_debug_rows) < debug_response_limit:
                        group_debug_rows.append(
                            f"#{offset + 1}:bad_score raw={answer_match.group(1).strip()!r} eos={has_eos}"
                        )
                    continue

                if not (
                    globals().get("_ANSWER_REWRITE_SCORE_MIN", 0.0)
                    <= pred_score
                    <= globals().get("_ANSWER_REWRITE_SCORE_MAX", 5.0)
                ):
                    group_has_invalid_score = True
                    stats["skipped_invalid_score_responses"] += 1
                    group_unparsed_items.append(
                        {
                            "sample_idx": sample_idx,
                            "has_eos": has_eos,
                            "response_text": response_text,
                            "reason": "invalid_score",
                        }
                    )
                    if len(group_debug_rows) < debug_response_limit:
                        group_debug_rows.append(
                            f"#{offset + 1}:invalid_score pred={pred_score:.4f} eos={has_eos} len={valid_response_len}"
                        )
                    continue

                answer_prefix = response_text[: answer_match.start()].rstrip()
                has_think = think_match is not None
                score_span = answer_match.span(1)
                group_parsed_items.append(
                    (sample_idx, answer_prefix, pred_score, has_eos, response_text, has_think, score_span)
                )
                if len(group_debug_rows) < debug_response_limit:
                    group_debug_rows.append(
                        f"#{offset + 1}:parsed pred={pred_score:.3f} err={abs(pred_score - target_score):.3f} "
                        f"eos={has_eos} len={valid_response_len}"
                    )
            
            if group_has_missing_answer:
                stats["skipped_answer_groups"] += 1
            if group_has_missing_eos:
                stats["skipped_eos_groups"] += 1
            if group_has_invalid_score:
                stats["skipped_invalid_score_groups"] += 1

            if len(group_parsed_items) == 0:
                stats["skipped_format_groups"] += 1
                if len(debug_examples) < debug_group_limit:
                    debug_examples.append(
                        f"g={group_idx} target={target_score:.3f} parsed=0 "
                        f"missing_answer={group_has_missing_answer} missing_eos={group_has_missing_eos} "
                        + " | ".join(group_debug_rows)
                    )
                continue

            if len(group_parsed_items) > 0:
                stats["parsed_groups"] += 1
                stats["parsed_responses"] += len(group_parsed_items)
                if consistency_align_enabled:
                    for sample_idx, *_ in group_parsed_items:
                        alignment_candidates.append(
                            {
                                "sample_idx": int(sample_idx),
                                "group_idx": int(group_idx),
                                "target_score": target_score,
                            }
                        )
            errors = [abs(pred_score - target_score) for _, _, pred_score, _, _, _, _ in group_parsed_items]
            group_mae = float(np.mean(errors)) if errors else float("inf")

            if len(debug_examples) < debug_group_limit:
                error_text = ",".join(f"{e:.3f}" for e in errors[:debug_response_limit])
                debug_examples.append(
                    f"g={group_idx} target={target_score:.3f} parsed={len(group_parsed_items)}/{n} "
                    f"errors=[{error_text}] pcpr_runtime={pcpr_runtime_enabled} "
                    f"missing_answer={group_has_missing_answer} missing_eos={group_has_missing_eos} "
                    + " | ".join(group_debug_rows)
                )
             
            if pcpr_runtime_enabled and len(group_parsed_items) > 0:
                modify_count = self._pcpr_modify_count(n, len(group_parsed_items))
                trajectory_modify_count = self._pcpr_modify_count(
                    n, len(group_parsed_items), fraction=pcpr_trajectory_resample_fraction
                )
                all_far_by_pcpr = all(
                    error > pcpr_bad_group_error_threshold for error in errors
                )
                near_group_by_pcpr = group_mae < pcpr_near_group_mae_threshold
                score_range = max(item[2] for item in group_parsed_items) - min(
                    item[2] for item in group_parsed_items
                )
                closest_error = min(errors)
                low_range_group_by_pcpr = (
                    pcpr_low_range_group_score_range_threshold > 0.0
                    and score_range < pcpr_low_range_group_score_range_threshold
                    and closest_error > pcpr_near_group_mae_threshold
                )

                trajectory_resample_reason = None
                if all_far_by_pcpr and trajectory_modify_count > 0:
                    trajectory_resample_reason = "bad_group"
                elif low_range_group_by_pcpr and trajectory_modify_count > 0:
                    trajectory_resample_reason = "low_range_group"

                if trajectory_resample_reason is not None and trajectory_modify_count > 0:
                    if trajectory_resample_reason == "bad_group":
                        stats["pcpr_candidate_bad_groups"] += 1
                    else:
                        stats["pcpr_candidate_low_range_groups"] += 1
                    if (
                        pcpr_max_resample_groups_per_step >= 0
                        and pcpr_resample_groups_selected >= pcpr_max_resample_groups_per_step
                    ):
                        if trajectory_resample_reason == "bad_group":
                            stats["pcpr_bad_groups_capped"] += 1
                        else:
                            stats["pcpr_low_range_groups_capped"] += 1
                    else:
                        pcpr_resample_groups_selected += 1
                        if trajectory_resample_reason == "bad_group":
                            stats["pcpr_bad_groups_selected"] += 1
                        else:
                            stats["pcpr_low_range_groups_selected"] += 1
                        selected_items = sorted(
                            [(item, abs(item[2] - target_score)) for item in group_parsed_items],
                            key=lambda x: x[1],
                            reverse=trajectory_resample_reason == "bad_group",
                        )[:trajectory_modify_count]
                        stats["pcpr_trajectory_samples_selected"] += len(selected_items)
                        if trajectory_resample_reason == "bad_group":
                            stats["pcpr_bad_trajectory_samples_selected"] += len(selected_items)
                        else:
                            stats["pcpr_low_range_trajectory_samples_selected"] += len(selected_items)
                        for group_modify_rank, (item, error) in enumerate(selected_items, start=1):
                            sample_idx, answer_prefix, pred_score, has_eos, response_text, has_think, score_span = item
                            pcpr_resample_items.append(
                                {
                                    "sample_idx": sample_idx,
                                    "group_idx": group_idx,
                                    "group_offset": sample_idx - group_idx * n + 1,
                                    "group_modify_rank": group_modify_rank,
                                    "answer_prefix": answer_prefix,
                                    "pred_score": pred_score,
                                    "label_score": target_score,
                                    "target_score": target_score,
                                    "has_eos": has_eos,
                                    "original_response_text": response_text,
                                    "error": error,
                                    "resample_reason": trajectory_resample_reason,
                                    "image": group_image,
                                    "has_think": has_think,
                                }
                            )
                            sample_to_group_offset[sample_idx] = sample_idx - group_idx * n + 1

                elif near_group_by_pcpr and modify_count > 0:
                    stats["pcpr_candidate_near_groups"] += 1
                    stats["pcpr_near_score_rewrite_groups"] += 1
                    group_items_with_errors = [(item, abs(item[2] - target_score)) for item in group_parsed_items]
                    eligible_items = [
                        entry
                        for entry in group_items_with_errors
                        if entry[1] < pcpr_near_group_mae_threshold
                    ]
                    if not eligible_items:
                        if len(score_rewrite_examples) < log_examples_limit:
                            score_rewrite_examples.append(
                                f"pcpr g={group_idx}, target={target_score:.2f}, near_group_no_eligible_samples, "
                                f"group_mae={group_mae:.4f}, threshold={pcpr_near_group_mae_threshold:.4f}"
                            )
                        continue

                    selected_items = sorted(
                        eligible_items,
                        key=lambda x: (x[1], x[0][0]),
                    )[: min(modify_count, len(eligible_items))]
                    require_improvement = bool(getattr(self.config.trainer, "pcpr_require_score_improvement", True))
                    order_attempts = max(
                        1,
                        int(getattr(self.config.trainer, "pcpr_score_rewrite_order_attempts", 64)),
                    )
                    rewrite_plan = None
                    last_sample_status = ""
                    group_before_scores = [float(item[2]) for item in group_parsed_items]
                    selected_before_scores = [float(item[0][2]) for item in selected_items]
                    for _ in range(order_attempts):
                        candidate_plan = []
                        candidate_scores_by_sample = {}
                        failed = False
                        for rewrite_rank, (item, error) in enumerate(selected_items, start=1):
                            sample_idx, answer_prefix, pred_score, has_eos, response_text, has_think, score_span = item
                            if rewrite_rank == 1:
                                new_score_text = self._format_two_decimal_score(target_score)
                                new_score = float(new_score_text)
                                sample_status = "closest_set_to_label"
                            else:
                                new_score, sample_status = self._pcpr_sample_near_label_score(
                                    target_score,
                                    original_error=error,
                                    require_improvement=require_improvement,
                                )
                                last_sample_status = sample_status
                                if new_score is None:
                                    failed = True
                                    break

                                new_score_text = self._format_two_decimal_score(new_score)
                                new_score = float(new_score_text)

                            last_sample_status = sample_status
                            candidate_plan.append(
                                (
                                    rewrite_rank,
                                    item,
                                    error,
                                    new_score,
                                    new_score_text,
                                    sample_status,
                                )
                            )
                            candidate_scores_by_sample[sample_idx] = new_score

                        if failed:
                            continue
                        group_after_scores = [
                            candidate_scores_by_sample.get(item[0], float(item[2])) for item in group_parsed_items
                        ]
                        if self._pcpr_preserves_score_order(group_before_scores, group_after_scores):
                            rewrite_plan = candidate_plan
                            break

                    if rewrite_plan is None:
                        stats["resample_not_improved"] += len(selected_items)
                        if len(score_rewrite_examples) < log_examples_limit:
                            score_rewrite_examples.append(
                                f"pcpr g={group_idx}, target={target_score:.2f}, score_rewrite_skipped_order, "
                                f"attempts={order_attempts}, selected_before={','.join(f'{s:.2f}' for s in selected_before_scores)}, "
                                f"last_status={last_sample_status}"
                            )
                        continue

                    for rewrite_rank, item, error, new_score, new_score_text, sample_status in rewrite_plan:
                        sample_idx, answer_prefix, pred_score, has_eos, response_text, has_think, score_span = item
                        score_start, score_end = score_span
                        rewritten_text = response_text[:score_start] + new_score_text + response_text[score_end:]
                        error_after = abs(new_score - target_score)
                        all_samples_info[sample_idx] = (rewritten_text, has_eos)
                        modified_sample_indices.add(sample_idx)
                        pcpr_modified_sample_indices.add(sample_idx)
                        stats["pcpr_near_score_rewrite_responses"] += 1
                        stats["pcpr_modified_responses"] += 1
                        original_prompt, _score_prompt, prompt_record_status = self._pcpr_prompt_texts(
                            original_gen_batch,
                            group_idx,
                            None,
                        )
                        image_name = self._pcpr_image_name(group_image)

                        pending_pcpr_log_entries[sample_idx] = {
                            "global_step": self.global_step,
                            "mode": "pcpr_score_rewrite",
                            "group_idx": group_idx,
                            "sample_idx": sample_idx,
                            "group_offset": sample_idx - group_idx * n + 1,
                            "group_modify_rank": rewrite_rank,
                            "image_info": group_idx_to_image_info[group_idx],
                            "image_name": image_name,
                            "ground_truth_score": target_score,
                            "pred_score_before": pred_score,
                            "score_after": new_score,
                            "error_before": error,
                            "error_after": error_after,
                            "anchor_score": new_score,
                            "policy_avg_logprob": None,
                            "elapsed_s": 0.0,
                            "status": (
                                f"pcpr_near_group_score_rewrite; group_mae={group_mae:.4f}; "
                                f"threshold={pcpr_near_group_mae_threshold:.4f}; rank={rewrite_rank}/{modify_count}; "
                                f"{sample_status}"
                            ),
                            "prompt_status": prompt_record_status,
                            "original_prompt": original_prompt,
                            "score_conditioned_prompt": "",
                            "original_output": response_text,
                            "modified_output": rewritten_text,
                        }

                        if len(score_rewrite_examples) < log_examples_limit:
                            score_rewrite_examples.append(
                                f"pcpr g={group_idx}, target={target_score:.2f}, "
                                f"{pred_score:.2f}->{new_score_text}, error={error:.3f}->{error_after:.3f}, "
                                f"group_mae={group_mae:.3f}"
                            )

        if pcpr_resample_items:
            pcpr_resampled = self._process_pcpr_resample_items(
                resample_items=pcpr_resample_items,
                original_gen_batch=original_gen_batch,
                rollout_batch=rollout_batch,
                max_response_len=max_response_len,
                eos_token_id=eos_token_id,
                eos_token_ids=eos_token_ids,
                eos_token_to_append=eos_token_to_append,
                pad_token_id=pad_token_id,
                stats=stats,
            )
            for sample_idx, item in pcpr_resampled.items():
                pcpr_text = item["response_text"]
                has_eos = bool(item.get("has_eos", True))
                all_samples_info[sample_idx] = (pcpr_text, has_eos)
                modified_sample_indices.add(sample_idx)
                pcpr_modified_sample_indices.add(sample_idx)
                pcpr_trajectory_resampled_sample_indices.add(sample_idx)
                stats["pcpr_trajectory_resampled"] += 1
                if item.get("resample_reason") == "bad_group":
                    stats["pcpr_bad_trajectory_resampled"] += 1
                elif item.get("resample_reason") == "low_range_group":
                    stats["pcpr_low_range_trajectory_resampled"] += 1
                stats["pcpr_modified_responses"] += 1

                g_idx = int(item["group_idx"])
                print(
                    f"\n>>> [PCPR] Step {self.global_step} | Group {g_idx} | "
                    f"Sample {sample_idx} resampled",
                    flush=True,
                )
                print(
                    f"    Label: {float(item['label_score']):.4f} | "
                    f"Pred before: {float(item['pred_score']):.4f} | "
                    f"Score after: {float(item['score_after']):.4f} | "
                    f"Policy avg logprob: {item.get('policy_avg_logprob')}",
                    flush=True,
                )
                print(f"    PCPR Output:\n{pcpr_text}\n", flush=True)
                original_prompt, score_conditioned_prompt, prompt_record_status = self._pcpr_prompt_texts(
                    original_gen_batch,
                    g_idx,
                    float(item["anchor_score"]),
                )
                image_name = self._pcpr_image_name(item.get("image"))
                prompt_status = item.get("prompt_status", "")
                if prompt_record_status and prompt_record_status not in str(prompt_status):
                    prompt_status = f"{prompt_status}; record_prompt={prompt_record_status}" if prompt_status else prompt_record_status

                pending_pcpr_log_entries[sample_idx] = {
                    "global_step": self.global_step,
                    "mode": "pcpr_trajectory_resample",
                    "group_idx": g_idx,
                    "sample_idx": sample_idx,
                    "group_offset": int(item.get("group_offset", sample_idx - g_idx * n + 1)),
                    "group_modify_rank": int(item.get("group_modify_rank", -1)),
                    "resample_reason": item.get("resample_reason", ""),
                    "image_info": group_idx_to_image_info[g_idx],
                    "image_name": image_name,
                    "ground_truth_score": float(item["label_score"]),
                    "pred_score_before": float(item["pred_score"]),
                    "score_after": float(item["score_after"]),
                    "error_before": float(item["error_before"]),
                    "error_after": float(item["error_after"]),
                    "anchor_score": float(item["anchor_score"]),
                    "policy_avg_logprob": item.get("policy_avg_logprob"),
                    "policy_sum_logprob": item.get("policy_sum_logprob"),
                    "policy_token_count": item.get("policy_token_count"),
                    "policy_status": item.get("policy_status", ""),
                    "elapsed_s": float(stats.get("resample_total_time_s", 0.0)),
                    "status": item.get("status", ""),
                    "prompt_status": prompt_status,
                    "original_prompt": original_prompt,
                    "score_conditioned_prompt": score_conditioned_prompt,
                    "original_output": sample_to_original_text.get(sample_idx, item.get("original_response_text", "")),
                    "modified_output": pcpr_text,
                    "skip_importance_ratio": True,
                }

        all_new_response_ids = []
        batch_size = responses.size(0)
        accepted_modified_sample_indices = set()
        
        for sample_idx in range(batch_size):
            if sample_idx not in modified_sample_indices:
                original_valid_len = int(response_mask[sample_idx].sum().item())
                if original_valid_len >= max_response_len:
                    stats["final_hit_max_unmodified"] += 1
                all_new_response_ids.append(responses[sample_idx].detach().cpu().tolist())
                continue

            response_text, has_eos = all_samples_info[sample_idx]
            response_text, final_was_truncated, final_safe_len = self._fit_response_text_under_safe_length(
                response_text=response_text,
                max_response_len=max_response_len,
                eos_token_ids=eos_token_ids,
            )
            if final_was_truncated:
                stats["length_safe_final_truncations"] += 1
            new_ids = self.tokenizer.encode(response_text, add_special_tokens=False)
            if len(new_ids) == 0 or int(new_ids[-1]) not in eos_token_ids:
                new_ids.append(eos_token_to_append)
            if len(new_ids) > max_response_len:
                stats["skipped_overlong_rewrites"] += 1
                all_new_response_ids.append(responses[sample_idx].detach().cpu().tolist())
                continue
            if len(new_ids) >= max_response_len:
                stats["final_hit_max_modified"] += 1
                if sample_idx in pcpr_trajectory_resampled_sample_indices:
                    stats["final_hit_max_pcpr_trajectory_resample"] += 1
                else:
                    stats["final_hit_max_pcpr_score_rewrite"] += 1
            all_new_response_ids.append(new_ids)
            accepted_modified_sample_indices.add(sample_idx)

        accepted_pcpr_modified_sample_indices = accepted_modified_sample_indices & pcpr_modified_sample_indices
        accepted_pcpr_trajectory_resampled_sample_indices = (
            accepted_modified_sample_indices & pcpr_trajectory_resampled_sample_indices
        )
        stats["pcpr_accepted_modified_responses"] = len(accepted_pcpr_modified_sample_indices)

        accepted_modified_responses = len(accepted_modified_sample_indices)
        if not hasattr(self, "_pcpr_cumulative_modified_responses"):
            self._pcpr_cumulative_modified_responses = 0
        self._pcpr_cumulative_modified_responses += len(accepted_pcpr_modified_sample_indices)
        cumulative_counts = {
            "cumulative_pcpr_modified_responses": int(self._pcpr_cumulative_modified_responses),
        }

        pcpr_wandb_logged = 0
        for sample_idx, log_entry in pending_pcpr_log_entries.items():
            if sample_idx not in accepted_pcpr_modified_sample_indices:
                continue
            final_text, _has_eos = all_samples_info.get(sample_idx, ("", False))
            log_entry["modified_output"] = final_text
            log_entry.update(
                {
                    "step_accepted_pcpr_modified_responses": len(accepted_pcpr_modified_sample_indices),
                    **cumulative_counts,
                }
            )
            self._save_pcpr_record_immediately(log_entry, n)
            stats["pcpr_local_records_written"] += 1
            if bool(getattr(self.config.trainer, "pcpr_log_records_to_wandb", False)) and pcpr_wandb_logged < pcpr_log_examples_limit:
                try:
                    log_pcpr_record_to_wandb(log_entry, step=self.global_step)
                    pcpr_wandb_logged += 1
                    stats["pcpr_wandb_records_logged"] += 1
                except Exception as e:
                    print(f"[PCPR][wandb] failed to log record: {type(e).__name__}: {e}", flush=True)

        for key, value in stats.items():
            pcpr_metric_names = (
                "pcpr_",
                "resample_",
                "policy_logprob_",
                "trajectory_resampled",
            )
            if key.startswith(pcpr_metric_names) or key == "trajectory_resampled":
                pcpr_metric_key = f"rollout/pcpr/{key}"
                metrics[pcpr_metric_key] = metrics.get(pcpr_metric_key, 0) + value

        parsed_groups_metric_key = "rollout/pcpr/parsed_groups"
        metrics[parsed_groups_metric_key] = metrics.get(parsed_groups_metric_key, 0) + stats["parsed_groups"]
        parsed_groups = max(1, int(metrics[parsed_groups_metric_key]))
        metrics["rollout/pcpr/bad_group_trajectory_resample_frequency"] = (
            float(metrics["rollout/pcpr/pcpr_bad_groups_selected"]) / parsed_groups
        )
        metrics["rollout/pcpr/low_range_group_trajectory_resample_frequency"] = (
            float(metrics["rollout/pcpr/pcpr_low_range_groups_selected"]) / parsed_groups
        )
        # Clear W&B aliases for the two mutually exclusive trajectory-resample causes.
        # Keep the existing aggregate and pcpr_* keys for dashboard compatibility.
        metrics["rollout/pcpr/trajectory_resampled_bad_group"] = stats[
            "pcpr_bad_trajectory_resampled"
        ]
        metrics["rollout/pcpr/trajectory_resampled_low_range_group"] = stats[
            "pcpr_low_range_trajectory_resampled"
        ]
        reason_resample_total = (
            stats["pcpr_bad_trajectory_resampled"]
            + stats["pcpr_low_range_trajectory_resampled"]
        )
        if reason_resample_total != stats["pcpr_trajectory_resampled"]:
            raise RuntimeError(
                "PCPR trajectory-resample reason counts do not match the aggregate: "
                f"bad_group={stats['pcpr_bad_trajectory_resampled']}, "
                f"low_range_group={stats['pcpr_low_range_trajectory_resampled']}, "
                f"total={stats['pcpr_trajectory_resampled']}"
            )

        print(
            "[PCPR] "
            f"step={self.global_step}, groups={stats['groups']}, "
            f"parsed_groups={stats['parsed_groups']}, parsed_responses={stats['parsed_responses']}, "
            f"pcpr_enabled={stats['pcpr_enabled']}, "
            f"pcpr_runtime={int(pcpr_runtime_enabled)}, "
            f"pcpr_bad_groups={stats['pcpr_bad_groups_selected']}/{stats['pcpr_candidate_bad_groups']}, "
            f"pcpr_low_range_groups="
            f"{stats['pcpr_low_range_groups_selected']}/{stats['pcpr_candidate_low_range_groups']}, "
            f"pcpr_near_groups={stats['pcpr_near_score_rewrite_groups']}/{stats['pcpr_candidate_near_groups']}, "
            f"pcpr_selected={stats['pcpr_trajectory_samples_selected']}, "
            f"pcpr_resampled={stats['pcpr_trajectory_resampled']}, "
            f"pcpr_resampled_bad_group={stats['pcpr_bad_trajectory_resampled']}, "
            f"pcpr_resampled_low_range_group={stats['pcpr_low_range_trajectory_resampled']}, "
            f"pcpr_score_rewrites={stats['pcpr_near_score_rewrite_responses']}, "
            f"pcpr_accepted={stats['pcpr_accepted_modified_responses']}, "
            f"pcpr_generate_time={stats['resample_generate_time_s']:.2f}s, "
            f"pcpr_logprob_time={stats['policy_logprob_time_s']:.2f}s, "
            f"skipped_invalid_score_groups={stats['skipped_invalid_score_groups']}, "
            f"skipped_invalid_score_responses={stats['skipped_invalid_score_responses']}, "
            f"skipped_format={stats['skipped_format_groups']}, skipped_answer={stats['skipped_answer_groups']}, "
            f"skipped_eos={stats['skipped_eos_groups']}, "
            f"skipped_overlong_rewrites={stats['skipped_overlong_rewrites']}, "
            f"length_safe_final_truncations={stats['length_safe_final_truncations']}, "
            f"final_hit_max_unmodified={stats['final_hit_max_unmodified']}, "
            f"final_hit_max_modified={stats['final_hit_max_modified']}, "
            f"final_hit_max_pcpr_trajectory_resample={stats['final_hit_max_pcpr_trajectory_resample']}, "
            f"final_hit_max_pcpr_score_rewrite={stats['final_hit_max_pcpr_score_rewrite']}, "
            f"skipped_label={stats['skipped_label_groups']} "
            f"accepted_modified_responses={accepted_modified_responses}, "
            f"cumulative_pcpr_modified_responses={cumulative_counts['cumulative_pcpr_modified_responses']} "
            f"(pcpr_start_step={pcpr_start_step}, response_len={max_response_len})"
        )
        if score_rewrite_examples:
            print("[PCPR][score_rewrite] examples: " + " | ".join(score_rewrite_examples))
        if debug_examples:
            print("[PCPR][debug] " + " || ".join(debug_examples), flush=True)
             
        new_responses = torch.full(
            (batch_size, max_response_len),
            pad_token_id,
            dtype=responses.dtype,
            device=responses.device
        )
        for i, ids in enumerate(all_new_response_ids):
            new_responses[i, :len(ids)] = torch.tensor(ids, dtype=responses.dtype, device=responses.device)
            
        from verl.utils import torch_functional as VF
        new_response_mask = VF.get_response_mask(
            response_ids=new_responses,
            eos_token_id=eos_token_id,
            dtype=response_mask.dtype
        )
        
        new_input_ids = torch.cat([prompts, new_responses], dim=-1)
        
        prompt_len = prompts.size(1)
        new_attention_mask = torch.cat([attention_mask[:, :prompt_len], new_response_mask], dim=-1)
        
        original_position_ids = rollout_batch.batch["position_ids"]
        prompt_position_ids = original_position_ids[..., :prompt_len]
        
        delta_position_id = torch.arange(1, max_response_len + 1, device=original_position_ids.device)
        delta_position_id = delta_position_id.view(1, -1).expand(batch_size, -1)
        if original_position_ids.ndim == 3:
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, original_position_ids.size(1), -1)
            
        response_position_ids = original_position_ids[..., prompt_len - 1 : prompt_len] + delta_position_id
        new_position_ids = torch.cat([prompt_position_ids, response_position_ids], dim=-1)
        
        rollout_batch.batch["responses"] = new_responses
        rollout_batch.batch["response_mask"] = new_response_mask
        rollout_batch.batch["input_ids"] = new_input_ids
        rollout_batch.batch["attention_mask"] = new_attention_mask
        rollout_batch.batch["position_ids"] = new_position_ids
        pcpr_skip_importance_ratio_mask = torch.zeros_like(new_response_mask, dtype=torch.bool)
        if accepted_pcpr_trajectory_resampled_sample_indices:
            skip_indices = torch.tensor(
                sorted(accepted_pcpr_trajectory_resampled_sample_indices),
                device=pcpr_skip_importance_ratio_mask.device,
                dtype=torch.long,
            )
            pcpr_skip_importance_ratio_mask[skip_indices] = True
        rollout_batch.batch["pcpr_skip_importance_ratio_mask"] = pcpr_skip_importance_ratio_mask

        # Consistency alignment is intentionally independent of PCPR runtime.
        # The candidates above come from valid original rollout responses, so
        # pcpr_start_step only delays PCPR edits/resampling, not PRCD/QCRD loss.
        rollout_batch.meta_info["_alignment_candidates"] = alignment_candidates
        rollout_batch.meta_info["_pre_surgery_responses"] = _pre_pcpr_responses
        rollout_batch.meta_info["_pre_surgery_response_mask"] = _pre_pcpr_response_mask

        return rollout_batch

    def _make_batch_data(self, metrics: dict[str, Any]) -> DataProto:
        batch = None
        all_metrics = defaultdict(list)
        pre_surgery_reward_metrics_accum = defaultdict(list)
        num_try_make_batch = 0
        print("Start generating batch...")
        while True:
            num_try_make_batch += 1
            try:
                batch_dict = next(self.data_iterator)
            except StopIteration:
                self.data_iterator = iter(self.train_dataloader)
                batch_dict = next(self.data_iterator)

            meta_info = {
                "min_pixels": self.config.data.min_pixels,
                "max_pixels": self.config.data.max_pixels,
                "video_fps": self.config.data.video_fps,
            }
            new_batch: DataProto = DataProto.from_single_dict(batch_dict, meta_info=meta_info)
            new_batch.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
            )

            # pop those keys for generation
            gen_batch = new_batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
                meta_info_keys=["min_pixels", "max_pixels", "video_fps"],
            )

            # generate a batch
            self_distill_gen_batch = deepcopy(gen_batch)
            if bool(getattr(self, "_rollout_engine_released_in_make_batch", False)):
                self.actor_rollout_ref_wg.prepare_rollout_engine()
                self._rollout_engine_released_in_make_batch = False
            gen_batch_output = self.actor_rollout_ref_wg.generate_sequences(gen_batch)
            pre_surgery_gen_batch_output = deepcopy(gen_batch_output)
            for key, value in gen_batch_output.meta_info.items():
                if key.startswith("rollout/") and isinstance(value, (int, float)):
                    if key in metrics:
                        metrics[key] = 0.5 * (float(metrics[key]) + float(value))
                    else:
                        metrics[key] = float(value)
            gen_batch_output = self._rewrite_answer_scores_toward_ground_truth(
                gen_batch_output,
                source_batch=new_batch,
                metrics=metrics,
                original_gen_batch=self_distill_gen_batch,
            )

            # Build consistency alignment batches if alignment is enabled
            consistency_align_enabled = getattr(self.config.trainer, "consistency_align_enabled", False)
            alignment_candidates = gen_batch_output.meta_info.pop("_alignment_candidates", [])
            pre_surgery_responses = gen_batch_output.meta_info.pop("_pre_surgery_responses", None)
            pre_surgery_response_mask = gen_batch_output.meta_info.pop("_pre_surgery_response_mask", None)
            if (
                consistency_align_enabled
                and alignment_candidates
                and pre_surgery_responses is not None
                and pre_surgery_response_mask is not None
            ):
                orig_align_batch, hint_align_batch = self._build_consistency_alignment_batches(
                    alignment_candidates=alignment_candidates,
                    original_gen_batch=self_distill_gen_batch,
                    original_responses=pre_surgery_responses,
                    original_response_mask=pre_surgery_response_mask,
                    rollout_batch=gen_batch_output,
                )
                selected_align_tokens = self._count_consistency_alignment_tokens(orig_align_batch)
                if orig_align_batch is not None and hint_align_batch is not None and selected_align_tokens > 0:
                    orig_align_batch.meta_info["selected_align_tokens"] = selected_align_tokens
                    hint_align_batch.meta_info["selected_align_tokens"] = selected_align_tokens
                    self._pending_alignment_batches = (orig_align_batch, hint_align_batch)
                    self._maybe_log_alignment_generation_comparison(
                        alignment_candidates=alignment_candidates,
                        original_gen_batch=self_distill_gen_batch,
                        pre_surgery_responses=pre_surgery_responses,
                        pre_surgery_response_mask=pre_surgery_response_mask,
                    )
                else:
                    metrics["align/skipped_no_selected_tokens"] = metrics.get("align/skipped_no_selected_tokens", 0) + 1
                    metrics["align/selected_tokens_precheck"] = selected_align_tokens
                    self._pending_alignment_batches = (None, None)
            else:
                self._pending_alignment_batches = (None, None)

            if self.config.algorithm.adv_estimator == "remax":
                if bool(getattr(self, "_rollout_engine_released_in_make_batch", False)):
                    self.actor_rollout_ref_wg.prepare_rollout_engine()
                    self._rollout_engine_released_in_make_batch = False
                gen_baseline_batch = deepcopy(gen_batch)
                gen_baseline_batch.meta_info["temperature"] = 0
                gen_baseline_batch.meta_info["n"] = 1
                gen_baseline_output = self.actor_rollout_ref_wg.generate_sequences(gen_baseline_batch)

                new_batch = new_batch.union(gen_baseline_output)
                reward_baseline_tensor, _ = ray.get(self.reward_fn.compute_reward.remote(new_batch))
                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))
                new_batch.batch["reward_baselines"] = reward_baseline_tensor
                del gen_baseline_batch, gen_baseline_output

            # repeat to align with repeated responses in rollout
            pre_surgery_reward_batch = deepcopy(new_batch).repeat(
                repeat_times=self.config.worker.rollout.n,
                interleave=True,
            )
            pre_surgery_reward_batch = pre_surgery_reward_batch.union(pre_surgery_gen_batch_output)
            _pre_reward_tensor, pre_reward_metrics = ray.get(
                self.reward_fn.compute_reward.remote(pre_surgery_reward_batch)
            )
            for key, value in pre_reward_metrics.items():
                pre_surgery_reward_metrics_accum[key].extend(value)
            del pre_surgery_reward_batch, pre_surgery_gen_batch_output

            new_batch = new_batch.repeat(repeat_times=self.config.worker.rollout.n, interleave=True)
            new_batch = new_batch.union(gen_batch_output)

            # filter group
            if self.config.algorithm.online_filtering:
                reward_tensor, reward_metrics = ray.get(self.reward_fn.compute_reward.remote(new_batch))
                new_batch.batch["token_level_scores"] = reward_tensor
                for k, v in reward_metrics.items():
                    all_metrics[k].extend(v)

                filter_scores = reward_metrics[self.config.algorithm.filter_key]
                uids = new_batch.non_tensor_batch["uid"]
                uid2scores = defaultdict(list)
                for uid, score in zip(uids, filter_scores):
                    uid2scores[uid].append(score)

                uid2mean = {uid: np.mean(scores) for uid, scores in uid2scores.items()}
                kept_uids = [
                    uid
                    for uid, avg_score in uid2mean.items()
                    if avg_score > self.config.algorithm.filter_low and avg_score < self.config.algorithm.filter_high
                ]
                kept_sample_idxs = [idx for idx, uid in enumerate(uids) if uid in kept_uids]
                if len(kept_sample_idxs) == 0:
                    raise RuntimeError("No sample is kept after filtering. Please check your data.")

                new_batch = new_batch[kept_sample_idxs]

            batch = DataProto.concat([batch, new_batch]) if batch is not None else new_batch
            current_batch_size = len(batch) // self.config.worker.rollout.n
            rollout_batch_size = self.config.data.rollout_batch_size
            if current_batch_size < rollout_batch_size:
                print(f"{current_batch_size=} < {rollout_batch_size=}")
                max_try_make_batch = self.config.trainer.max_try_make_batch
                if max_try_make_batch <= 0 or num_try_make_batch < max_try_make_batch:
                    print(f"{num_try_make_batch=}. Continue generating...")
                else:
                    raise RuntimeError(
                        f"{num_try_make_batch=} >= {max_try_make_batch=}. Generated too many. Please check your data."
                    )
            else:
                print(f"{current_batch_size=} >= {rollout_batch_size=}. Finish generating.")
                metrics.update(
                    {
                        f"reward/pre_surgery/{key}": value
                        for key, value in reduce_metrics(pre_surgery_reward_metrics_accum).items()
                    }
                )
                if self.config.algorithm.online_filtering:
                    reduced_reward_metrics = reduce_metrics(all_metrics)
                    metrics.update({f"reward/{k}": v for k, v in reduced_reward_metrics.items()})
                    metrics.update({f"reward/post_surgery/{k}": v for k, v in reduced_reward_metrics.items()})

                return batch[: self.config.data.rollout_batch_size * self.config.worker.rollout.n]

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        self.logger = Tracker(loggers=self.config.trainer.logger, config=self.config.to_dict())
        self.global_step = 0
        main_tqdm = tqdm(range(self.training_steps), desc="Running step", position=0)
        val_metrics: Optional[dict[str, Any]] = None

        # load checkpoint before doing anything
        self._load_checkpoint()
        main_tqdm.update(self.global_step)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.val_before_train:
            val_metrics = self._validate()
            self.logger.log(data=val_metrics, step=self.global_step)
            if self.config.trainer.val_only:
                return

        self.data_iterator = iter(self.train_dataloader)
        while self.global_step < self.training_steps:
            self.global_step += 1

            metrics, timing_raw = {}, {}
            with timer("step", timing_raw):
                # make a batch of data
                with timer("gen", timing_raw):
                    self._rollout_engine_released_in_make_batch = False
                    self.actor_rollout_ref_wg.prepare_rollout_engine()
                    batch = self._make_batch_data(metrics=metrics)
                    if bool(getattr(self, "_rollout_engine_released_in_make_batch", False)):
                        self._rollout_engine_released_in_make_batch = False
                    else:
                        self.actor_rollout_ref_wg.release_rollout_engine()

                # balance the number of valid tokens on each dp rank.
                # NOTE: this breaks the order of data inside the batch.
                # Please take care when you implement group based adv computation such as GRPO and rloo
                self._balance_batch(batch, metrics=metrics)

                # compute global valid tokens
                batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                # compute reward
                if "token_level_scores" not in batch.batch:
                    with timer("reward", timing_raw):
                        reward_ref = self.reward_fn.compute_reward.remote(batch)

                # recompute old_log_probs
                with timer("old", timing_raw):
                    self._validate_token_ids_before_logprob(batch)
                    old_log_probs = self.actor_rollout_ref_wg.compute_log_probs(batch)
                    batch = batch.union(old_log_probs)

                # compute ref_log_probs
                if self.use_reference_policy:
                    with timer("ref", timing_raw):
                        ref_log_probs = self.actor_rollout_ref_wg.compute_ref_log_probs(batch)
                        batch = batch.union(ref_log_probs)

                # compute values
                if self.use_critic:
                    with timer("values", timing_raw):
                        values = self.critic_wg.compute_values(batch)
                        batch = batch.union(values)

                with timer("adv", timing_raw):
                    if "token_level_scores" not in batch.batch:
                        # get token level scores asynchronously
                        reward_tensor, reward_metrics = ray.get(reward_ref)
                        batch.batch["token_level_scores"] = reward_tensor
                        reduced_reward_metrics = reduce_metrics(reward_metrics)
                        metrics.update({f"reward/{k}": v for k, v in reduced_reward_metrics.items()})
                        metrics.update({f"reward/post_surgery/{k}": v for k, v in reduced_reward_metrics.items()})

                    # apply kl penalty if available
                    if not self.config.algorithm.use_kl_loss and self.use_reference_policy:
                        # apply kl penalty to reward
                        batch, kl_metrics = apply_kl_penalty(batch, self.kl_ctrl, self.config.algorithm.kl_penalty)
                        metrics.update(kl_metrics)
                    else:
                        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                    # compute advantages, executed on the driver process
                    batch = compute_advantage(
                        batch,
                        adv_estimator=self.config.algorithm.adv_estimator,
                        gamma=self.config.algorithm.gamma,
                        lam=self.config.algorithm.lam,
                    )

                # update critic
                if self.use_critic:
                    with timer("update_critic", timing_raw):
                        critic_output = self.critic_wg.update_critic(batch)

                    critic_metrics = reduce_metrics(critic_output.non_tensor_batch)
                    metrics.update(critic_metrics)

                # update actor
                if self.config.trainer.critic_warmup <= self.global_step:
                    consistency_align_enabled = getattr(self.config.trainer, "consistency_align_enabled", False)
                    orig_align_batch, hint_align_batch = getattr(self, "_pending_alignment_batches", (None, None))
                    has_consistency_alignment = (
                        consistency_align_enabled and orig_align_batch is not None and hint_align_batch is not None
                    )
                    batch.meta_info["do_actor_optimizer_step"] = False if has_consistency_alignment else True
                    with timer("update_actor", timing_raw):
                        actor_output = self.actor_rollout_ref_wg.update_actor(batch)

                    actor_metrics = reduce_metrics(actor_output.non_tensor_batch)
                    metrics.update(actor_metrics)

                    # Consistency alignment step (reasoning-score alignment via KL distillation)
                    if has_consistency_alignment:
                        with timer("consistency_align", timing_raw):
                            from ..protocol import pad_dataproto_to_divisor, unpad_dataproto

                            # Step 1: Compute teacher logprobs (score-conditioned prompt + original response, no grad)
                            align_divisor = self.actor_rollout_ref_wg.world_size * self.config.worker.actor.micro_batch_size_per_device_for_experience
                            hint_align_batch_padded, hint_pad_size = pad_dataproto_to_divisor(
                                hint_align_batch, align_divisor
                            )
                            hint_teacher_output = self.actor_rollout_ref_wg.compute_log_probs(hint_align_batch_padded)
                            hint_teacher_output = unpad_dataproto(hint_teacher_output, pad_size=hint_pad_size)
                            hint_teacher_logprobs = hint_teacher_output.batch["old_log_probs"]

                            # Step 2: Attach score-conditioned teacher logprobs to the original-prompt student batch
                            orig_align_batch.batch["align_ref_log_probs"] = hint_teacher_logprobs

                            # Step 3: Set alignment hyperparams in meta_info
                            align_coef = float(getattr(self.config.trainer, "consistency_align_coef", 0.1))
                            token_selection = str(getattr(self.config.trainer, "consistency_token_selection", "think_only"))
                            include_answer_tag = bool(
                                getattr(self.config.trainer, "consistency_think_only_include_answer_tag", False)
                            )
                            orig_align_batch.meta_info["align_coef"] = align_coef
                            orig_align_batch.meta_info["token_selection"] = token_selection
                            orig_align_batch.meta_info["include_answer_tag"] = include_answer_tag
                            orig_align_batch.meta_info["do_actor_optimizer_step"] = True

                            # Step 4: Forward original-prompt student + compute KL to teacher + backward + optim step
                            orig_align_batch_padded, align_pad_size = pad_dataproto_to_divisor(
                                orig_align_batch, align_divisor
                            )
                            align_output = self.actor_rollout_ref_wg.compute_alignment_update(orig_align_batch_padded)

                            align_metrics = reduce_metrics(align_output.non_tensor_batch)
                            metrics.update(align_metrics)
                            if "actor/pg_loss" in metrics and "actor/qcrd_loss_scaled_lambda" in metrics:
                                metrics["actor/total_loss_pg_plus_qcrd_scaled_lambda"] = (
                                    metrics["actor/pg_loss"] + metrics["actor/qcrd_loss_scaled_lambda"]
                                )
                            print(
                                f"[consistency_alignment] step={self.global_step} "
                                f"align_coef={align_coef} token_selection={token_selection} "
                                f"include_answer_tag={include_answer_tag} "
                                f"metrics={align_metrics}",
                                flush=True,
                            )
                        self._pending_alignment_batches = (None, None)

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.val_freq > 0
                    and self.global_step % self.config.trainer.val_freq == 0
                ):
                    with timer("validation", timing_raw):
                        val_metrics = self._validate()

                    metrics.update(val_metrics)

                if self.config.trainer.save_freq > 0 and self.global_step % self.config.trainer.save_freq == 0:
                    with timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()

            # collect metrics
            num_gpus = self.resource_pool_manager.get_num_gpus()
            metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
            metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
            metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, num_gpus=num_gpus))

            self.logger.log(data=metrics, step=self.global_step)
            main_tqdm.update()

        # perform validation after training
        if self.val_reward_fn is not None:
            if (
                val_metrics is None
                or self.config.trainer.val_freq <= 0
                or self.global_step % self.config.trainer.val_freq != 0
            ):
                val_metrics = self._validate()
                self.logger.log(data=val_metrics, step=self.global_step)

            print(f"Final validation metrics:\n{convert_dict_to_str(unflatten_dict(val_metrics))}")

        if self.config.trainer.save_freq <= 0 or self.global_step % self.config.trainer.save_freq != 0:
            self._save_checkpoint()
