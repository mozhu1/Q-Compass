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
PPO config
"""

import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Optional, Tuple

from ..utils.py_functional import get_abs_path
from ..workers.config import WorkerConfig


def recursive_post_init(dataclass_obj):
    if hasattr(dataclass_obj, "post_init"):
        dataclass_obj.post_init()

    for attr in fields(dataclass_obj):
        if is_dataclass(getattr(dataclass_obj, attr.name)):
            recursive_post_init(getattr(dataclass_obj, attr.name))


@dataclass
class DataConfig:
    train_files: str = ""
    val_files: str = ""
    prompt_key: str = "prompt"
    answer_key: str = "answer"
    image_key: str = "images"
    video_key: str = "videos"
    image_dir: Optional[str] = None
    video_fps: float = 2.0
    max_prompt_length: int = 512
    max_response_length: int = 512
    rollout_batch_size: int = 512
    mini_rollout_batch_size: Optional[int] = None
    val_batch_size: int = -1
    format_prompt: Optional[str] = None
    override_chat_template: Optional[str] = None
    shuffle: bool = True
    seed: int = 1
    min_pixels: Optional[int] = 262144
    max_pixels: Optional[int] = 4194304
    filter_overlong_prompts: bool = True
    filter_overlong_prompts_workers: int = 16
    dataloader_num_workers: int = 0
    """number of subprocesses used by each dataloader"""

    def post_init(self):
        self.image_dir = get_abs_path(self.image_dir, prompt="Image directory")
        self.format_prompt = get_abs_path(self.format_prompt, prompt="Format prompt file")
        self.override_chat_template = get_abs_path(self.override_chat_template, prompt="Chat template file")


@dataclass
class AlgorithmConfig:
    gamma: float = 1.0
    """discount factor for ppo gae advantage estimator"""
    lam: float = 1.0
    """lambda value for ppo gae advantage estimator"""
    adv_estimator: str = "grpo"
    """advantage estimator, support `gae`, `grpo`, `reinforce_plus_plus`, `remax`, `rloo`"""
    disable_kl: bool = False
    """disable reference model"""
    use_kl_loss: bool = False
    """use kl loss instead of kl in reward"""
    kl_penalty: str = "kl"
    """kl penalty type, support `kl`, `abs`, `mse`, `low_var_kl`, `full`"""
    kl_coef: float = 1e-3
    """kl coefficient"""
    kl_type: str = "fixed"
    """kl controller type, support `fixed`, `adaptive`"""
    kl_horizon: float = 10000.0
    """kl horizon for adaptive kl controller"""
    kl_target: float = 0.1
    """target kl for adaptive kl controller"""
    online_filtering: bool = False
    """use online filtering"""
    filter_key: str = "overall"
    """reward key for filtering samples"""
    filter_low: float = 0.01
    """filter out low reward samples if online filtering"""
    filter_high: float = 0.99
    """filter out high reward samples if online filtering"""


@dataclass
class TrainerConfig:
    total_epochs: int = 15
    """total epochs for training"""
    max_steps: Optional[int] = None
    """max steps for training, if specified, total_epochs is ignored"""
    project_name: str = "easy_r1"
    """project name for logger"""
    experiment_name: str = "demo"
    """experiment name for logger"""
    logger: Tuple[str] = ("console", "wandb")
    """logger type, support `console`, `mlflow`, `swanlab`, `tensorboard`, `wandb`"""
    nnodes: int = 1
    """number of nodes for training"""
    n_gpus_per_node: int = 8
    """number of gpus per node for training"""
    max_try_make_batch: int = 20
    """max number of generations for online filtering, -1 means no limit"""
    critic_warmup: int = 0
    """critic warmup steps"""
    val_freq: int = -1
    """validation frequency, -1 means no validation"""
    val_before_train: bool = True
    """validate before training"""
    val_only: bool = False
    """validate only, skip training"""
    val_generations_to_log: int = 0
    """number of generations to log for validation"""
    val_log_generations_to_wandb: bool = False
    """Upload validation generation samples to W&B tables; disabled by default to avoid media/artifact bloat"""
    save_freq: int = -1
    """save frequency, -1 means no saving"""
    save_limit: int = -1
    """max number of checkpoints to save, -1 means no limit"""
    save_model_only: bool = False
    """save model only, no optimizer state dict"""
    save_lora_only: bool = False
    """for PEFT training, save only the LoRA adapter (not resumable optimizer/RNG state)"""
    save_checkpoint_path: Optional[str] = None
    """save checkpoint path, if not specified, use `checkpoints/project_name/experiment_name`"""
    load_checkpoint_path: Optional[str] = None
    """load checkpoint path"""
    ray_timeline: Optional[str] = None
    """file to save ray timeline"""
    find_last_checkpoint: bool = True
    """automatically find the last checkpoint in the save checkpoint path to resume training"""
    consistency_align_enabled: bool = False
    """Enable reasoning-score consistency alignment via KL distillation"""
    consistency_align_coef: float = 0.1
    """Coefficient for consistency alignment loss"""
    consistency_token_selection: str = "think_only"
    """Token selection strategy: 'think_only', 'answer_only', 'full_trajectory'"""
    consistency_think_only_include_answer_score: bool = False
    """When token_selection is think_only, also include the numeric score inside <answer>...</answer>; default false keeps old behavior"""
    qcrd_log_generations_to_wandb: bool = False
    """Upload rich QCRD generation comparisons to W&B; disabled by default to avoid media/artifact bloat"""
    pcpr_enabled: bool = False
    """Enable PCPR group-level trajectory projection and score repair"""
    pcpr_start_step: int = 0
    """Start applying PCPR only when global_step is at least this value"""
    pcpr_bad_group_error_threshold: float = 0.7
    """Trigger trajectory resampling when every parsed sample in a group is farther than this from the label"""
    pcpr_anchor_std: float = 0.7
    """Stddev for sampling the score-condition anchor around the label during PCPR trajectory resampling"""
    pcpr_anchor_truncation_sigma: float = 1.0
    """Reject PCPR anchor samples farther than this many stddevs from the label"""
    pcpr_near_group_mae_threshold: float = 0.3
    """Trigger direct score repair when group mean absolute score error is below this value"""
    pcpr_low_range_group_score_range_threshold: float = 0.0
    """Trigger trajectory resampling below this group score range when every prediction remains outside the near-label threshold; 0 disables it"""
    pcpr_trajectory_resample_fraction: float = 0.25
    """Fraction of each bad or low-range group to trajectory-resample"""
    pcpr_score_rewrite_std: float = 0.3
    """Stddev for sampling near-label scores during direct PCPR score repair"""
    pcpr_score_rewrite_truncation_sigma: float = 1.0
    """Reject direct score-rewrite samples farther than this many stddevs from the label"""
    pcpr_score_rewrite_order_attempts: int = 64
    """Maximum attempts to sample direct score rewrites while preserving within-group score order"""
    pcpr_modify_fraction: float = 0.5
    """Fraction of each triggered GRPO group to modify; 0.5 means n/2 samples"""
    pcpr_max_resample_groups_per_step: int = 4
    """Maximum groups to trajectory-resample per step across bad and low-range triggers; -1 disables this cap"""
    pcpr_candidates_per_sample: int = 1
    """Number of score-conditioned candidate trajectories to generate per selected sample"""
    pcpr_max_resample_attempts: int = 1
    """Number of batched retry rounds for invalid PCPR trajectory candidates"""
    pcpr_require_score_improvement: bool = True
    """Require rewritten/resampled answer scores to move closer to the label"""
    pcpr_policy_logprob_filter: bool = True
    """Score valid PCPR candidates under the original prompt and choose the most policy-compatible one"""
    pcpr_release_rollout_for_logprob: bool = True
    """Temporarily offload the rollout engine before PCPR policy logprob scoring to avoid GPU memory spikes"""
    pcpr_min_policy_avg_logprob: Optional[float] = None
    """Optional minimum average original-prompt logprob for accepting a PCPR candidate"""
    pcpr_log_examples: int = 5
    """Maximum rich PCPR before/after examples to print/save locally per step"""
    pcpr_log_records_to_wandb: bool = False
    """Upload rich PCPR before/after record tables to W&B; disabled by default to avoid media/artifact bloat"""
    pcpr_local_log_dir: Optional[str] = None
    """Directory for real-time local PCPR JSONL/TXT records; defaults to save_checkpoint_path/pcpr_records"""


    def post_init(self):
        if self.save_checkpoint_path is None:
            self.save_checkpoint_path = os.path.join("checkpoints", self.project_name, self.experiment_name)

        self.save_checkpoint_path = os.path.abspath(self.save_checkpoint_path)  # may be not exist
        self.load_checkpoint_path = get_abs_path(self.load_checkpoint_path, prompt="Model checkpoint")


@dataclass
class PPOConfig:
    data: DataConfig = field(default_factory=DataConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)

    def post_init(self):
        self.worker.rollout.prompt_length = self.data.max_prompt_length
        self.worker.rollout.response_length = self.data.max_response_length
        self.worker.rollout.trust_remote_code = self.worker.actor.model.trust_remote_code
        self.worker.actor.disable_kl = self.algorithm.disable_kl
        self.worker.actor.use_kl_loss = self.algorithm.use_kl_loss
        self.worker.actor.kl_penalty = self.algorithm.kl_penalty
        self.worker.actor.kl_coef = self.algorithm.kl_coef

    def deep_post_init(self):
        recursive_post_init(self)

    def to_dict(self):
        return asdict(self)
