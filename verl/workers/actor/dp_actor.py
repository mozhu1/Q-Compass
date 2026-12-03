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
Implement Actor
"""

import os
from collections import defaultdict
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
from einops import rearrange
from ray.experimental.tqdm_ray import tqdm
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from ...protocol import DataProto, batch_collate
from ...trainer.core_algos import average_loss, compute_kl, compute_policy_loss
from ...utils import torch_functional as VF
from ...utils.py_functional import append_to_dict
from ...utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from ...utils.ulysses import gather_outputs_and_unpad, ulysses_pad_and_slice_inputs
from .base import BasePPOActor
from .config import ActorConfig


try:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
except ImportError:
    pass


__all__ = ["DataParallelPPOActor"]


class DataParallelPPOActor(BasePPOActor):
    def __init__(
        self,
        config: ActorConfig,
        actor_module: nn.Module,
        actor_optimizer: Optional[torch.optim.Optimizer] = None,
        valid_vocab_size: Optional[int] = None,
    ):
        """
        When optimizer is None, it is Reference Policy
        """
        super().__init__(config)
        self.rank = int(os.getenv("RANK", "0"))
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.valid_vocab_size = valid_vocab_size
        if config.use_torch_compile:
            self.log_probs_from_logits = torch.compile(VF.log_probs_from_logits, dynamic=True)
        else:
            self.log_probs_from_logits = VF.log_probs_from_logits

    def _mask_invalid_vocab_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.valid_vocab_size is None or logits.size(-1) <= self.valid_vocab_size:
            return logits

        logits = logits.clone()
        logits[..., self.valid_vocab_size :] = -1e9
        return logits

    def _forward_micro_batch(self, micro_batch: dict[str, torch.Tensor], temperature: float) -> torch.Tensor:
        """
        Returns:
            log_probs: # (bs, response_len)
        """
        input_ids = micro_batch["input_ids"]
        batch_size, seqlen = input_ids.shape
        attention_mask = micro_batch["attention_mask"]
        position_ids = micro_batch["position_ids"]
        responses = micro_batch["responses"]
        response_length = responses.size(-1)
        if position_ids.dim() == 3:  # qwen2vl mrope
            position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

        multi_modal_inputs = defaultdict(list)
        if "multi_modal_inputs" in micro_batch:
            multi_modal_inputs = batch_collate(micro_batch["multi_modal_inputs"])
            multi_modal_inputs = {key: torch.cat(value, dim=0) for key, value in multi_modal_inputs.items()}
        else:
            multi_modal_inputs = {}

        if self.config.padding_free:
            input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # (total_nnz, 1)
            input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

            # unpad the position_ids to align the rotary
            if position_ids.dim() == 3:
                position_ids_rmpad = (
                    index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                    .transpose(0, 1)
                    .unsqueeze(1)
                )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
            else:
                position_ids_rmpad = index_first_axis(
                    rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                ).transpose(0, 1)

            # for compute the log_prob
            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

            # pad and slice the inputs if sp > 1
            if self.config.ulysses_size > 1:
                input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad, position_ids_rmpad, sp_size=self.config.ulysses_size
                )
                input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad_rolled, None, self.config.ulysses_size
                )

            input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

            # only pass input_ids and position_ids to enable flash_attn_varlen
            output = self.actor_module(
                input_ids=input_ids_rmpad,
                attention_mask=None,
                position_ids=position_ids_rmpad,
                **multi_modal_inputs,
                use_cache=False,
            )  # prevent model thinks we are generating
            logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
            logits_rmpad.div_(temperature)
            logits_rmpad = self._mask_invalid_vocab_logits(logits_rmpad)
            # ((total_nnz / sp) + pad)
            log_probs = self.log_probs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)

            # gather log_prob if sp > 1
            if self.config.ulysses_size > 1:
                # gather and unpad for the ulysses sp
                log_probs = gather_outputs_and_unpad(log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)

            # pad back to (bsz, seqlen)
            full_log_probs = pad_input(
                hidden_states=log_probs.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen
            )
            log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
        else:
            output = self.actor_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **multi_modal_inputs,
                use_cache=False,
            )
            logits: torch.Tensor = output.logits
            logits.div_(temperature)
            logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
            logits = self._mask_invalid_vocab_logits(logits)
            log_probs = self.log_probs_from_logits(logits, responses)  # (bsz, response_length)

        return log_probs

    def _optimizer_step(self) -> torch.Tensor:
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(self.config.max_grad_norm)
        else:
            grad_norm = nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.max_grad_norm)

        if not torch.isfinite(grad_norm):
            print("Gradient norm is not finite. Skip update.")
        else:
            self.actor_optimizer.step()

        self.actor_optimizer.zero_grad()
        return grad_norm

    @torch.no_grad()
    def compute_log_prob(self, data: DataProto) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        self.actor_module.eval()

        temperature = data.meta_info["temperature"]
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses"]
        non_tensor_select_keys = ["multi_modal_inputs"]

        data = data.select(select_keys, non_tensor_select_keys)
        if self.config.dynamic_batching:
            max_token_len = self.config.micro_batch_size_per_device_for_experience * data.batch["input_ids"].size(-1)
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(self.config.micro_batch_size_per_device_for_experience)

        log_probs_lst = []
        if self.rank == 0:
            micro_batches = tqdm(micro_batches, desc="Compute log probs", position=1)

        for micro_batch in micro_batches:
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            log_probs = self._forward_micro_batch(model_inputs, temperature=temperature)
            log_probs_lst.append(log_probs)

        log_probs = torch.concat(log_probs_lst, dim=0)

        if self.config.dynamic_batching:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)

        return log_probs

    def update_policy(self, data: DataProto, do_optimizer_step: bool = True) -> dict[str, Any]:
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid slient error
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses", "response_mask"]
        select_keys.extend(["old_log_probs", "ref_log_probs", "advantages", "pcpr_skip_importance_ratio_mask"])
        non_tensor_select_keys = ["multi_modal_inputs"]

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        mini_batches = data.select(select_keys, non_tensor_select_keys).split(self.config.global_batch_size_per_device)

        metrics = defaultdict(list)
        for _ in range(self.config.ppo_epochs):
            num_mini_batches = len(mini_batches)
            if self.rank == 0:
                mini_batch_iter = tqdm(mini_batches, desc="Train mini-batches", position=1)
            else:
                mini_batch_iter = mini_batches

            for mini_batch_idx, mini_batch in enumerate(mini_batch_iter):
                total_response_tokens = torch.sum(mini_batch.batch["response_mask"])
                dist.all_reduce(total_response_tokens, op=dist.ReduceOp.SUM)

                if self.config.dynamic_batching:
                    max_input_len = mini_batch.batch["input_ids"].size(-1)
                    max_token_len = self.config.micro_batch_size_per_device_for_update * max_input_len
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    micro_batches = mini_batch.split(self.config.micro_batch_size_per_device_for_update)

                if self.rank == 0:
                    micro_batches = tqdm(micro_batches, desc="Update policy", position=2)

                for micro_batch in micro_batches:
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    response_mask = model_inputs["response_mask"]
                    old_log_probs = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]
                    skip_importance_ratio_mask = model_inputs.get("pcpr_skip_importance_ratio_mask", None)

                    # all return: (bsz, response_length)
                    log_probs = self._forward_micro_batch(model_inputs, temperature=temperature)
                    if skip_importance_ratio_mask is not None:
                        skip_importance_ratio_mask = skip_importance_ratio_mask.to(device=log_probs.device, dtype=torch.bool)
                        if skip_importance_ratio_mask.ndim == 1:
                            skip_importance_ratio_mask = skip_importance_ratio_mask.unsqueeze(-1)
                        if bool(skip_importance_ratio_mask.any().item()):
                            old_log_probs = torch.where(
                                skip_importance_ratio_mask,
                                log_probs.detach(),
                                old_log_probs,
                            )

                    pg_loss, pg_metrics = compute_policy_loss(
                        old_log_probs=old_log_probs,
                        log_probs=log_probs,
                        advantages=advantages,
                        response_mask=response_mask,
                        clip_ratio_low=self.config.clip_ratio_low,
                        clip_ratio_high=self.config.clip_ratio_high,
                        clip_ratio_dual=self.config.clip_ratio_dual,
                        tau_positive=self.config.tau_positive,
                        tau_negative=self.config.tau_negative,
                        loss_type=self.config.loss_type,
                        loss_avg_mode=self.config.loss_avg_mode,
                    )
                    if self.config.use_kl_loss and "ref_log_probs" in model_inputs:
                        ref_log_probs = model_inputs["ref_log_probs"]
                        # compute kl loss
                        kld = compute_kl(
                            log_probs=log_probs,
                            ref_log_probs=ref_log_probs,
                            kl_penalty=self.config.kl_penalty,
                        )
                        kl_loss = average_loss(kld, response_mask, mode=self.config.loss_avg_mode)
                        loss = pg_loss + kl_loss * self.config.kl_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_coef
                    else:
                        loss = pg_loss

                    loss = loss * torch.sum(response_mask) * self.world_size / total_response_tokens
                    loss.backward()

                    batch_metrics = {f"actor/{k}": v for k, v in pg_metrics.items()}
                    batch_metrics["actor/pg_loss"] = pg_loss.detach().item()
                    append_to_dict(metrics, batch_metrics)

                if do_optimizer_step:
                    grad_norm = self._optimizer_step()
                    append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})
                else:
                    append_to_dict(metrics, {"actor/grad_norm": 0.0})

        return metrics

    def compute_consistency_alignment(
        self,
        data: DataProto,
        align_coef: float = 0.1,
        token_selection: str = "think_only",
        include_answer_score: bool = False,
        do_optimizer_step: bool = True,
    ) -> dict[str, Any]:
        """Distill score-conditioned teacher log-probs into the original-prompt policy.

        The batch ``data`` must contain:
            - Standard keys: input_ids, attention_mask, position_ids, responses, response_mask
              (these correspond to **original prompt + original response**)
            - ``align_ref_log_probs``: (bs, response_len) teacher log-probs under
              **score-conditioned prompt**
            - ``align_think_mask``: (bs, response_len) 1 for tokens inside <think>, 0 otherwise

        The method:
            1. Forwards the original-prompt batch to get student log-probs (with grad)
            2. Computes token-level KL between student and score-conditioned teacher log-probs
            3. Applies think_mask (and optionally answer_mask) to select tokens
            4. Backward, optionally followed by optimizer step
        """
        self.actor_module.train()
        temperature = data.meta_info.get("temperature", 1.0)
        include_answer_score = bool(include_answer_score or data.meta_info.get("include_answer_score", False))

        select_keys = ["input_ids", "attention_mask", "position_ids", "responses",
                       "response_mask", "align_ref_log_probs", "align_think_mask", "align_answer_score_mask"]
        non_tensor_select_keys = ["multi_modal_inputs"]
        data = data.select(select_keys, non_tensor_select_keys)

        micro_batches = data.split(self.config.micro_batch_size_per_device_for_experience)
        metrics: dict[str, list] = defaultdict(list)

        # First pass: calculate total active align tokens across all microbatches without forward pass
        local_total_align_tokens = torch.tensor(0.0, device=torch.cuda.current_device())
        micro_align_masks = []
        for micro_batch in micro_batches:
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            response_mask = model_inputs["response_mask"]
            think_mask = model_inputs["align_think_mask"]
            answer_score_mask = model_inputs.get("align_answer_score_mask", None)
            if answer_score_mask is None:
                answer_score_mask = torch.zeros_like(response_mask)

            if token_selection == "think_only":
                align_mask = think_mask * response_mask
                if include_answer_score:
                    align_mask = torch.clamp(align_mask + (answer_score_mask * response_mask), max=1.0)
            elif token_selection == "answer_only":
                answer_mask = (1.0 - think_mask) * response_mask
                align_mask = answer_mask
            elif token_selection == "full_trajectory":
                align_mask = response_mask
            else:
                align_mask = think_mask * response_mask

            micro_align_masks.append(align_mask)
            local_total_align_tokens += align_mask.sum()

        global_total_align_tokens = local_total_align_tokens.clone()
        if dist.is_initialized():
            dist.all_reduce(global_total_align_tokens, op=dist.ReduceOp.SUM)

        if global_total_align_tokens.item() == 0:
            final_metrics = {
                "align/kl_loss": 0.0,
                "align/kl_think": 0.0,
                "align/num_tokens": 0,
                "align/grad_norm": 0.0,
                "align/coef": align_coef,
            }
            return final_metrics

        for i, micro_batch in enumerate(micro_batches):
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            align_mask = micro_align_masks[i]
            ref_log_probs = model_inputs["align_ref_log_probs"]
            think_mask = model_inputs["align_think_mask"]
            response_mask = model_inputs["response_mask"]
            answer_score_mask = model_inputs.get("align_answer_score_mask", None)
            if answer_score_mask is None:
                answer_score_mask = torch.zeros_like(response_mask)

            # Forward: original prompt + original response -> student log-probs
            student_log_probs = self._forward_micro_batch(model_inputs, temperature=temperature)

            # Token-level KL: match original-prompt student to score-conditioned teacher.
            kl_per_token = compute_kl(
                log_probs=student_log_probs,
                ref_log_probs=ref_log_probs,
                kl_penalty="low_var_kl",
            )
            # Prevent NaN propagation from padded or uncomputed token positions
            kl_per_token = torch.nan_to_num(kl_per_token, nan=0.0, posinf=0.0, neginf=0.0)

            num_align_tokens = align_mask.sum()
            sum_kl = (kl_per_token * align_mask).sum()

            # Global normalization: divide by global total tokens and scale by world size (since FSDP/DDP averages grads across ranks)
            align_loss = sum_kl / global_total_align_tokens.clamp(min=1.0)

            scaled_loss = align_loss * align_coef * self.world_size
            scaled_loss.backward()

            num_tokens_val = int(num_align_tokens.detach().item())
            metrics["align/kl_loss"].append((sum_kl / num_align_tokens.clamp(min=1.0)).detach().item() if num_tokens_val > 0 else 0.0)
            metrics["align/num_tokens"].append(num_tokens_val)

            think_tokens = (think_mask * response_mask).sum()
            mean_kl_think = (kl_per_token * think_mask * response_mask).sum() / think_tokens.clamp(min=1.0)
            metrics["align/kl_think"].append(mean_kl_think.detach().item() if think_tokens.item() > 0 else 0.0)

            if include_answer_score:
                answer_tokens = (answer_score_mask * response_mask).sum()
                mean_kl_answer = (kl_per_token * answer_score_mask * response_mask).sum() / answer_tokens.clamp(min=1.0)
                metrics["align/kl_answer_score"].append(
                    mean_kl_answer.detach().item() if answer_tokens.item() > 0 else 0.0
                )
            else:
                metrics["align/kl_answer_score"].append(0.0)

        if do_optimizer_step:
            grad_norm = self._optimizer_step()
            grad_norm_value = grad_norm.detach().item()
        else:
            grad_norm_value = 0.0

        qcrd_loss_unscaled = float(np.mean(metrics["align/kl_loss"])) if metrics["align/kl_loss"] else 0.0
        final_metrics = {
            "align/kl_loss": qcrd_loss_unscaled,
            "align/qcrd_loss_unscaled": qcrd_loss_unscaled,
            "align/qcrd_loss_scaled": qcrd_loss_unscaled * align_coef,
            "actor/qcrd_loss_unscaled_no_lambda": qcrd_loss_unscaled,
            "actor/qcrd_loss_scaled_lambda": qcrd_loss_unscaled * align_coef,
            "align/kl_think": float(np.mean(metrics["align/kl_think"])) if metrics["align/kl_think"] else 0.0,
            "align/num_tokens": int(sum(metrics["align/num_tokens"])),
            "align/grad_norm": grad_norm_value,
            "align/coef": align_coef,
            "align/did_optimizer_step": float(do_optimizer_step),
        }
        if do_optimizer_step:
            final_metrics["actor/grad_norm"] = grad_norm_value
        return final_metrics
