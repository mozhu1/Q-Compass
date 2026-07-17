# Score-Conditioned On-Policy Reasoning Optimization for AGIQA

## Paper Title

**Score-Conditioned On-Policy Reasoning Optimization for AI-Generated Image Quality Assessment**
或者
Q-Compass: Quality-Anchored Self-Distilled Policy Optimization for Image Quality Assessment
## Current Implementation Summary

The current code implements a score-conditioned training framework for AGIQA with two active components:

1. **QCRD / consistency alignment**: use a score-conditioned prompt as a teacher distribution, and distill it back into the original-prompt policy on selected response tokens.
2. **PCPR / trajectory surgery**: repair weak GRPO groups by either resampling whole trajectories under a score-conditioned prompt or directly rewriting only the final answer score for already near-correct groups.

The ground-truth score is never part of the inference-time prompt. It is used only during training to construct teacher prompts, score-conditioned resampling prompts, and controlled answer-score repairs.

---

## Innovation 1: Quality-Conditioned Rationale Distillation

### Pain Point Phrase

**Answer-only reward causes reasoning-answer credit mismatch.**

AGIQA is a continuous quality regression task. A response contains both the visual-quality reasoning and the final numeric answer:

```text
reasoning trajectory + <answer>score</answer>
```

GRPO assigns the final scalar reward to the whole response. This can reinforce a lucky score even when the reasoning is weak, or suppress a useful reasoning trajectory when the sampled final score is inaccurate.

### Module Name

**Quality-Conditioned Rationale Distillation (QCRD)**

In the code this is implemented as the consistency-alignment path:

- `RayPPOTrainer._build_consistency_alignment_batches`
- `FSDPWorker.compute_alignment_update`
- `DataParallelPPOActor.compute_consistency_alignment`

### Actual Implementation

For accepted trajectory-surgery samples, the trainer saves the original on-policy response before modification. It then builds two aligned batches that share the same response tokens:

```text
original prompt + image + original response
score-conditioned prompt + image + original response
```

The score-conditioned prompt is built by injecting the target score as a training-only calibration hint. The response tokens stay fixed, so the alignment compares how the same trajectory is scored under the original prompt versus the score-conditioned prompt.

The actual steps are:

1. Generate normal on-policy responses from the original prompt.
2. Save the pre-surgery response tensor and mask.
3. After trajectory surgery accepts modified samples, collect those sample indices as alignment candidates.
4. Build an original-prompt batch and a score-conditioned-prompt batch with identical response tokens.
5. Compute teacher token log probabilities using the score-conditioned prompt.
6. Attach those teacher log probabilities to the original-prompt batch as `align_ref_log_probs`.
7. Run a student forward pass under the original prompt.
8. Minimize token-level KL from the original-prompt student distribution to the score-conditioned teacher distribution.

The implemented loss is:

```text
L_QCRD = align_coef * KL(student_logprob_original_prompt, teacher_logprob_score_conditioned_prompt)
```

The KL uses the existing `low_var_kl` implementation. The metric is logged as:

```text
actor/qcrd_loss_scaled_lambda
align/qcrd_loss_scaled
align/qcrd_loss_unscaled
align/num_tokens
```

### Token Selection

The active config uses:

```yaml
consistency_token_selection: think_only
```

The code builds `align_think_mask` as follows:

- If `<think>...</think>` exists, tokens inside `<think>` are selected.
- If no `<think>` tag exists but `<answer>` exists, tokens before `<answer>` are treated as reasoning tokens.
- If neither tag is found, the whole valid response is treated as reasoning.

This matters for Qwen3-VL style outputs, because the model often does not emit an explicit `<think>` block. In that case, the implementation still aligns the text before `<answer>`.

### Optimizer Scheduling

When QCRD is active for a batch, the normal actor update is run with:

```text
do_actor_optimizer_step = False
```

Then the QCRD alignment step runs and performs the optimizer step. This combines the accumulated gradients from the policy update and the consistency-alignment update into one actor optimizer step.

### Relationship With PCPR

QCRD is conceptually separate from PCPR. In the current implementation, QCRD candidates are collected from samples accepted by the trajectory-surgery path. Before `pcpr_start_step`, the non-PCPR surgery path can still produce candidates, so QCRD can run from the beginning of training. After `pcpr_start_step`, PCPR becomes the main source of accepted surgery samples.

---

## Innovation 2: Policy-Constrained Proxy Resampling

### Pain Point Phrase

**Bad-group self-reinforcement in continuous quality regression.**

For a hard image, all responses in a GRPO group may predict scores far away from the ground-truth label. Standard GRPO still ranks the least bad response as relatively positive inside that group, which can reinforce the wrong score region.

### Module Name

**Policy-Constrained Proxy Resampling (PCPR)**

PCPR is enabled by:

```yaml
pcpr_enabled: true
pcpr_start_step: 20
```

`pcpr_start_step` only controls when PCPR starts. It does not disable QCRD before that step.

### Group-Level Branches

For each GRPO group, the code first parses the final `<answer>score</answer>` from each response and computes its absolute error from the label.

PCPR has two group-level branches.

### Branch A: Bad Group Whole-Trajectory Resampling

A group is treated as a bad group when:

```text
every parsed response error > pcpr_bad_group_error_threshold
```

With the current config:

```yaml
pcpr_bad_group_error_threshold: 0.7
```

For such groups, PCPR selects up to:

```text
int(group_size * pcpr_modify_fraction)
```

responses with the largest errors. This is floor rounding, with a minimum of one modified sample when the fraction is positive.

For each selected response:

1. Sample an anchor score near the label:

   ```text
   anchor ~ Normal(label, pcpr_anchor_std)
   ```

2. Reject anchor samples outside:

   ```text
   label ± pcpr_anchor_truncation_sigma * pcpr_anchor_std
   ```

   With the current config, this is `label ± 0.7`.

3. Build a score-conditioned prompt using that anchor.
4. Generate a full candidate trajectory from the current policy under the score-conditioned prompt.
5. Validate the candidate before using it.

The current validation requires:

- The response has a final `<answer>...</answer>` tag.
- No text appears after the final answer tag.
- The final answer score is within the valid score range.
- The final answer score string exactly equals the two-decimal anchor, for example `4.32`.
- The anchor score does not appear outside the final answer tag.
- Label-leak expressions such as target score, ground truth, label, or calibration wording are rejected.

If validation fails and retry attempts remain, the code resamples a new anchor and tries again.

After a valid candidate is produced, the implementation can score it under the original prompt policy. With:

```yaml
pcpr_policy_logprob_filter: true
```

the candidate receives an original-prompt average log probability. If several candidates exist for the same sample, the one with stronger original-prompt support is selected. This keeps the score-conditioned proposal from becoming an arbitrary off-policy target.

The accepted generated response is then grafted back under the original, non-score prompt as the final training trajectory. The code does not directly overwrite the generated answer score in this branch; the generated response must already contain the correct two-decimal anchor in `<answer>`.

### Branch B: Near Group Direct Score Rewrite

A group is treated as near-correct when:

```text
group mean absolute error < pcpr_near_group_mae_threshold
```

With the current config:

```yaml
pcpr_near_group_mae_threshold: 0.3
```

This branch does not resample the reasoning trajectory. It only changes the numeric score inside the final `<answer>` tag.

The current logic is:

1. Find the response whose score is closest to the label.
2. Set that closest score directly to the label value, formatted with exactly two decimals.
3. Select additional responses up to `pcpr_modify_fraction`.
4. For those additional responses, sample scores near the label:

   ```text
   new_score ~ Normal(label, pcpr_score_rewrite_std)
   ```

5. Reject samples outside:

   ```text
   label ± pcpr_score_rewrite_truncation_sigma * pcpr_score_rewrite_std
   ```

   With the current config, this is `label ± 0.3`.

6. Require the modified group to preserve the original score ordering. Strict greater-than and less-than relations must not flip after rewriting.
7. If the code cannot find an order-preserving rewrite plan within `pcpr_score_rewrite_order_attempts`, the near group is skipped.

This branch is intentionally much lighter than whole-trajectory resampling. It keeps the model's original reasoning text unchanged and only repairs the final continuous score.

---

## Current PCPR Parameters

The active YAML config contains:

```yaml
pcpr_enabled: true
pcpr_start_step: 20
pcpr_bad_group_error_threshold: 0.7
pcpr_anchor_std: 0.7
pcpr_anchor_truncation_sigma: 1.0
pcpr_near_group_mae_threshold: 0.3
pcpr_score_rewrite_std: 0.3
pcpr_score_rewrite_truncation_sigma: 1.0
pcpr_score_rewrite_order_attempts: 64
pcpr_modify_fraction: 0.5
pcpr_max_resample_groups_per_step: 4
pcpr_candidates_per_sample: 1
pcpr_max_resample_attempts: 1
pcpr_require_score_improvement: true
pcpr_policy_logprob_filter: true
pcpr_release_rollout_for_logprob: true
pcpr_min_policy_avg_logprob: null
pcpr_log_examples: 5
pcpr_local_log_dir: null
```

Important operational details:

- `pcpr_start_step=20` means PCPR starts at `global_step >= 20`.
- `pcpr_modify_fraction=0.5` means at most half the group is modified, using floor rounding.
- `pcpr_max_resample_groups_per_step=4` caps the number of bad groups selected for whole-trajectory resampling per step.
- `pcpr_candidates_per_sample=1` currently generates one candidate per selected sample.
- `pcpr_max_resample_attempts=1` means invalid candidates are not repeatedly retried beyond the first round.
- `pcpr_log_examples=5` limits the number of PCPR records sent to W&B per step.

---

## Logging And Diagnostics

The implementation logs PCPR statistics under:

```text
rollout/pcpr/*
rollout/trajectory_surgery/*
```

W&B PCPR records are split by mode:

```text
pcpr/trajectory_resample_records
pcpr/score_rewrite_records
pcpr/other_records
```

The current logger avoids uploading PCPR images as `wandb.Image` and logs the latest HTML-like comparison as plain text instead of `wandb.Html`, reducing W&B media bloat. Full PCPR records are still saved locally as JSONL/TXT under the configured PCPR log directory.

The rollout path also logs diagnostics for vocabulary and length issues, including:

```text
rollout/response_hit_max_ratio
rollout/response_missing_eos_ratio
rollout/response_max_token_id
```

These are useful for detecting the failure mode where whole-trajectory resampling increases response length and eventually causes truncation or format reward drops.

---

## Relationship Between QCRD And PCPR

QCRD and PCPR address different parts of the same training problem.

**QCRD** is token-level consistency supervision. It teaches the original-prompt policy to better match score-conditioned reasoning behavior on selected response tokens.

**PCPR** is group-level trajectory repair. It changes the training data seen by GRPO when a group is either completely wrong or already close enough that only the final score needs repair.

Together, the intended training flow is:

1. Early training can use QCRD / consistency alignment to learn score-conditioned output behavior.
2. After `pcpr_start_step`, PCPR begins repairing bad groups and near-correct groups.
3. Bad groups use score-conditioned whole-trajectory resampling, with strict answer and leakage validation.
4. Near groups keep the trajectory and only rewrite the final answer score under ordering constraints.

This design keeps label information as a training-time teacher or proposal signal while preserving the original-prompt policy as the inference-time policy.
