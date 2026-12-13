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


import html
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from ..py_functional import is_package_available


if is_package_available("wandb"):
    import wandb  # type: ignore


if is_package_available("swanlab"):
    import swanlab  # type: ignore


@dataclass
class GenerationLogger(ABC):
    config: dict[str, Any]

    @abstractmethod
    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None: ...


@dataclass
class ConsoleGenerationLogger(GenerationLogger):
    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        for inp, out, lab, score in samples:
            print(f"[prompt] {inp}\n[output] {out}\n[ground_truth] {lab}\n[score] {score}\n")


@dataclass
class FileGenerationLogger(GenerationLogger):
    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        with open(os.path.join(self.config["trainer"]["save_checkpoint_path"], "generations.log"), "a") as f:
            for inp, out, lab, score in samples:
                f.write(f"[prompt] {inp}\n[output] {out}\n[ground_truth] {lab}\n[score] {score}\n\n")


@dataclass
class WandbGenerationLogger(GenerationLogger):
    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        # Create column names for all samples
        columns = ["step"] + sum(
            [[f"input_{i + 1}", f"output_{i + 1}", f"label_{i + 1}", f"score_{i + 1}"] for i in range(len(samples))],
            [],
        )

        if not hasattr(self, "validation_table"):
            # Initialize the table on first call
            self.validation_table = wandb.Table(columns=columns)

        # Create a new table with same columns and existing data
        # Workaround for https://github.com/wandb/wandb/issues/2981#issuecomment-1997445737
        new_table = wandb.Table(columns=columns, data=self.validation_table.data)

        # Add new row with all data
        row_data = [step]
        for sample in samples:
            row_data.extend(sample)

        new_table.add_data(*row_data)
        wandb.log({"val/generations": new_table}, step=step)
        self.validation_table = new_table


@dataclass
class SwanlabGenerationLogger(GenerationLogger):
    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        swanlab_text_list = []
        for i, sample in enumerate(samples):
            row_text = "\n\n---\n\n".join(
                (f"input: {sample[0]}", f"output: {sample[1]}", f"label: {sample[2]}", f"score: {sample[3]}")
            )
            swanlab_text_list.append(swanlab.Text(row_text, caption=f"sample {i + 1}"))

        swanlab.log({"val/generations": swanlab_text_list}, step=step)


GEN_LOGGERS = {
    "console": ConsoleGenerationLogger,
    "file": FileGenerationLogger,
    "wandb": WandbGenerationLogger,
    "swanlab": SwanlabGenerationLogger,
}


class AggregateGenerationsLogger:
    def __init__(self, loggers: List[str], config: Optional[dict[str, Any]] = None):
        self.loggers: List[GenerationLogger] = []

        for logger in loggers:
            if logger in GEN_LOGGERS:
                self.loggers.append(GEN_LOGGERS[logger](config))

    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        for logger in self.loggers:
            logger.log(samples, step)


def log_alignment_generations_to_wandb(record: dict[str, Any], step: int) -> None:
    """Append one QCRD comparison record to a W&B table when wandb is available."""
    if "wandb" not in globals():
        return
    if getattr(wandb, "run", None) is None:
        return

    columns = [
        "step",
        "sample_idx",
        "group_idx",
        "label",
        "image_info",
        "original_prompt",
        "score_conditioned_prompt",
        "on_policy_rollout",
        "original_prompt_generation",
        "score_conditioned_generation",
    ]
    table_attr = "_alignment_generation_table"
    existing_table = getattr(log_alignment_generations_to_wandb, table_attr, None)
    if existing_table is None:
        existing_table = wandb.Table(columns=columns)

    new_table = wandb.Table(columns=columns, data=existing_table.data)
    new_table.add_data(
        step,
        record.get("sample_idx", ""),
        record.get("group_idx", ""),
        record.get("label", ""),
        record.get("image_info", ""),
        record.get("original_prompt", ""),
        record.get("score_conditioned_prompt", ""),
        record.get("on_policy_rollout", ""),
        record.get("original_prompt_generation", ""),
        record.get("score_conditioned_generation", ""),
    )
    wandb.log({"align/generations": new_table}, step=step)
    html_sections = [
        ("Label", record.get("label", "")),
        ("Image Info", record.get("image_info", "")),
        ("Original Prompt", record.get("original_prompt", "")),
        ("Score-Conditioned Prompt", record.get("score_conditioned_prompt", "")),
        ("On-Policy Rollout", record.get("on_policy_rollout", "")),
        ("Original Prompt Generation", record.get("original_prompt_generation", "")),
        ("Score-Conditioned Generation", record.get("score_conditioned_generation", "")),
    ]
    html_body = [
        "<div style='font-family: ui-sans-serif, system-ui; line-height: 1.35;'>",
        f"<h3>QCRD Generation Comparison - Step {step}</h3>",
        (
            "<p><b>sample_idx:</b> "
            f"{html.escape(str(record.get('sample_idx', '')))}"
            " &nbsp; <b>group_idx:</b> "
            f"{html.escape(str(record.get('group_idx', '')))}</p>"
        ),
    ]
    for title, value in html_sections:
        html_body.append(f"<h4>{html.escape(title)}</h4>")
        html_body.append(
            "<pre style='white-space: pre-wrap; background: #f7f7f8; padding: 10px; "
            "border-radius: 6px; border: 1px solid #ddd;'>"
            f"{html.escape(str(value))}</pre>"
        )
    html_body.append("</div>")
    wandb.log({"align/generation_comparison": "\n".join(html_body)}, step=step)
    setattr(log_alignment_generations_to_wandb, table_attr, new_table)


def log_pcpr_record_to_wandb(record: dict[str, Any], step: int) -> None:
    """Append one PCPR before/after record to W&B when wandb is available."""
    if "wandb" not in globals():
        return
    if getattr(wandb, "run", None) is None:
        return

    columns = [
        "step",
        "mode",
        "group_idx",
        "sample_idx",
        "group_offset",
        "resample_reason",
        "label",
        "pred_score_before",
        "score_after",
        "error_before",
        "error_after",
        "anchor_score",
        "policy_avg_logprob",
        "elapsed_s",
        "status",
        "image_info",
        "image_name",
        "original_prompt",
        "score_conditioned_prompt",
        "original_output",
        "modified_output",
    ]
    mode = str(record.get("mode", "") or "")
    if mode == "pcpr_trajectory_resample":
        mode_table_attr = "_pcpr_trajectory_resample_table"
        mode_table_key = "pcpr/trajectory_resample_records"
        mode_latest_key = "pcpr/latest_trajectory_resample"
    elif mode == "pcpr_score_rewrite":
        mode_table_attr = "_pcpr_score_rewrite_table"
        mode_table_key = "pcpr/score_rewrite_records"
        mode_latest_key = "pcpr/latest_score_rewrite"
    else:
        mode_table_attr = "_pcpr_other_record_table"
        mode_table_key = "pcpr/other_records"
        mode_latest_key = "pcpr/latest_other_record"

    table_attr = "_pcpr_record_table"
    existing_table = getattr(log_pcpr_record_to_wandb, table_attr, None)
    if existing_table is None:
        existing_table = wandb.Table(columns=columns)
    existing_mode_table = getattr(log_pcpr_record_to_wandb, mode_table_attr, None)
    if existing_mode_table is None:
        existing_mode_table = wandb.Table(columns=columns)

    new_table = wandb.Table(columns=columns, data=existing_table.data)
    new_mode_table = wandb.Table(columns=columns, data=existing_mode_table.data)
    image_name = str(record.get("image_name", "") or "")
    row = (
        step,
        record.get("mode", ""),
        record.get("group_idx", ""),
        record.get("sample_idx", ""),
        record.get("group_offset", ""),
        record.get("resample_reason", ""),
        record.get("ground_truth_score", ""),
        record.get("pred_score_before", ""),
        record.get("score_after", ""),
        record.get("error_before", ""),
        record.get("error_after", ""),
        record.get("anchor_score", ""),
        record.get("policy_avg_logprob", ""),
        record.get("elapsed_s", ""),
        record.get("status", ""),
        record.get("image_info", ""),
        image_name,
        record.get("original_prompt", ""),
        record.get("score_conditioned_prompt", ""),
        record.get("original_output", ""),
        record.get("modified_output", ""),
    )
    new_table.add_data(*row)
    new_mode_table.add_data(*row)
    wandb.log({"pcpr/records": new_table}, step=step)
    wandb.log({mode_table_key: new_mode_table}, step=step)

    html_sections = [
        ("Status", record.get("status", "")),
        ("Image Info", record.get("image_info", "")),
        ("Image Name", record.get("image_name", "")),
        ("Original Prompt", record.get("original_prompt", "")),
        ("Score-Conditioned Prompt", record.get("score_conditioned_prompt", "")),
        ("Original Output", record.get("original_output", "")),
        ("Modified Output", record.get("modified_output", "")),
    ]
    html_body = [
        "<div style='font-family: ui-sans-serif, system-ui; line-height: 1.35;'>",
        f"<h3>PCPR Record - Step {step}</h3>",
        (
            "<p><b>mode:</b> "
            f"{html.escape(str(record.get('mode', '')))}"
            " &nbsp; <b>group_idx:</b> "
            f"{html.escape(str(record.get('group_idx', '')))}"
            " &nbsp; <b>sample_idx:</b> "
            f"{html.escape(str(record.get('sample_idx', '')))}"
            " &nbsp; <b>label:</b> "
            f"{html.escape(str(record.get('ground_truth_score', '')))}</p>"
        ),
        (
            "<p><b>score:</b> "
            f"{html.escape(str(record.get('pred_score_before', '')))}"
            " -> "
            f"{html.escape(str(record.get('score_after', '')))}"
            " &nbsp; <b>error:</b> "
            f"{html.escape(str(record.get('error_before', '')))}"
            " -> "
            f"{html.escape(str(record.get('error_after', '')))}"
            " &nbsp; <b>elapsed_s:</b> "
            f"{html.escape(str(record.get('elapsed_s', '')))}</p>"
        ),
    ]
    for title, value in html_sections:
        html_body.append(f"<h4>{html.escape(title)}</h4>")
        html_body.append(
            "<pre style='white-space: pre-wrap; background: #f7f7f8; padding: 10px; "
            "border-radius: 6px; border: 1px solid #ddd;'>"
            f"{html.escape(str(value))}</pre>"
        )
    html_body.append("</div>")
    latest_html = "\n".join(html_body)
    wandb.log({"pcpr/latest_record": latest_html}, step=step)
    wandb.log({mode_latest_key: latest_html}, step=step)
    setattr(log_pcpr_record_to_wandb, table_attr, new_table)
    setattr(log_pcpr_record_to_wandb, mode_table_attr, new_mode_table)
