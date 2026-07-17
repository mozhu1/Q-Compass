# Q-compass

[English](README.md) | [Chinese](README中文.md)

Q-compass is a multimodal reinforcement learning project for image quality assessment (IQA). This
repository is built on and adapted from [EasyR1](https://github.com/hiyouga/EasyR1), which is itself
based on [veRL](https://github.com/volcengine/verl). Q-compass retains the EasyR1 training framework,
environment dependencies, and launch workflow while adding Qwen3-VL, GRPO, LoRA, QCRD, PCPR,
trajectory correction, and custom reward implementations for the KonIQ quality assessment task.

> [!IMPORTANT]
> Set up the runtime by following the [official EasyR1 repository](https://github.com/hiyouga/EasyR1)
> and its Docker instructions first. Verify that an original EasyR1 example runs successfully before
> launching the Q-compass training script.

## Features

- Qwen3-VL-8B-Instruct multimodal model training
- GRPO reinforcement learning with parameter-efficient LoRA fine-tuning
- KonIQ image quality assessment and custom reward functions
- QCRD consistency alignment and PCPR resampling
- FSDP, vLLM, and multi-GPU training
- W&B and local file logging

## Repository Layout

```text
Q-compass/
|-- examples/
|   |-- config_koniq_resample_prompt2_qwen3vl.yaml  # KonIQ training configuration
|   |-- train_koniq.sh
|   |-- format_prompt/                              # Prompt templates
|   `-- reward_function/                            # Custom reward functions
|-- scripts/                                        # Model merging and other tools
|-- verl/                                           # Training framework
|-- Dockerfile
|-- requirements.4090-cu121.txt
`-- requirements.h100-cu128.txt
```

## Environment Setup

- Linux or WSL2 on Windows
- Python 3.9 or later; Python 3.10 is recommended
- NVIDIA GPUs with a compatible CUDA driver
- Four GPUs for the current training example
- Model access and sufficient disk space for Qwen3-VL-8B

### Recommended: Official EasyR1 Environment

This project depends on tightly coupled GPU packages such as vLLM, FlashAttention, PyTorch, and CUDA.
Follow the [official EasyR1 requirements](https://github.com/hiyouga/EasyR1#requirements) before
installing project-specific dependencies. The official prebuilt EasyR1 image can be used directly:

```bash
docker pull hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
docker run --gpus all --ipc=host -it \
  -v "$PWD:/workspace/Q-compass" \
  -w /workspace/Q-compass \
  hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
```

Alternatively, build the environment with the Dockerfile in this repository:

```bash
docker build -t q-compass .
docker run --gpus all --ipc=host -it \
  -v "$PWD:/workspace/Q-compass" \
  -w /workspace/Q-compass \
  q-compass
```

Run commands from the Q-compass repository root. To launch from another directory, set:

```bash
export PYTHONPATH="/path/to/Q-compass:${PYTHONPATH:-}"
```

### Environment Examples

Two dependency snapshots from actual training machines are included as environment references:

| File | Reference environment | Purpose |
| --- | --- | --- |
| [`requirements.4090-cu121.txt`](requirements.4090-cu121.txt) | NVIDIA RTX 4090 / CUDA 12.1 | Python package versions used on the RTX 4090 machine |
| [`requirements.h100-cu128.txt`](requirements.h100-cu128.txt) | NVIDIA H100 / CUDA 12.8 | H100-specific PyTorch, FlashAttention, and CUDA packages layered on the EasyR1 base requirements |

These files are intended for environment reproduction and version troubleshooting. They do not
replace the complete EasyR1 installation instructions. In particular,
`requirements.h100-cu128.txt` includes the EasyR1 base dependencies through
`-r requirements.txt`. Prepare the EasyR1 base environment first, then select an example that
matches the GPU, driver, CUDA, Python, and PyTorch versions. Do not reuse GPU-specific wheels across
incompatible machines.

## Data Preparation

The default script reads:

```text
KONIQ/
|-- train.jsonl
`-- test.jsonl
```

Each JSONL sample must provide the fields configured in the YAML file:

- `problem`: input question
- `answer`: quality score or reference answer
- `images`: list of image paths

The training script resolves the repository root as `Q_COMPASS_ROOT` and reads:

```text
${Q_COMPASS_ROOT}/examples/config_koniq_resample_prompt2_qwen3vl.yaml
${Q_COMPASS_ROOT}/KONIQ/train.jsonl
${Q_COMPASS_ROOT}/KONIQ/test.jsonl
```

The repository can therefore be moved or renamed without updating user-specific absolute paths. If
the dataset is stored elsewhere, update the two data arguments in
[`examples/train_koniq.sh`](examples/train_koniq.sh).

## Training

From the repository root on Linux or WSL:

```bash
cd /path/to/Q-compass
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash examples/train_koniq.sh
```

When using Git Bash with the current Windows workspace:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash /c/Users/lq/Desktop/Q-compass/examples/train_koniq.sh
```

To launch WSL from PowerShell:

```powershell
wsl bash -lc 'cd /mnt/c/Users/lq/Desktop/Q-compass && CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/train_koniq.sh'
```

`CUDA_VISIBLE_DEVICES=0,1,2,3 bash C:\Users\...` mixes Bash syntax with a Windows path and
normally does not work. Use `/c/Users/...` with Git Bash or `/mnt/c/Users/...` with WSL.

## Training Configuration

The main configuration is
[`examples/config_koniq_resample_prompt2_qwen3vl.yaml`](examples/config_koniq_resample_prompt2_qwen3vl.yaml):

| Setting | Current value | Description |
| --- | --- | --- |
| `worker.actor.model.model_path` | `Qwen/Qwen3-VL-8B-Instruct` | Base model |
| `algorithm.adv_estimator` | `grpo` | Advantage estimator |
| `worker.actor.model.lora.rank` | `32` | LoRA rank |
| `worker.rollout.n` | `8` | Rollouts per prompt |
| `trainer.project_name` | `Q-compass` | W&B project name |
| `trainer.experiment_name` | `koniq-qwen3-vl-8b` | Experiment name |
| `trainer.n_gpus_per_node` | `4` | GPUs per node |
| `trainer.total_epochs` | `15` | Training epochs |
| `trainer.logger` | `file`, `wandb` | Logging backends |

The shell script overrides several YAML settings, including the model path, LoRA rank, learning
rate, experiment name, and GPU count. When changing the number of GPUs, also update
`trainer.n_gpus_per_node` in the script.

Configure W&B through an environment variable:

```bash
export WANDB_API_KEY="your-api-key"
```

## Resume and Export

To resume from a specific checkpoint, add the following override to the training command:

```bash
trainer.load_checkpoint_path=/path/to/checkpoint
```

Merge an actor checkpoint into Hugging Face format with:

```bash
python3 scripts/model_merger.py \
  --local_dir checkpoints/<project>/<experiment>/global_step_<N>/actor
```

## Troubleshooting

- Out of memory: reduce `worker.rollout.gpu_memory_utilization`, the rollout batch size, or the
  per-device micro batch size.
- Image token limit exceeded: increase `data.max_prompt_length` or reduce `data.max_pixels`.
- Unstable Hugging Face connectivity: set `HF_ENDPOINT=https://hf-mirror.com`.
- NCCL communication errors: the current script configures socket fallback for four GPUs on one
  machine with limited `/dev/shm`. Adjust the NCCL settings for the target cluster topology.

## Acknowledgements and License

Q-compass is built on EasyR1 and veRL. See [LICENSE](LICENSE) for license information.
