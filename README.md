# Q-compass

Q-Compass improves reasoning-based image quality assessment by using quality labels as a training-time self-teacher to steer quality optimization and orient reasoning learning.

> [!IMPORTANT]
> Set up the runtime by following the [official EasyR1 repository](https://github.com/hiyouga/EasyR1)
> and its Docker instructions first. Verify that an original EasyR1 example runs successfully before
> launching the Q-compass training script.

## Repository Layout

```text
Q-compass/
|-- examples/
|   |-- koniq.yaml                                  # KonIQ training configuration
|   |-- train_koniq.sh
|   |-- format_prompt/                              # Prompt templates
|   `-- reward_function/                            # Custom reward functions
|-- verl/                                           # Training framework
|-- Dockerfile
|-- requirements.4090-cu121.txt
`-- requirements.h100-cu128.txt
```

## Environment Setup

For Docker and base environment setup, follow the
[official EasyR1 installation guide](https://github.com/hiyouga/EasyR1#requirements).

Two environment examples are provided for reference:

| File | Environment |
| --- | --- |
| [`requirements.4090-cu121.txt`](requirements.4090-cu121.txt) | NVIDIA RTX 4090 / CUDA 12.1 |
| [`requirements.h100-cu128.txt`](requirements.h100-cu128.txt) | NVIDIA H100 / CUDA 12.8 |

Use the example that matches your GPU and CUDA stack after preparing the EasyR1 base environment.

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
${Q_COMPASS_ROOT}/examples/koniq.yaml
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
  bash /c/Users/your-user/Desktop/Q-compass/examples/train_koniq.sh
```

To launch WSL from PowerShell:

```powershell
wsl bash -lc 'cd /mnt/c/Users/your-user/Desktop/Q-compass && CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/train_koniq.sh'
```

`CUDA_VISIBLE_DEVICES=0,1,2,3 bash C:\Users\...` mixes Bash syntax with a Windows path and
normally does not work. Use `/c/Users/...` with Git Bash or `/mnt/c/Users/...` with WSL.

## Training Configuration

The main configuration is
[`examples/koniq.yaml`](examples/koniq.yaml):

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

## Resume Training

To resume from a specific checkpoint, add the following override to the training command:

```bash
trainer.load_checkpoint_path=/path/to/checkpoint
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
