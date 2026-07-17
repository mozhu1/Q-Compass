# Q-compass

[English](README.md) | [中文](README中文.md)

Q-compass 是一个面向图像质量评估（IQA）的多模态强化学习训练项目。本仓库是在
[EasyR1](https://github.com/hiyouga/EasyR1) 仓库基础上构建和修改的，EasyR1 本身基于
[veRL](https://github.com/volcengine/verl)。本项目沿用 EasyR1 的训练框架、环境依赖和启动方式，
并加入了面向 KonIQ 质量评分任务的 Qwen3-VL、GRPO、LoRA、QCRD、PCPR、轨迹修正和
自定义奖励实现。

> [!IMPORTANT]
> 配置运行环境时，请优先参考 [EasyR1 官方仓库](https://github.com/hiyouga/EasyR1) 的安装说明
> 和官方 Docker 环境。先确保原始 EasyR1 示例可以正常运行，再运行本仓库的 Q-compass 训练脚本。

## 主要功能

- Qwen3-VL-8B-Instruct 多模态模型训练
- GRPO 强化学习与 LoRA 参数高效微调
- KonIQ 图像质量评分任务及自定义奖励函数
- QCRD 一致性对齐和 PCPR 重采样
- FSDP、vLLM、多 GPU 训练
- W&B 和本地文件训练日志

## 仓库结构

```text
Q-compass/
|-- examples/
|   |-- config_koniq_resample_prompt2_qwen3vl.yaml  # KonIQ 训练配置
|   |-- train_koniq.sh
|   |-- format_prompt/                              # Prompt 模板
|   `-- reward_function/                            # 自定义奖励函数
|-- scripts/                                        # 模型合并等工具
|-- verl/                                           # 训练框架主体
|-- Dockerfile
|-- requirements.4090-cu121.txt
`-- requirements.h100-cu128.txt
```

## 环境配置

- Linux，或 Windows 上的 WSL2
- Python 3.9+（推荐 Python 3.10）
- NVIDIA GPU 和可用的 CUDA 驱动
- 当前示例默认使用 4 张 GPU
- Qwen3-VL-8B 所需的模型访问权限和磁盘空间

### 首选：EasyR1 官方环境

本项目依赖 vLLM、FlashAttention、PyTorch 和 CUDA 等紧密耦合的 GPU 组件，因此建议先按照
[EasyR1 官方 README](https://github.com/hiyouga/EasyR1#requirements) 配置环境。可以直接使用
EasyR1 官方预构建镜像：

```bash
docker pull hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
docker run --gpus all --ipc=host -it \
  -v "$PWD:/workspace/Q-compass" \
  -w /workspace/Q-compass \
  hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
```

也可以使用本仓库中的 `Dockerfile` 构建环境：

```bash
docker build -t q-compass .
docker run --gpus all --ipc=host -it \
  -v "$PWD:/workspace/Q-compass" \
  -w /workspace/Q-compass \
  q-compass
```

进入环境后应从 Q-compass 仓库根目录启动；如需从其他目录启动，可设置：

```bash
export PYTHONPATH="/path/to/Q-compass:${PYTHONPATH:-}"
```

### 本仓库的环境示例

在 EasyR1 基础环境之外，本仓库提供了两份实际机器环境的依赖示例：

| 文件 | 参考环境 | 用途 |
| --- | --- | --- |
| [`requirements.4090-cu121.txt`](requirements.4090-cu121.txt) | NVIDIA RTX 4090 / CUDA 12.1 | 记录 4090 机器使用的 Python 依赖版本 |
| [`requirements.h100-cu128.txt`](requirements.h100-cu128.txt) | NVIDIA H100 / CUDA 12.8 | 在 EasyR1 基础依赖之上补充 H100 对应的 PyTorch、FlashAttention 和 CUDA 组件 |

这两个文件用于环境复现和版本排查，不能代替 EasyR1 的完整安装说明。尤其是
`requirements.h100-cu128.txt` 中通过 `-r requirements.txt` 引用了 EasyR1 的基础依赖文件，
应先准备 EasyR1 基础环境，再根据 GPU、驱动、CUDA、Python 和 PyTorch 版本选择对应示例。
不要直接在不同型号的机器之间混用 GPU wheel。

## 数据准备

默认脚本读取以下文件：

```text
KONIQ/
|-- train.jsonl
`-- test.jsonl
```

JSONL 样本需要与配置中的字段对应：

- `problem`：输入问题
- `answer`：质量分数或标准答案
- `images`：图像路径列表

训练脚本会自动将仓库根目录保存为 `Q_COMPASS_ROOT`，并读取以下路径：

```text
${Q_COMPASS_ROOT}/examples/config_koniq_resample_prompt2_qwen3vl.yaml
${Q_COMPASS_ROOT}/KONIQ/train.jsonl
${Q_COMPASS_ROOT}/KONIQ/test.jsonl
```

因此仓库移动或重命名后不需要修改个人绝对路径。若数据不放在仓库中，请修改
[`examples/train_koniq.sh`](examples/train_koniq.sh)
中的两个数据参数。

## 启动训练

在 Linux 服务器或 WSL 中进入仓库根目录后运行：

```bash
cd /path/to/Q-compass
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash examples/train_koniq.sh
```

使用 Git Bash 访问当前 Windows 工作区时，可以写成：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash /c/Users/lq/Desktop/Q-compass/examples/train_koniq.sh
```

从 PowerShell 调用 WSL 时，可以运行：

```powershell
wsl bash -lc 'cd /mnt/c/Users/lq/Desktop/Q-compass && CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/train_koniq.sh'
```

`CUDA_VISIBLE_DEVICES=0,1,2,3 bash C:\Users\...` 混用了 Bash 和 Windows 路径语法，通常
不能直接工作。Bash 下应使用 `/c/Users/...`（Git Bash）或 `/mnt/c/Users/...`（WSL）。

## 训练配置

核心配置位于
[`examples/config_koniq_resample_prompt2_qwen3vl.yaml`](examples/config_koniq_resample_prompt2_qwen3vl.yaml)：

| 配置项 | 当前值 | 说明 |
| --- | --- | --- |
| `worker.actor.model.model_path` | `Qwen/Qwen3-VL-8B-Instruct` | 基础模型 |
| `algorithm.adv_estimator` | `grpo` | 优势估计方法 |
| `worker.actor.model.lora.rank` | `32` | LoRA rank |
| `worker.rollout.n` | `8` | 每个 prompt 的 rollout 数量 |
| `trainer.project_name` | `Q-compass` | W&B 项目名称 |
| `trainer.experiment_name` | `koniq-qwen3-vl-8b` | 实验名称 |
| `trainer.n_gpus_per_node` | `4` | 单节点 GPU 数量 |
| `trainer.total_epochs` | `15` | 训练轮数 |
| `trainer.logger` | `file`, `wandb` | 日志后端 |

Shell 脚本会覆盖部分 YAML 配置，包括模型路径、LoRA rank、学习率、实验名称和 GPU 数量。
如需使用其他 GPU 数量，需要同时修改脚本中的 `trainer.n_gpus_per_node`。

W&B 可通过环境变量配置：

```bash
export WANDB_API_KEY="your-api-key"
```

## 断点续训与模型导出

恢复指定 checkpoint 时，在训练命令中设置：

```bash
trainer.load_checkpoint_path=/path/to/checkpoint
```

将 actor checkpoint 合并为 Hugging Face 格式：

```bash
python3 scripts/model_merger.py \
  --local_dir checkpoints/<project>/<experiment>/global_step_<N>/actor
```

## 常见问题

- 显存不足：降低 `worker.rollout.gpu_memory_utilization`、rollout batch size 或每卡 micro batch size。
- 图像 token 超限：增大 `data.max_prompt_length`，或降低 `data.max_pixels`。
- Hugging Face 连接不稳定：可设置 `HF_ENDPOINT=https://hf-mirror.com`。
- NCCL 通信异常：当前脚本针对同机 4 卡和较小 `/dev/shm` 设置了 socket 回退参数；不同集群环境下应按网络拓扑调整。

## 致谢与许可

本项目基于 EasyR1 和 veRL 开发。许可证见 [LICENSE](LICENSE)。
