<h1 align="center">Q-Compass</h1>

<p align="center">
  <strong>Quality-Anchored Self-Distilled Policy Optimization<br>for Image Quality Assessment</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI--27-Accepted-2563eb" alt="Accepted to AAAI-27">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="Apache 2.0 License"></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
</p>

<p align="center">
  <a href="#environment">Environment</a> &bull;
  <a href="#data-preparation">Data</a> &bull;
  <a href="#training">Training</a> &bull;
  <a href="#inference">Inference</a>
</p>

**Accepted to AAAI 2027 (AAAI-27).** Official implementation of Q-Compass.

Q-Compass improves reasoning-based image quality assessment by using quality labels as a training-time self-teacher to guide quality optimization and reasoning learning.

## Environment

Use Linux, Python 3.10, NVIDIA GPUs, and the CUDA 12.8 toolkit (including `nvcc`) with a compatible driver. Training uses four GPUs. Inference uses Hugging Face Transformers and a trained LoRA adapter.

```bash
git clone https://github.com/mozhu1/Q-Compass.git
cd Q-Compass
conda create -n q-compass python=3.10 -y
conda activate q-compass

python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install packaging ninja
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pip install -e . --no-deps
```

For an existing EasyR1 environment, install the dependencies above in that environment. The [EasyR1 installation guide](https://github.com/hiyouga/EasyR1#requirements) also provides Docker setup instructions.

## Data Preparation

The KonIQ split files are provided in `KONIQ/train.jsonl` (8,058 images) and `KONIQ/test.jsonl` (2,015 images), with scores on a 0–5 scale. Download the dataset images separately. Image entries in the JSONL files are relative to `KONIQ_PARENT`.

```bash
export KONIQ_PARENT=/path/to/koniq/1024x768
```

For an entry such as `"images": ["image.jpg"]`, the image must be at `$KONIQ_PARENT/image.jpg`. You can also edit `KONIQ_PARENT` directly in `examples/train_koniq_4gpu.sh` and `infer_iqa.py`.

## Training

Run from the repository root. The default model is `Qwen/Qwen3-VL-8B-Instruct`, using GPUs `0,1,2,3`.

```bash
bash examples/train_koniq_4gpu.sh
```

Set `CUDA_VISIBLE_DEVICES` to select four different GPUs, or `MODEL_PATH` to use a local copy of the base model. The training settings are in `examples/koniq_4gpu.yaml`.

Checkpoints are written to `checkpoints/Q-Compass/koniq-qwen3-vl-8b/`. With the default LoRA-only saving mode, use the checkpoint's `actor/lora_adapter/` directory for inference.

## Inference

The script reads `KONIQ/test.jsonl` automatically. Provide the base model used for training and its LoRA adapter.

```bash
CUDA_VISIBLE_DEVICES=0 \
python infer_iqa.py \
  Qwen/Qwen3-VL-8B-Instruct \
  checkpoints/Q-Compass/koniq-qwen3-vl-8b/global_step_xxx/actor/lora_adapter
```

Replace `xxx` with your checkpoint step. Predictions are saved under `outputs/csv/`, with PLCC/SRCC printed for valid labels. Invalid outputs are retried automatically. Use `--input-jsonl /path/to/test.jsonl` for another split. Inference waits for 20 GiB of free GPU memory by default; adjust `INFER_MIN_FREE_GB` for your GPU and workload.

Q-Compass builds on [EasyR1](https://github.com/hiyouga/EasyR1) and [veRL](https://github.com/volcengine/verl). See [LICENSE](LICENSE).
