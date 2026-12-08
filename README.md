<h1 align="center">
  <img src="assets/branding/q-compass-logo-v4.png" alt="Q-Compass logo: sinan-inspired exploration and teacher-student calibration" width="32" height="32" align="absmiddle">
  Q-Compass
</h1>

<p align="center">
  <strong>Quality-Anchored Self-Distilled Policy Optimization<br>for Image Quality Assessment</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI--27-Accepted-2563eb" alt="Accepted to AAAI-27">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="Apache 2.0 License"></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
</p>

<p align="center">
  <a href="#overview">Overview</a> &bull;
  <a href="#method">Method</a> &bull;
  <a href="#results">Results</a> &bull;
  <a href="#environment">Environment</a> &bull;
  <a href="#data-preparation">Data</a> &bull;
  <a href="#training">Training</a> &bull;
  <a href="#inference">Inference</a>
</p>

**Accepted to AAAI 2027 (AAAI-27).** Official implementation of Q-Compass.

## Overview

Q-Compass improves reasoning-based image quality assessment by using quality labels as a training-time self-teacher to steer quality optimization and orient reasoning learning.

<p align="center">
  <a href="assets/figures/framework.png">
    <img src="assets/figures/framework.png" width="100%" alt="Overall framework of Q-Compass">
  </a>
</p>

## Method

<p align="center">
  <a href="assets/figures/ldte_lcrd.png">
    <img src="assets/figures/ldte_lcrd.png" width="100%" alt="LDTE on the left and LCRD on the right">
  </a>
</p>

- **LDTE** explores policy-compatible trajectories near quality labels and inserts them into weak rollout groups to guide score optimization.
- **LCRD** distills label-conditioned reasoning into the original policy and aligns final scores with quality labels.

## Results

<p align="center">
  <a href="assets/figures/koniq_single_inference.pdf">
    <img src="assets/figures/koniq_single_inference.png" width="100%" alt="Single-inference comparison of Q-Insight and Q-Compass on KonIQ">
  </a>
</p>

## Environment

Use Linux, Python 3.10, and CUDA 12.8 (including `nvcc`).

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

## Data Preparation

Download the KonIQ images and set their directory:

```bash
export KONIQ_PARENT=/path/to/koniq/1024x768
```

## Training

Run from the repository root with four GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/train_koniq_4gpu.sh
```

## Inference

Replace `xxx` with your checkpoint step and set the last argument to your validation or test JSONL:

```bash
CUDA_VISIBLE_DEVICES=0 \
python infer_iqa.py \
  Qwen/Qwen3-VL-8B-Instruct \
  checkpoints/Q-Compass/koniq-qwen3-vl-8b/global_step_xxx/actor/lora_adapter \
  KONIQ/test.jsonl
```

Predictions and PLCC/SRCC/MAE/RMSE summaries are saved to `outputs/csv/` as `.csv` and `.metrics.json` files.

Q-Compass builds on [EasyR1](https://github.com/hiyouga/EasyR1) and [veRL](https://github.com/volcengine/verl). See [LICENSE](LICENSE).
