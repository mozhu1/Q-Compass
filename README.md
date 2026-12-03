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

Use Linux, Python 3.10, NVIDIA GPUs, and the CUDA 12.8 toolkit (including `nvcc`) with a compatible driver. The default training example uses two H100 GPUs. Inference uses Hugging Face Transformers and a trained LoRA adapter.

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

Prepare KonIQ training and test JSONL files at `KONIQ/train.jsonl` and `KONIQ/test.jsonl`. Each line contains a question, a quality score from 1 to 5 wrapped in `<answer>` tags, and the image path.

```json
{"problem":"<image>Assess the perceptual quality of this image and provide a score from 1.00 to 5.00.","answer":"<answer>3.42</answer>","images":["/absolute/path/to/image.jpg"]}
```

Use the same JSONL format for inference on other datasets. Image paths must exist on the machine running the code.

## Training

Run from the repository root. The base model can be a Hugging Face model ID or a local model directory.

```bash
CUDA_VISIBLE_DEVICES=0,1 \
MODEL_PATH=Qwen/Qwen3-VL-4B-Instruct \
bash examples/train_koniq.sh
```

For data stored elsewhere, pass its paths through the environment.

```bash
CUDA_VISIBLE_DEVICES=0,1 \
TRAIN_JSONL=/path/to/train.jsonl \
VAL_JSONL=/path/to/test.jsonl \
MODEL_PATH=/path/to/Qwen3-VL-4B-Instruct \
bash examples/train_koniq.sh
```

Checkpoints are written to `checkpoints/Q-Compass/koniq-qwen3-vl-4b/`. With the default LoRA-only saving mode, use the checkpoint's `actor/lora_adapter/` directory for inference.

## Inference

Provide an evaluation JSONL, the base model used for training, and a LoRA adapter.

```bash
CUDA_VISIBLE_DEVICES=0 \
python infer_iqa.py \
  /path/to/test.jsonl \
  Qwen/Qwen3-VL-4B-Instruct \
  checkpoints/Q-Compass/koniq-qwen3-vl-4b/global_step_450/actor/lora_adapter
```

Predictions are saved under `outputs/csv/`, and PLCC/SRCC are printed when valid labels are available. Invalid outputs are retried automatically. To choose an output directory, set `INFER_OUTPUT_DIR=/path/to/results`. Inference waits for 20 GiB of free GPU memory by default; adjust `INFER_MIN_FREE_GB` for your GPU and workload.

Q-Compass builds on [EasyR1](https://github.com/hiyouga/EasyR1) and [veRL](https://github.com/volcengine/verl). See [LICENSE](LICENSE).
