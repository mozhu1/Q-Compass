<h1 align="center">
  <a href="https://raw.githubusercontent.com/mozhu1/Q-Compass/145a7191789db7809dedd432307fd3666765f901/q-compass-map.png"><img src="https://raw.githubusercontent.com/mozhu1/Q-Compass/145a7191789db7809dedd432307fd3666765f901/q-compass-map.png" alt="Q-Compass logo with a compass and a sailboat following a route to a treasure island" width="32" height="32" align="absmiddle"></a>
  Q-Compass
</h1>

<p align="center">
  <strong>Quality-Anchored Self-Distilled Policy Optimization<br>for Image Quality Assessment</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI--27-Accepted-2563eb" alt="Accepted to AAAI-27">
  <a href="https://arxiv.org/abs/2612.14195"><img src="https://img.shields.io/badge/arXiv-2612.14195-b31b1b.svg" alt="arXiv: 2612.14195"></a>
  <a href="https://huggingface.co/mozhu12343/Q-Compass"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Model-FFD21E" alt="Hugging Face model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="Apache 2.0 License"></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
</p>

<p align="center">
  <a href="#-motivation">Motivation</a> &bull;
  <a href="#-overview">Overview</a> &bull;
  <a href="#-method">Method</a> &bull;
  <a href="#-results">Results</a> &bull;
  <a href="#-code">Code</a> &bull;
  <a href="#-citation">Citation</a>
</p>

**Accepted to AAAI 2027 (AAAI-27).** Official project page for Q-Compass.

## 🔭 **Motivation**

<p align="center">
  <a href="https://raw.githubusercontent.com/mozhu1/Q-Compass/c16053fbdf3293bbcc66a3427e6cd278c88552e6/motivation.png">
    <img src="https://raw.githubusercontent.com/mozhu1/Q-Compass/c16053fbdf3293bbcc66a3427e6cd278c88552e6/motivation.png" width="100%" alt="Two limitations of GRPO for image quality assessment. Left, the best sampled score can still miss the human rating. Right, a score-based reward can favor faulty reasoning.">
  </a>
</p>

**(a) Optimization-target bias.** GRPO can favor the best prediction in a group even when every prediction is far from the human rating.

**(b) Reasoning-supervision deficit.** A correct score can reward faulty reasoning, while an incorrect score can penalize sound reasoning.

## 🧭 **Overview**

Q-Compass improves reasoning-based image quality assessment by using quality labels as a training-time self-teacher to steer quality optimization and orient reasoning learning.

<p align="center">
  <a href="https://raw.githubusercontent.com/mozhu1/Q-Compass/145a7191789db7809dedd432307fd3666765f901/framework.png">
    <img src="https://raw.githubusercontent.com/mozhu1/Q-Compass/145a7191789db7809dedd432307fd3666765f901/framework.png" width="100%" alt="Overall framework of Q-Compass">
  </a>
</p>

## 🧠 **Method**

<p align="center">
  <a href="https://raw.githubusercontent.com/mozhu1/Q-Compass/145a7191789db7809dedd432307fd3666765f901/ldte_lcrd.png">
    <img src="https://raw.githubusercontent.com/mozhu1/Q-Compass/145a7191789db7809dedd432307fd3666765f901/ldte_lcrd.png" width="100%" alt="LDTE on the left and LCRD on the right">
  </a>
</p>

- **LDTE** explores policy-compatible trajectories near quality labels and inserts them into weak rollout groups to guide score optimization.
- **LCRD** distills label-conditioned reasoning into the original policy and aligns final scores with quality labels.

## 📊 **Results**

<p align="center">
  <a href="https://github.com/mozhu1/Q-Compass/blob/46e264acf1ab4fb6dcd39d9e0aa1837ad56bc700/assets/figures/koniq_single_inference.pdf">
    <img src="https://raw.githubusercontent.com/mozhu1/Q-Compass/145a7191789db7809dedd432307fd3666765f901/koniq_single_inference.png" width="100%" alt="Single-inference comparison of Q-Insight and Q-Compass on KonIQ">
  </a>
</p>

## 💻 **Code**

### Inference

```bash
python -m pip install https://huggingface.co/mozhu12343/Q-Compass/resolve/main/q_compass-0.1.0-py3-none-any.whl
```

```python
from q_compass import infer

result = infer("photo.jpg")
print(result["score"], result["response"])

for result in infer("photos/"):
    print(result["image_path"], result["score"])
```

The first call downloads [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and the [Q-Compass adapter](https://huggingface.co/mozhu12343/Q-Compass). Scores range from 0 to 5. Higher is better.

### Training

Training code will be available before January 1, 2027.

Q-Compass builds on [EasyR1](https://github.com/hiyouga/EasyR1) and [veRL](https://github.com/volcengine/verl). See [LICENSE](LICENSE).

## ⭐ **Citation**

If you use Q-Compass in your research, please cite our AAAI-27 paper.

```bibtex
@inproceedings{li2027qcompass,
  title     = {{Q-Compass}: Quality-Anchored Self-Distilled Policy Optimization for Image Quality Assessment},
  author    = {Li, Qiang and Zhang, Xinjie and Chen, Zhuo and Niu, Axi and Dong, Wei and Wu, Peng and Yan, Qingsen},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
