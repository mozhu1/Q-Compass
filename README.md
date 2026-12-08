<h1 align="center">
  <img src="https://raw.githubusercontent.com/mozhu1/Q-Compass/46e264acf1ab4fb6dcd39d9e0aa1837ad56bc700/assets/branding/q-compass-logo-v4.png" alt="Q-Compass logo: sinan-inspired exploration and teacher-student calibration" width="32" height="32" align="absmiddle">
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
  <a href="#code">Code</a>
</p>

**Accepted to AAAI 2027 (AAAI-27).** Official project page for Q-Compass.

## Overview

Q-Compass improves reasoning-based image quality assessment by using quality labels as a training-time self-teacher to steer quality optimization and orient reasoning learning.

<p align="center">
  <a href="https://raw.githubusercontent.com/mozhu1/Q-Compass/46e264acf1ab4fb6dcd39d9e0aa1837ad56bc700/assets/figures/framework.png">
    <img src="https://raw.githubusercontent.com/mozhu1/Q-Compass/46e264acf1ab4fb6dcd39d9e0aa1837ad56bc700/assets/figures/framework.png" width="100%" alt="Overall framework of Q-Compass">
  </a>
</p>

## Method

<p align="center">
  <a href="https://raw.githubusercontent.com/mozhu1/Q-Compass/46e264acf1ab4fb6dcd39d9e0aa1837ad56bc700/assets/figures/ldte_lcrd.png">
    <img src="https://raw.githubusercontent.com/mozhu1/Q-Compass/46e264acf1ab4fb6dcd39d9e0aa1837ad56bc700/assets/figures/ldte_lcrd.png" width="100%" alt="LDTE on the left and LCRD on the right">
  </a>
</p>

- **LDTE** explores policy-compatible trajectories near quality labels and inserts them into weak rollout groups to guide score optimization.
- **LCRD** distills label-conditioned reasoning into the original policy and aligns final scores with quality labels.

## Results

<p align="center">
  <a href="https://github.com/mozhu1/Q-Compass/blob/46e264acf1ab4fb6dcd39d9e0aa1837ad56bc700/assets/figures/koniq_single_inference.pdf">
    <img src="https://raw.githubusercontent.com/mozhu1/Q-Compass/46e264acf1ab4fb6dcd39d9e0aa1837ad56bc700/assets/figures/koniq_single_inference.png" width="100%" alt="Single-inference comparison of Q-Insight and Q-Compass on KonIQ">
  </a>
</p>

## Code

We are preparing the code for public release. It will be available before January 1, 2027.

Q-Compass builds on [EasyR1](https://github.com/hiyouga/EasyR1) and [veRL](https://github.com/volcengine/verl). See [LICENSE](LICENSE).
