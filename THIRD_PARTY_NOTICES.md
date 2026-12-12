# Third-Party Notices & Dataset License Attribution

**Open-DynaMimic** is an unofficial, independent community reproduction of **DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking** (Chaoyue Xing, Linyi Huang, Yiting He, Yixuan Yin, Siqi Hou, Yi Zhang, Liyuan Pan, Miaomiao Liu, Daqi Liu; [arXiv:2611.32944](https://arxiv.org/abs/2611.32944)), distributed under the [Apache License 2.0](LICENSE).

## Upstream Codebases (Apache License 2.0)

This repository builds upon and modifies components from the following open-source projects, retaining all original copyright notices per Section 4 of the Apache License 2.0:

1. **SuperMimic** — *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model* (Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel, Koushil Sreenath; [arXiv:2610.28480](https://arxiv.org/abs/2610.28480))
   - Source: `https://github.com/HybridRobotics/supermimic`
   - License: Apache License 2.0, Copyright 2026 The SuperMimic Authors.
   - Modifications in this repo: Extended world-model, learner, runner, and task modules to integrate differentiable floating-base ABA physics (`rigid_body.py`, `warp_aba.py`), 4-substep multi-link contact wrench sensors (`contact_wrench.py`), terrain/obstacle height-map CNN conditioning (`terrain.py`, `terrain_env_cfgs.py`, `scene_env_cfgs.py`), and evaluation/visualization scripts.

2. **mjlab / mjlab_research**
   - Source: `https://github.com/HybridRobotics/mjlab_research`
   - License: Apache License 2.0.

3. **MuJoCo & MuJoCo Warp / NVIDIA Warp**
   - MuJoCo & `mujoco-warp` (Google DeepMind, Apache License 2.0); `warp-lang` (NVIDIA, Apache License 2.0).

## Public Motion & Scene Datasets (Downloaded Separately by Users)

No third-party dataset binaries are redistributed in this repository. Our data preparation scripts download from the following public upstream repositories at pinned Git revisions (`scripts/dataset_manifest.json`); users are solely responsible for complying with each dataset's respective license and terms of use (including non-commercial research restrictions and any restrictions on redistributing derivative demonstration videos, preview imagery, or trained model weights):

- **LAFAN1 Retargeted for Unitree G1**: [`lvhaidong/LAFAN1_Retargeting_Dataset`](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) (derived from Ubisoft La Forge LAFAN1; see upstream license terms).
- **OmniRetarget Dataset**: [`omniretarget/OmniRetarget_Dataset`](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset) (MIT License).
- **AMASS Retargeted for Unitree G1 & Any4HDMI G1 Subsets**: [`ember-lab-berkeley/AMASS_Retargeted_for_G1`](https://huggingface.co/datasets/ember-lab-berkeley/AMASS_Retargeted_for_G1), [`elijahgalahad/any4hdmi-g1-amass-hard`](https://huggingface.co/datasets/elijahgalahad/any4hdmi-g1-amass-hard), [`openhe/g1-retargeted-motions`](https://huggingface.co/datasets/openhe/g1-retargeted-motions) (derived from AMASS, which is subject to the **AMASS non-commercial academic research license**; verify compliance at `https://amass.is.tue.mpg.de/`).
- **NVIDIA PhysicalAI Robotics Locomanipulation GRAIL**: [`nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL) (subject to NVIDIA's dataset license terms on Hugging Face).
