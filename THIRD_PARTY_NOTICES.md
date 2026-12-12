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

No third-party dataset binaries are redistributed in this repository. Our data preparation scripts download from the following public upstream repositories at pinned Git revisions (`scripts/dataset_manifest.json`). **Source code in this repository is licensed under Apache-2.0**, while **rendered comparison videos (`v0.1.0` & `v0.2.0` Releases) and preview figures are strictly for non-commercial academic research demonstration** and remain subject to the respective upstream dataset licenses below. Users are solely responsible for complying with each dataset's terms of use before redistributing derivative media or trained weights:

| Dataset / Upstream Source | Declared HF / Upstream License | Scope Used in Open-DynaMimic | Media / Weight Redistribution Notes |
|---|---|---|---|
| [`omniretarget/OmniRetarget_Dataset`](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset) (`robot-terrain/`, in-house MoCap) | **MIT License** | Phase 3 Parkour / Box Vault (`05_parkour_box_vault.mp4`) | Permissive under MIT with copyright notice (does **not** include LAFAN1). |
| [`nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL) (`curb`, `slope`, `stair_p1`) | **CC BY-NC 4.0** *(procedural / Hunyuan3D terrain assets covered by CC BY-NC 4.0)* | Phase 3 GRAIL Real Terrains (`06_grail_terrain.mp4`) | **Non-commercial only**; attribution to NVIDIA & GRAIL required; independent hardware safety validation required before physical deployment. |
| [`ember-lab-berkeley/AMASS_Retargeted_for_G1`](https://huggingface.co/datasets/ember-lab-berkeley/AMASS_Retargeted_for_G1), [`elijahgalahad/any4hdmi-g1-*`](https://huggingface.co/datasets/elijahgalahad/any4hdmi-g1-amass-hard), [`openhe/g1-retargeted-motions`](https://huggingface.co/datasets/openhe/g1-retargeted-motions) | HF wrapper: `CC BY 4.0` / `MIT` / undeclared; **Upstream AMASS License (Non-Commercial Scientific Research)** + CMU MoCap / ACCAD attribution | Phase 3 Extreme Acrobatics & Cartwheel (`04_cartwheel_extreme.mp4`) | **Non-commercial scientific/educational research only**; raw/modified AMASS files must not be redistributed (see `https://amass.is.tue.mpg.de/`); CMU MoCap (`mocap.cs.cmu.edu`) & ACCAD attribution required. |
| [`lvhaidong/LAFAN1_Retargeting_Dataset`](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) (derived from Ubisoft La Forge [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)) | Upstream LAFAN1: **CC BY-NC-ND 4.0** *(NonCommercial–NoDerivatives)* | Phase 1–2 LAFAN1 & Terrain Course (`01`–`03`, `dynamimic_showcase.mp4`) | **Non-commercial only, NoDerivatives on upstream dataset**; raw LAFAN1 trajectories are never hosted here; evaluation videos are provided solely for non-commercial academic comparison and should not be used commercially or redistributed as adapted motion datasets. |
