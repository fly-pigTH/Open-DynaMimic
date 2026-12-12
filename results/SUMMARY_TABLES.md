# DynaMimic Unofficial Reproduction — Quantitative Benchmark Summary

> **Evaluation Protocol & Evidence Boundaries**
> - **Single seed**: All 16 runs below use a single random seed (`seed=42`) on the 29-DoF **Unitree G1**. Small metric differences should not be over-interpreted without multi-seed mean ± std.
> - **Training-library tracking evaluation**: Training and deterministic evaluation (`evaluate.py` / `eval_run_milestones.py`, zero DR, zero obs noise, `foot_friction=1.0`) operate on the **same target motion library** (100% clip overlap, standard motion-tracking evaluation rather than held-out unseen-motion generalization).
> - **Column bolding**: Bold values strictly indicate the best score in each column within each table.
> - **Ablation naming**: `DynaMimic w/o contact supervision` sets `wrench_loss_weight=0.0` while retaining the contact-wrench predictor and ABA physics integrator.

## 1. LAFAN1 Full Sequences (40 Clips, 2.45 h — 30k Steps, `seed=42`)

| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.8464 | 97.5% | 1128.07 | 25.97 | 4.305 | 1.598 | 0.006667 |
| SuperMimic w/ links | 0.8548 | 97.5% | 924.69 | 25.05 | 4.273 | 1.608 | 0.004963 |
| DynaMimic w/o FD | **0.8642** | 97.5% | **858.49** | 24.23 | 4.122 | 1.569 | 0.004549 |
| DynaMimic w/o contact supervision | 0.8640 | **100.0%** | 985.10 | **23.39** | **4.098** | **1.562** | **0.003726** |
| DynaMimic | 0.8610 | **100.0%** | 919.65 | 23.74 | 4.110 | 1.563 | 0.004124 |

### LAFAN1 7-Step Open-Loop WM MSE Across Milestones (5k–30k)

| Step | SuperMimic WM MSE ↓ | DynaMimic WM MSE ↓ | Relative Reduction |
|---:|---:|---:|---:|
| 5k | 0.018786 | **0.012811** | 31.8% |
| 10k | 0.011723 | **0.006858** | 41.5% |
| 15k | 0.007567 | **0.004757** | 37.1% |
| 20k | 0.006451 | **0.004398** | 31.8% |
| 25k | 0.006279 | **0.004616** | 26.5% |
| 30k | 0.006667 | **0.004124** | 38.1% |

## 2. LAFAN1 10-Second Segments by Contact × Intensity (902 Segments, `seed=42`)

### All 902 Segments (Overall)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.9043 | **100.0%** | 195.06 | 25.40 | 4.369 | 1.621 | 0.006031 |
| SuperMimic w/ links | 0.9078 | **100.0%** | 180.43 | 24.78 | 4.328 | 1.622 | 0.005049 |
| DynaMimic w/o FD | 0.9113 | 99.9% | 176.97 | 24.08 | 4.195 | 1.587 | 0.004758 |
| DynaMimic w/o contact supervision | **0.9149** | **100.0%** | 169.73 | **23.19** | **4.153** | **1.576** | **0.003902** |
| DynaMimic | 0.9144 | **100.0%** | **168.94** | 23.49 | 4.177 | 1.580 | 0.004292 |

### No Non-Foot Contact, Lower Intensity (283 segs)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.9439 | **100.0%** | 137.86 | 20.99 | 2.776 | 0.908 | 0.002253 |
| SuperMimic w/ links | 0.9447 | **100.0%** | 130.33 | 21.11 | 2.789 | 0.921 | 0.002149 |
| DynaMimic w/o FD | 0.9466 | **100.0%** | 132.24 | 20.08 | **2.681** | 0.897 | 0.001763 |
| DynaMimic w/o contact supervision | 0.9490 | **100.0%** | 124.99 | **19.57** | 2.682 | **0.892** | 0.001564 |
| DynaMimic | **0.9500** | **100.0%** | **117.65** | 19.75 | 2.719 | 0.899 | **0.001326** |

### No Non-Foot Contact, Higher Intensity (120 segs)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.8994 | **100.0%** | 224.05 | 23.73 | 4.860 | 1.846 | 0.005352 |
| SuperMimic w/ links | 0.9040 | **100.0%** | 202.52 | 23.15 | 4.813 | 1.841 | 0.004017 |
| DynaMimic w/o FD | 0.9002 | 99.2% | 209.96 | 22.50 | 4.707 | 1.811 | 0.004514 |
| DynaMimic w/o contact supervision | 0.9085 | **100.0%** | 202.17 | **22.00** | 4.684 | **1.802** | **0.003053** |
| DynaMimic | **0.9112** | **100.0%** | **183.48** | 22.06 | **4.662** | 1.807 | 0.004056 |

### Detected Non-Foot Contact, Lower Intensity (168 segs)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.9041 | **100.0%** | 161.28 | 29.36 | 3.844 | 1.330 | 0.008384 |
| SuperMimic w/ links | 0.9106 | **100.0%** | 150.66 | 27.78 | 3.768 | 1.305 | 0.006383 |
| DynaMimic w/o FD | 0.9136 | **100.0%** | 141.09 | 28.13 | 3.700 | 1.293 | 0.006374 |
| DynaMimic w/o contact supervision | 0.9178 | **100.0%** | 144.36 | **25.79** | 3.640 | 1.274 | **0.004300** |
| DynaMimic | **0.9193** | **100.0%** | **133.60** | 26.66 | **3.617** | **1.267** | 0.005472 |

### Detected Non-Foot Contact, Higher Intensity (331 segs)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.8722 | **100.0%** | 250.59 | 27.77 | 5.818 | 2.295 | 0.008314 |
| SuperMimic w/ links | 0.8763 | **100.0%** | 230.38 | 26.98 | 5.752 | 2.302 | 0.007225 |
| DynaMimic w/o FD | 0.8840 | **100.0%** | 221.46 | 26.01 | 5.555 | 2.244 | 0.006586 |
| DynaMimic w/o contact supervision | **0.8865** | **100.0%** | **209.10** | **25.39** | **5.479** | **2.233** | **0.006008** |
| DynaMimic | 0.8826 | **100.0%** | 225.45 | 25.59 | 5.531 | 2.238 | 0.006316 |

## 3. Terrain-Conditioned Tracking Benchmark (672 Course Clips, 1.85 h — 15k Steps, `seed=42`)

| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.8247 | 99.6% | 292.61 | 38.73 | 6.112 | 2.073 | 0.039784 |
| SuperMimic w/ Terrain | 0.8118 | 98.5% | 361.98 | 38.29 | 6.522 | 2.184 | 0.052195 |
| DynaMimic w/ Terrain | **0.8575** | **99.9%** | **238.59** | **32.92** | **5.652** | **1.990** | **0.036275** |

---

## 4. Phase 3 — OmniRetarget Box-Vault & Parkour Climbing (145 Clips, 270 Paired 3D Boxes, 30.4 min — 15k Steps, `seed=42`)

### Overall (145 Clips)
| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | **0.3167** | **14.5%** | 220.31 | 76.74 | **9.001** | **3.062** | **0.090822** |
| SuperMimic w/ Terrain | 0.2742 | 9.0% | 242.09 | **76.34** | 9.422 | 3.112 | 0.188758 |
| DynaMimic w/ Terrain | 0.3147 | 13.8% | **210.08** | 78.61 | 9.538 | 3.159 | 0.156357 |

### Breakdown by Parkour Category
| Category (Clips) | Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | 7-Step WM MSE ↓ |
|---|---|---:|---:|---:|---:|---:|
| **Box Vault (15)** | SuperMimic (blind) | 0.5591 | 60.0% | **291.19** | **87.50** | **0.050287** |
| | SuperMimic w/ Terrain | 0.4865 | 53.3% | 405.15 | 98.56 | 0.186637 |
| | DynaMimic w/ Terrain | **0.6338** | **93.3%** | 424.65 | 102.87 | 0.095317 |
| **Hand-Box Climb (92)** | SuperMimic (blind) | 0.2535 | **5.4%** | 213.19 | 77.92 | **0.085987** |
| | SuperMimic w/ Terrain | 0.2272 | 4.3% | 229.52 | **77.46** | 0.227732 |
| | DynaMimic w/ Terrain | **0.2669** | **5.4%** | **191.20** | 77.79 | 0.181614 |
| **Box Jump (38)** | SuperMimic (blind) | **0.3740** | **18.4%** | 209.56 | 69.65 | 0.118531 |
| | SuperMimic w/ Terrain | 0.3041 | 2.6% | 208.15 | **64.86** | **0.095240** |
| | DynaMimic w/ Terrain | 0.3045 | 2.6% | **171.08** | 71.05 | 0.119303 |

> *Comparison note:* Across all 145 clips at 15k steps, `SuperMimic (blind)` achieves slightly higher overall Return (`0.3167` vs `0.3147`) and overall completion (`14.5%` vs `13.8%`, driven by `Box Jump`), whereas `DynaMimic w/ Terrain` beats `SuperMimic w/ Terrain` on overall Return (`+0.0405`), completion (`+4.8 pp`), World MPJPE (`-32.0 mm`), and WM MSE (`0.1564` vs `0.1888`), achieves the lowest overall World MPJPE (`210.08 mm`), and leads both baselines on **Box Vault** (`93.3%` completion, `0.6338` return). Note that survival-conditioned WM MSE is evaluated only over surviving rollout windows, so earlier-terminating policies experience fewer late high-contact transitions.

---

## 5. Phase 3 — Extreme Non-Foot Acrobatics & Cartwheel Benchmark (79 Clips, 17 Full Cartwheels, 35.7 min — 20k Steps, `seed=42`)

### Overall (79 Clips)
| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.8300 | 98.7% | 258.93 | 47.86 | 5.332 | 1.933 | 0.034275 |
| DynaMimic | **0.8897** | **100.0%** | **129.72** | **36.00** | **3.979** | **1.609** | **0.006560** |

### Breakdown by Acrobatics Category
| Category (Clips) | Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Cartwheel / Inv. (17)** | SuperMimic | 0.6437 | 94.1% | 428.61 | 80.63 | 11.079 | 4.056 | 0.105111 |
| | DynaMimic | **0.7875** | **100.0%** | **225.95** | **47.47** | **7.619** | **3.224** | **0.017937** |
| **Aerial / Flips (11)** | SuperMimic | 0.6983 | **100.0%** | 449.45 | 71.77 | 11.561 | 4.184 | 0.048336 |
| | DynaMimic | **0.8142** | **100.0%** | **156.04** | **52.69** | **8.236** | **3.421** | **0.007264** |
| **Ground Rolls (51)** | SuperMimic | 0.9205 | **100.0%** | 161.27 | 31.78 | 2.072 | 0.740 | 0.007630 |
| | DynaMimic | **0.9401** | **100.0%** | **91.97** | **28.57** | **1.848** | **0.680** | **0.002616** |

---

## 6. Phase 3 — NVIDIA GRAIL Real Terrain Benchmark (116 Clips, 36 Real OpenUSD Terrains, 19.3 min — 15k Steps, `seed=42`)

### Overall (116 Clips)
| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.3744 | 28.4% | 245.25 | **53.25** | **8.852** | **2.950** | **0.168733** |
| SuperMimic w/ Terrain | 0.0095 | 0.0% | **207.35** *(early term.)* | 132.34 | 26.173 | 10.297 | 0.779835 |
| DynaMimic w/ Terrain | **0.4179** *(10k: 0.4542)* | **29.3%** *(10k: 31.9%)* | 217.15 | 56.00 *(10k: 50.7)* | 9.605 | 3.349 | 0.258500 *(10k: 0.2094)* |

### Breakdown by Real GRAIL Terrain Type
| Terrain (Clips) | Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | 7-Step WM MSE ↓ |
|---|---|---:|---:|---:|---:|---:|
| **Curb (48)** | SuperMimic (blind) | 0.1900 | 0.0% | **134.34** | **58.77** | **0.156584** |
| | SuperMimic w/ Terrain | 0.0106 | 0.0% | 205.56 | 134.12 | 0.500422 |
| | DynaMimic w/ Terrain | **0.2119** *(10k: 0.2585)* | 0.0% *(10k: 2.1%)* | 184.50 | 68.12 | 0.346985 |
| **Slope (48)** | SuperMimic (blind) | 0.6816 | 68.8% | 384.51 | 39.21 | **0.054444** |
| | SuperMimic w/ Terrain | 0.0136 | 0.0% | **210.29** *(early term.)* | 126.17 | 0.395427 |
| | DynaMimic w/ Terrain | **0.7716** *(10k: 0.8084)* | **70.8%** *(10k: 75.0%)* | 274.15 *(10k: 202.8)* | **34.39** *(10k: 31.4)* | 0.065484 |
| **Staircase (20)** | SuperMimic (blind) | **0.0797** | 0.0% | 177.23 | **73.69** | **0.472188** |
| | SuperMimic w/ Terrain | -0.0030 | 0.0% | 204.58 | 142.88 | 2.373005 |
| | DynaMimic w/ Terrain | 0.0634 *(10k: 0.0740)* | 0.0% | **158.73** | 78.75 | 0.509372 |

> *Observation & working hypothesis:* Under our uniform 15k-step default configuration (without baseline-specific terrain regularization or retuning), `SuperMimic w/ Terrain` dropped from `Ret=0.3339` (`Comp=21.6%`) at 5k steps to `Ret=0.0095` (`Comp=0.0%`, `stair WM MSE = 2.373`) at 15k steps while logging high imagined returns (`~10.56`). A plausible working hypothesis—not yet isolated by dedicated ablations—is world-model dreaming exploitation on discontinuous heightfield edges. Under the identical setup, `DynaMimic w/ Terrain` remained stable across all 15k steps and outperformed both `SuperMimic w/ Terrain` and `SuperMimic (blind)` on overall return (`0.4179` vs `0.3744 / 0.0095`) and slope tracking (`0.7716` vs `0.6816`).
