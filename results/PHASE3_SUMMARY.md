# Phase 3 Extended Benchmarks — Quantitative Summary

## 1. OmniRetarget Box-Vault & Parkour Climbing (145 Clips, 270 Paired 3D Boxes — 15k Steps)

### Overall

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.3167 | 14.5% | 220.31 | 76.74 | 9.001 | 3.062 | 0.090822 |
| SuperMimic w/ Terrain | 0.2742 | 9.0% | 242.09 | 76.34 | 9.422 | 3.112 | 0.188758 |
| DynaMimic w/ Terrain | 0.3147 | 13.8% | 210.08 | 78.61 | 9.538 | 3.159 | 0.156357 |

### Category: Box Vault (15)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.5591 | 60.0% | 291.19 | 87.50 | 7.422 | 2.407 | 0.050287 |
| SuperMimic w/ Terrain | 0.4865 | 53.3% | 405.15 | 98.56 | 8.731 | 2.891 | 0.186637 |
| DynaMimic w/ Terrain | 0.6338 | 93.3% | 424.65 | 102.87 | 7.567 | 2.404 | 0.095317 |

### Category: Hand-Box Climb (92)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.2535 | 5.4% | 213.19 | 77.92 | 8.464 | 2.917 | 0.085987 |
| SuperMimic w/ Terrain | 0.2272 | 4.3% | 229.52 | 77.46 | 8.833 | 2.939 | 0.227732 |
| DynaMimic w/ Terrain | 0.2669 | 5.4% | 191.20 | 77.79 | 8.915 | 2.987 | 0.181614 |

### Category: Box Jump (38)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.3740 | 18.4% | 209.56 | 69.65 | 10.923 | 3.671 | 0.118531 |
| SuperMimic w/ Terrain | 0.3041 | 2.6% | 208.15 | 64.86 | 11.119 | 3.619 | 0.095240 |
| DynaMimic w/ Terrain | 0.3045 | 2.6% | 171.08 | 71.05 | 11.825 | 3.874 | 0.119303 |

## 2. Extreme Non-Foot Acrobatics & Cartwheel Benchmark (79 Clips, 17 Cartwheels — 20k Steps)

### Overall

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.8300 | 98.7% | 258.93 | 47.86 | 5.332 | 1.933 | 0.034275 |
| DynaMimic | 0.8897 | 100.0% | 129.72 | 36.00 | 3.979 | 1.609 | 0.006560 |

### Category: Cartwheel / Inv. (17)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.6437 | 94.1% | 428.61 | 80.63 | 11.079 | 4.056 | 0.105111 |
| DynaMimic | 0.7875 | 100.0% | 225.95 | 47.47 | 7.619 | 3.224 | 0.017937 |

### Category: Aerial / Flips (11)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.6983 | 100.0% | 449.45 | 71.77 | 11.561 | 4.184 | 0.048336 |
| DynaMimic | 0.8142 | 100.0% | 156.04 | 52.69 | 8.236 | 3.421 | 0.007264 |

### Category: Ground Rolls (51)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.9205 | 100.0% | 161.27 | 31.78 | 2.072 | 0.740 | 0.007630 |
| DynaMimic | 0.9401 | 100.0% | 91.97 | 28.57 | 1.848 | 0.680 | 0.002616 |

## 3. NVIDIA GRAIL Real Terrain Benchmark (116 Clips, 36 Real USD Terrains — 15k Steps)

### Overall

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.3744 | 28.4% | 245.25 | 53.25 | 8.852 | 2.950 | 0.168733 |
| SuperMimic w/ Terrain | 0.0095 | 0.0% | 207.35 | 132.34 | 26.173 | 10.297 | 0.779835 |
| DynaMimic w/ Terrain | 0.4179 | 29.3% | 217.15 | 56.00 | 9.605 | 3.349 | 0.258500 |

### Category: Curb (48)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.1900 | 0.0% | 134.34 | 58.77 | 9.237 | 3.110 | 0.156584 |
| SuperMimic w/ Terrain | 0.0106 | 0.0% | 205.56 | 134.12 | 25.752 | 10.063 | 0.500422 |
| DynaMimic w/ Terrain | 0.2119 | 0.0% | 184.50 | 68.12 | 10.757 | 3.777 | 0.346985 |

### Category: Slope (48)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.6816 | 68.8% | 384.51 | 39.21 | 6.535 | 1.935 | 0.054444 |
| SuperMimic w/ Terrain | 0.0136 | 0.0% | 210.29 | 126.17 | 24.956 | 9.285 | 0.395427 |
| DynaMimic w/ Terrain | 0.7716 | 70.8% | 274.15 | 34.39 | 5.557 | 1.619 | 0.065484 |

### Category: Staircase (20)

| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.0797 | 0.0% | 177.23 | 73.69 | 13.488 | 5.004 | 0.472188 |
| SuperMimic w/ Terrain | -0.0030 | 0.0% | 204.58 | 142.88 | 30.106 | 13.289 | 2.373005 |
| DynaMimic w/ Terrain | 0.0634 | 0.0% | 158.73 | 78.75 | 16.551 | 6.474 | 0.509372 |
