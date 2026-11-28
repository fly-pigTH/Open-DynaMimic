# DynaMimic Reproduction — Quantitative Benchmark Summary

## 1. LAFAN1 Full Sequences (40 Clips, 2.45 h — Paper Table 1 Counterpart)

| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.8464 | 97.5% | 1128.07 | 25.97 | 4.305 | 1.598 | 0.006667 |
| SuperMimic w/ links | 0.8548 | 97.5% | 924.69 | 25.05 | 4.273 | 1.608 | 0.004963 |
| DynaMimic w/o FD | 0.8642 | 97.5% | 858.49 | 24.23 | 4.122 | 1.569 | 0.004549 |
| DynaMimic w/o contact | 0.8640 | 100.0% | 985.10 | 23.39 | 4.098 | 1.562 | 0.003726 |
| DynaMimic | 0.8610 | 100.0% | 919.65 | 23.74 | 4.110 | 1.563 | 0.004124 |

## 2. LAFAN1 10-Second Segments by Contact × Intensity (902 Segments — Paper Tables 2 & 5 Counterpart)

### All 902 Segments (Overall)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.9043 | 100.0% | 195.06 | 25.40 | 4.369 | 1.621 | 0.006031 |
| SuperMimic w/ links | 0.9078 | 100.0% | 180.43 | 24.78 | 4.328 | 1.622 | 0.005049 |
| DynaMimic w/o FD | 0.9113 | 99.9% | 176.97 | 24.08 | 4.195 | 1.587 | 0.004758 |
| DynaMimic w/o contact | 0.9149 | 100.0% | 169.73 | 23.19 | 4.153 | 1.576 | 0.003902 |
| DynaMimic | 0.9144 | 100.0% | 168.94 | 23.49 | 4.177 | 1.580 | 0.004292 |

### No Non-Foot Contact, Lower Intensity (283 segs)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.9439 | 100.0% | 137.86 | 20.99 | 2.776 | 0.908 | 0.002253 |
| SuperMimic w/ links | 0.9447 | 100.0% | 130.33 | 21.11 | 2.789 | 0.921 | 0.002149 |
| DynaMimic w/o FD | 0.9466 | 100.0% | 132.24 | 20.08 | 2.681 | 0.897 | 0.001763 |
| DynaMimic w/o contact | 0.9490 | 100.0% | 124.99 | 19.57 | 2.682 | 0.892 | 0.001564 |
| DynaMimic | 0.9500 | 100.0% | 117.65 | 19.75 | 2.719 | 0.899 | 0.001326 |

### No Non-Foot Contact, Higher Intensity (120 segs)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.8994 | 100.0% | 224.05 | 23.73 | 4.860 | 1.846 | 0.005352 |
| SuperMimic w/ links | 0.9040 | 100.0% | 202.52 | 23.15 | 4.813 | 1.841 | 0.004017 |
| DynaMimic w/o FD | 0.9002 | 99.2% | 209.96 | 22.50 | 4.707 | 1.811 | 0.004514 |
| DynaMimic w/o contact | 0.9085 | 100.0% | 202.17 | 22.00 | 4.684 | 1.802 | 0.003053 |
| DynaMimic | 0.9112 | 100.0% | 183.48 | 22.06 | 4.662 | 1.807 | 0.004056 |

### Detected Non-Foot Contact, Lower Intensity (168 segs)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.9041 | 100.0% | 161.28 | 29.36 | 3.844 | 1.330 | 0.008384 |
| SuperMimic w/ links | 0.9106 | 100.0% | 150.66 | 27.78 | 3.768 | 1.305 | 0.006383 |
| DynaMimic w/o FD | 0.9136 | 100.0% | 141.09 | 28.13 | 3.700 | 1.293 | 0.006374 |
| DynaMimic w/o contact | 0.9178 | 100.0% | 144.36 | 25.79 | 3.640 | 1.274 | 0.004300 |
| DynaMimic | 0.9193 | 100.0% | 133.60 | 26.66 | 3.617 | 1.267 | 0.005472 |

### Detected Non-Foot Contact, Higher Intensity (331 segs)
| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 0.8722 | 100.0% | 250.59 | 27.77 | 5.818 | 2.295 | 0.008314 |
| SuperMimic w/ links | 0.8763 | 100.0% | 230.38 | 26.98 | 5.752 | 2.302 | 0.007225 |
| DynaMimic w/o FD | 0.8840 | 100.0% | 221.46 | 26.01 | 5.555 | 2.244 | 0.006586 |
| DynaMimic w/o contact | 0.8865 | 100.0% | 209.10 | 25.39 | 5.479 | 2.233 | 0.006008 |
| DynaMimic | 0.8826 | 100.0% | 225.45 | 25.59 | 5.531 | 2.238 | 0.006316 |

## 3. Terrain-Conditioned Tracking Benchmark (672 Course Clips, 1.85 h — Paper Tables 3–4 Counterpart)

| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic (blind) | 0.8247 | 99.6% | 292.61 | 38.73 | 6.112 | 2.073 | 0.039784 |
| SuperMimic w/ Terrain | 0.8118 | 98.5% | 361.98 | 38.29 | 6.522 | 2.184 | 0.052195 |
| DynaMimic w/ Terrain | 0.8575 | 99.9% | 238.59 | 32.92 | 5.652 | 1.990 | 0.036275 |
