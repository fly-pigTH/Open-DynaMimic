# MuJoCo Rendered Comparison Videos (`1920 × 600`, `50 fps`, H.264)

All videos compare synchronized deterministic `mjlab` rollouts side-by-side (`[Reference Motion | SuperMimic | DynaMimic]`) at `1.0×` real-time (`50 fps`), rendered via hardware-accelerated MuJoCo NVIDIA EGL (`scripts/render_videos.py`).

| File | Duration | Frames | Size | Direct Download (`v0.1.0` Release) | Description |
|---|---:|---:|---:|---|---|
| `dynamimic_showcase.mp4` | 72.44 s | 3622 | 26.8 MB | [Download MP4](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/dynamimic_showcase.mp4) | Complete showcase reel combining all 3 benchmark sections with title cards |
| `01_lafan1_floor_recovery.mp4` | 14.00 s | 700 | 4.1 MB | [Download MP4](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/01_lafan1_floor_recovery.mp4) | LAFAN1 `fallAndGetUp2_subject2` (Paper Fig. 4a): non-foot ground contact recovery (`SuperMimic` terminates at `8.00 s`, `DynaMimic` completes 100%) |
| `02_lafan1_dynamic_agility.mp4` | 24.00 s | 1200 | 10.2 MB | [Download MP4](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/02_lafan1_dynamic_agility.mp4) | LAFAN1 `fightAndSports1_subject4` (`DY 596.5 mm` vs `SM 1637.3 mm`) + `jumps1_subject2` (`DY 223.7 mm` vs `SM 559.0 mm`) |
| `03_terrain_course.mp4` | 29.94 s | 1497 | 12.4 MB | [Download MP4](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/03_terrain_course.mp4) | Terrain-conditioned tracking on 3D heightfield (`sprint1_subject4_tseg06` SM terminates vs DY completes; `jumps1_subject5_tseg17` 5.9× lower MPJPE; `run2_subject4_tseg15` 0.20 m climb) |
| `04_cartwheel_extreme.mp4` | 24.80 s | 1240 | 10.7 MB | Local (`results/videos/`) | Extreme G1 non-foot stunts & 4 full 180° inverted cartwheels (`any4hdmi_hard_90_02`, `128_11`, `49_08`, `144_02`; DynaMimic 100% comp, `-49.9%` MPJPE vs SuperMimic) |
| `05_parkour_box_vault.mp4` | 28.90 s | 1445 | 8.5 MB | Local (`results/videos/`) | OmniRetarget 3D Box Vault & Multi-Box Hand-Assisted Climb (`climb_27_z_scale_{1.0,0.9}`, `climb_09_z_scale_0.8`, `climb_26_z_scale_0.8`; crisp 3D boxes, DY 93.3% vault comp vs SM 53.3%) |
| `06_grail_terrain.mp4` | 29.92 s | 1496 | 8.5 MB | Local (`results/videos/`) | NVIDIA GRAIL real OpenUSD terrains (`curb`, `slope` ×2, `1.10 m staircase`; DynaMimic traverses smoothly while black-box SuperMimic w/ Terrain collapses immediately) |
| `dynamimic_phase3_showcase.mp4` | 88.12 s | 4406 | 31.1 MB | Local (`results/videos/`) | Combined Phase 3 showcase reel (Cartwheel + OmniRetarget Parkour + NVIDIA GRAIL) with title cards |

> **Note:** Raw `.mp4` binaries are excluded from git (Phase 1–2 hosted on [GitHub Release `v0.1.0`](https://github.com/fly-pigTH/Open-DynaMimic/releases/tag/v0.1.0)) to keep `git clone` fast, and can be regenerated deterministically with `scripts/render_videos.py` and `scripts/render_phase3_videos.py`. Tracked visual contact sheets are in [`results/video_preview_sheet.png`](../video_preview_sheet.png) and [`results/phase3_video_preview_sheet.png`](../phase3_video_preview_sheet.png).
