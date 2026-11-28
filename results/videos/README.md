# MuJoCo Rendered Comparison Videos (`1920 × 600`, `50 fps`, H.264)

All videos compare synchronized deterministic `mjlab` rollouts side-by-side (`[Reference Motion | SuperMimic | DynaMimic]`) at `1.0×` real-time (`50 fps`), rendered via hardware-accelerated MuJoCo NVIDIA EGL (`scripts/render_videos.py`).

| File | Duration | Frames | Size | Direct Download (`v0.1.0` Release) | Description |
|---|---:|---:|---:|---|---|
| `dynamimic_showcase.mp4` | 72.44 s | 3622 | 26.8 MB | [Download MP4](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/dynamimic_showcase.mp4) | Complete showcase reel combining all 3 benchmark sections with title cards |
| `01_lafan1_floor_recovery.mp4` | 14.00 s | 700 | 4.1 MB | [Download MP4](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/01_lafan1_floor_recovery.mp4) | LAFAN1 `fallAndGetUp2_subject2` (Paper Fig. 4a): non-foot ground contact recovery (`SuperMimic` terminates at `8.00 s`, `DynaMimic` completes 100%) |
| `02_lafan1_dynamic_agility.mp4` | 24.00 s | 1200 | 10.2 MB | [Download MP4](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/02_lafan1_dynamic_agility.mp4) | LAFAN1 `fightAndSports1_subject4` (`DY 596.5 mm` vs `SM 1637.3 mm`) + `jumps1_subject2` (`DY 223.7 mm` vs `SM 559.0 mm`) |
| `03_terrain_course.mp4` | 29.94 s | 1497 | 12.4 MB | [Download MP4](https://github.com/fly-pigTH/Open-DynaMimic/releases/download/v0.1.0/03_terrain_course.mp4) | Terrain-conditioned tracking on 3D heightfield (`sprint1_subject4_tseg06` SM terminates vs DY completes; `jumps1_subject5_tseg17` 5.9× lower MPJPE; `run2_subject4_tseg15` 0.20 m climb) |

> **Note:** Raw `.mp4` binaries are hosted as [GitHub Release `v0.1.0`](https://github.com/fly-pigTH/Open-DynaMimic/releases/tag/v0.1.0) assets to keep `git clone` fast (~6 MB), and can be regenerated deterministically with `scripts/render_videos.py`. A visual contact sheet of key frames is tracked directly in git at [`results/video_preview_sheet.png`](../video_preview_sheet.png).
