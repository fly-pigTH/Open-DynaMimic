# MuJoCo Rendered Comparison Videos (`1920 × 600`, `50 fps`, H.264)

All videos compare synchronized deterministic `mjlab` rollouts side-by-side (`[Reference Motion | SuperMimic | DynaMimic]`) at `1.0×` real-time (`50 fps`), rendered on `gpu-node` GPU 4 via NVIDIA EGL hardware acceleration (`scripts/render_videos.py`).

| File | Duration | Frames | Size | Description |
|---|---:|---:|---:|---|
| `dynamimic_showcase.mp4` | 72.44 s | 3622 | 26.8 MB | Complete showcase reel combining all 3 benchmark sections with title cards |
| `01_lafan1_floor_recovery.mp4` | 14.00 s | 700 | 4.1 MB | LAFAN1 `fallAndGetUp2_subject2` (Paper Fig. 4a): non-foot ground contact recovery (`SuperMimic` terminates at `8.00 s`, `DynaMimic` completes 100%) |
| `02_lafan1_dynamic_agility.mp4` | 24.00 s | 1200 | 10.2 MB | LAFAN1 `fightAndSports1_subject4` (`DY 596.5 mm` vs `SM 1637.3 mm`) + `jumps1_subject2` (`DY 223.7 mm` vs `SM 559.0 mm`) |
| `03_terrain_course.mp4` | 29.94 s | 1497 | 12.4 MB | Terrain-conditioned tracking on 3D heightfield (`sprint1_subject4_tseg06` SM terminates vs DY completes; `jumps1_subject5_tseg17` 5.9× lower MPJPE; `run2_subject4_tseg15` 0.20 m climb) |

> Note: Raw `.mp4` binaries are excluded from git via `.gitignore` to keep repository history lightweight; all 4 MP4 files are present locally in this directory and can be reproduced deterministically via `scripts/render_videos.py`. A visual contact sheet of key frames is tracked at `results/video_preview_sheet.png`.
