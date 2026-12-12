"""Prepare Extreme Non-Foot Contact & Cartwheel Unitree G1 benchmark dataset.

Combines ungated public 50 Hz Unitree G1 extreme/acrobatic flat-ground datasets
from Hugging Face (official `https://huggingface.co` by default, optional mirror
via `HF_ENDPOINT`, with pinned immutable Git revisions and SHA256 pickle verification
from `scripts/dataset_manifest.json`):
  1. `elijahgalahad/any4hdmi-g1-amass-hard` (22 AMASS hard clips: CMU 90 cartwheels
     90_02/03/04, flips/aerials 90_05/06/07/08, handsprings 90_14/15/19, CMU 49
     gymnastics 49_06/07/08, CMU 85 breakdance 85_05, CMU 88 rolls 88_06/09, etc.)
  2. `elijahgalahad/any4hdmi-g1-extreme-motions` (5 extreme G1 acrobatics clips)
  3. `elijahgalahad/any4hdmi-g1-ground-motions` (43 non-foot ground-contact clips:
     floor rolls, dynamic get-ups, breakdance/ground support transitions)
  4. `ember-lab-berkeley/AMASS_Retargeted_for_G1` (curated kip-up CMU 90_16, MOYO
     Side Crane/Crow hand-balance, Plank/Cobra, ACCAD crawls & lie-to-crouch)
  5. `openhe/g1-retargeted-motions` (ACCAD D6 CartWheel + Kungfu kicks)

Every clip is normalized to 50 Hz, exact mjlab G1 29-DoF joint order, wxyz root
quaternion, zero initial ground penetration, and classified into:
  - `cartwheel_inversion`: genuine hands-on-floor + feet-overhead (> 1.1 m) stunts
  - `aerial_flip_agility`: high-dynamic flips, aerial kicks, extreme leaps (footMax > 1.0 m)
  - `ground_contact_recovery`: floor rolls, crawls, hand-balance, get-ups
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import mujoco
import numpy as np
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.scene import Scene, SceneCfg
from mjlab.terrains import TerrainEntityCfg

from dataset_security import get_hf_endpoint, get_revision, verify_pickle_sha256
from prepare_lafan1 import (
  G1_JOINT_NAMES,
  MOTION_FIELDS,
  _quat_slerp_batch,
  _so3_derivative,
)

HF_BASE = get_hf_endpoint()


def _fetch_json(url: str):
  req = urllib.request.Request(url, headers={"User-Agent": "dynamimic-prep/1.0"})
  with urllib.request.urlopen(req, timeout=30) as r:
    return json.loads(r.read().decode("utf-8"))


def _dl(repo: str, rpath: str, dst: Path, *, allow_unverified_pickle: bool = False) -> Path:
  rev = get_revision(repo)
  dst.parent.mkdir(parents=True, exist_ok=True)
  if not dst.exists() or dst.stat().st_size == 0:
    url = f"{HF_BASE}/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(rpath, safe='/')}"
    req = urllib.request.Request(url, headers={"User-Agent": "dynamimic-prep/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
      dst.write_bytes(r.read())
  if dst.suffix == ".pkl":
    verify_pickle_sha256(repo, rpath, dst, allow_unlisted=allow_unverified_pickle)
  return dst


def _pack_from_qpos(
  root_pos_in: np.ndarray,
  root_quat_wxyz_in: np.ndarray,
  jpos_in: np.ndarray,
  in_fps: float,
  out_fps: float = 50.0,
) -> dict[str, np.ndarray]:
  """Resample (root_pos, root_quat_wxyz, joint_pos) to out_fps and compute velocities."""
  T_in = len(root_pos_in)
  q = root_quat_wxyz_in.astype(np.float64).copy()
  q /= np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
  for t in range(1, T_in):
    if np.dot(q[t], q[t - 1]) < 0.0:
      q[t] = -q[t]

  if abs(in_fps - out_fps) < 1e-3:
    rpos = root_pos_in.astype(np.float64).copy()
    rquat = q
    jpos = jpos_in.astype(np.float64).copy()
  else:
    dur = (T_in - 1) / in_fps
    T_out = int(round(dur * out_fps)) + 1
    times = np.linspace(0.0, T_in - 1, T_out, dtype=np.float64)
    i0 = np.floor(times).astype(np.int64).clip(0, T_in - 2)
    i1 = (i0 + 1).clip(0, T_in - 1)
    a = times - i0
    rpos = (1.0 - a[:, None]) * root_pos_in[i0] + a[:, None] * root_pos_in[i1]
    rquat = _quat_slerp_batch(q[i0], q[i1], a)
    jpos = (1.0 - a[:, None]) * jpos_in[i0] + a[:, None] * jpos_in[i1]

  # Recenter XY start to (0, 0) for clean flat-ground rollouts
  rpos[:, 0] -= rpos[0, 0]
  rpos[:, 1] -= rpos[0, 1]

  dt = 1.0 / out_fps
  return {
    "root_pos_w": rpos.astype(np.float32),
    "root_quat_w": rquat.astype(np.float32),
    "root_lin_vel_w": np.gradient(rpos, dt, axis=0).astype(np.float32),
    "root_ang_vel_w": _so3_derivative(rquat, dt).astype(np.float32),
    "joint_pos": jpos.astype(np.float32),
    "joint_vel": np.gradient(jpos, dt, axis=0).astype(np.float32),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  ws = Path(os.environ.get("DYNAMIMIC_WS", ".")).expanduser()
  parser.add_argument("--raw-dir", type=Path, default=ws / "data" / "extreme_g1_raw")
  parser.add_argument("--amass-dir", type=Path, default=ws / "data" / "amass_g1_raw")
  parser.add_argument("--out-dir", type=Path, default=ws / "data" / "extreme_acrobatics_g1")
  parser.add_argument(
    "--allow-unverified-pickle",
    action="store_true",
    help="Allow loading .pkl files absent from scripts/dataset_manifest.json (not recommended).",
  )
  args = parser.parse_args()

  raw_dir = args.raw_dir
  raw_dir.mkdir(parents=True, exist_ok=True)

  # 1. Discover & download all any4hdmi-g1-{amass-hard, extreme-motions, ground-motions} at pinned revisions
  any4_repos = [
    ("any4hdmi_hard", "elijahgalahad/any4hdmi-g1-amass-hard"),
    ("any4hdmi_ext", "elijahgalahad/any4hdmi-g1-extreme-motions"),
    ("any4hdmi_ground", "elijahgalahad/any4hdmi-g1-ground-motions"),
  ]
  dl_tasks: list[tuple[str, str, Path]] = []
  any4_entries: list[tuple[str, str, Path]] = []
  for tag, repo in any4_repos:
    rev = get_revision(repo)
    info = _fetch_json(f"{HF_BASE}/api/datasets/{repo}/revision/{rev}")
    npzs = sorted(s["rfilename"] for s in info["siblings"] if s["rfilename"].endswith(".npz"))
    for f in npzs:
      dst = raw_dir / tag / f
      dl_tasks.append((repo, f, dst))
      stem = Path(f).stem.replace("_stageii", "").replace("_Skeleton0", "")
      any4_entries.append((f"{tag}_{stem}", repo, dst))

  # 2. Curated openhe cartwheel + kungfu kicks
  openhe_files = [
    ("openhe_ACCAD_D6_CartWheel", "ACCAD_retargeted/D6-_CartWheel_stageii.pkl"),
    ("openhe_kungfu_Roundhouse_kick", "kungfu_retargeted/Roundhouse_kick.pkl"),
    ("openhe_kungfu_Side_kick", "kungfu_retargeted/Side_kick.pkl"),
  ]
  for _cname, rpath in openhe_files:
    dl_tasks.append(("openhe/g1-retargeted-motions", rpath, raw_dir / "openhe" / Path(rpath).name))

  # 3. Curated AMASS_Retargeted_for_G1 high-value non-foot / kip-up / crow-pose clips
  amass_curated = [
    ("amass_CMU_90_16_kipup", "g1/CMU/90/90_16_poses_120_jpos.npz"),
    ("amass_MOYO_Side_Crane_Crow", "g1/MOYO_smplh_gendered/train/220923/03596/220923_yogi_body_hands_03596_Side_Crane_Crow_Pose_or_Parsva_Bakasana_-c_stageii_60_jpos.npz"),
    ("amass_MOYO_Crane_Crow", "g1/MOYO_smplh_gendered/train/220923/03596/220923_yogi_body_hands_03596_Crane_Crow_Pose_or_Bakasana_-a_stageii_60_jpos.npz"),
    ("amass_MOYO_Plank", "g1/MOYO_smplh_gendered/train/220923/03596/220923_yogi_body_hands_03596_Plank_Pose_or_Kumbhakasana_-a_stageii_60_jpos.npz"),
    ("amass_MOYO_Cobra", "g1/MOYO_smplh_gendered/train/220923/03596/220923_yogi_body_hands_03596_Cobra_Pose_or_Bhujangasana_-a_stageii_60_jpos.npz"),
    ("amass_ACCAD_CrawlForward", "g1/ACCAD/Female1General_c3d/A11-crawlforward_poses_120_jpos.npz"),
    ("amass_ACCAD_LieToCrouch", "g1/ACCAD/Female1General_c3d/A10-lietocrouch_poses_120_jpos.npz"),
    ("amass_ACCAD_CrouchToLie", "g1/ACCAD/Female1General_c3d/A8-crouchtolie_poses_120_jpos.npz"),
    ("amass_CMU_88_11_acro", "g1/CMU/88/88_11_poses_60_jpos.npz"),
  ]
  for _, rpath in amass_curated:
    dl_tasks.append(("ember-lab-berkeley/AMASS_Retargeted_for_G1", rpath, args.amass_dir / rpath))

  missing = [t for t in dl_tasks if not t[2].exists() or t[2].stat().st_size == 0]
  if missing:
    print(f"[ExtremeG1] Downloading {len(missing)} clips in parallel from {HF_BASE}...")
    with ThreadPoolExecutor(max_workers=12) as ex:
      list(ex.map(lambda t: _dl(*t, allow_unverified_pickle=args.allow_unverified_pickle), missing))

  # Build CPU G1 model for exact FK alignment, penetration check, and categorization
  scene = Scene(
    SceneCfg(num_envs=1, entities={"robot": get_g1_robot_cfg()}, terrain=TerrainEntityCfg(terrain_type="plane")),
    device="cpu",
  )
  mj_m = scene.compile()
  mj_d = mujoco.MjData(mj_m)
  lw_id = mj_m.body("robot/left_wrist_yaw_link").id
  rw_id = mj_m.body("robot/right_wrist_yaw_link").id
  la_id = mj_m.body("robot/left_ankle_roll_link").id
  ra_id = mj_m.body("robot/right_ankle_roll_link").id
  lk_id = mj_m.body("robot/left_knee_link").id
  rk_id = mj_m.body("robot/right_knee_link").id
  pelv_id = mj_m.body("robot/pelvis").id
  # All robot bodies (exclude world=0) for penetration audit
  robot_body_ids = [i for i in range(1, mj_m.nbody)]

  raw_clips: list[tuple[str, str, dict[str, np.ndarray]]] = []

  # Load any4hdmi clips (native 50 Hz, [pos(3), quat_wxyz(4), qj(29)])
  for cname, repo, p in any4_entries:
    q = np.load(p)["qpos"]
    if q.shape[1] != 36 or len(q) < 40 or not np.isfinite(q).all():
      continue
    raw_clips.append((cname, repo, _pack_from_qpos(q[:, 0:3], q[:, 3:7], q[:, 7:36], in_fps=50.0)))

  # Load openhe clips (SHA256-verified against scripts/dataset_manifest.json before joblib.load;
  # note SHA256 confirms byte identity with our audited snapshot, not pickle sandboxing)
  for _cname, rpath in openhe_files:
    p = raw_dir / "openhe" / Path(rpath).name
    verify_pickle_sha256(
      "openhe/g1-retargeted-motions",
      rpath,
      p,
      allow_unlisted=args.allow_unverified_pickle,
    )
    try:
      obj = joblib.load(p)
      entry = next(iter(obj.values())) if isinstance(obj, dict) and "dof" not in obj else obj
      rpos = np.asarray(entry["root_trans_offset"], dtype=np.float64)
      rrot = np.asarray(entry["root_rot"], dtype=np.float64)
      dof = np.asarray(entry["dof"], dtype=np.float64)
      fps = float(entry.get("fps", 30.0))
      if dof.shape[1] != 29 or not np.isfinite(dof).all():
        continue
      # Detect xyzw vs wxyz via frame-0 upright FK
      best_q = None
      best_score = 1e9
      for q_cand in (rrot, np.stack([rrot[:, 3], rrot[:, 0], rrot[:, 1], rrot[:, 2]], axis=-1)):
        mj_d.qpos[0:3] = rpos[0]
        mj_d.qpos[3:7] = q_cand[0]
        mj_d.qpos[7:36] = dof[0]
        mujoco.mj_kinematics(mj_m, mj_d)
        sc = abs(mj_d.xpos[la_id, 2] - 0.04) + abs(mj_d.xpos[ra_id, 2] - 0.04)
        if sc < best_score:
          best_score, best_q = sc, q_cand
      assert best_q is not None
      raw_clips.append((cname, "openhe/g1-retargeted-motions", _pack_from_qpos(rpos, best_q, dof, in_fps=fps)))
    except Exception as e:
      print(f"  [WARN] Skipping {cname}: {e}")

  # Load curated AMASS_Retargeted_for_G1 clips
  for cname, rpath in amass_curated:
    p = args.amass_dir / rpath
    if not p.exists():
      continue
    d = np.load(p)
    bpos = d["body_positions"]
    brot = d["body_rotations"]
    dof = d["dof_positions"]
    fps = float(d["fps"][0]) if d["fps"].ndim > 0 else float(d["fps"])
    if dof.shape[1] != 29 or not np.isfinite(dof).all():
      continue
    # Auto-detect wxyz vs xyzw via exact FK comparison against stored body_positions!
    q_a = brot[:, 0]
    q_b = np.stack([brot[:, 0, 3], brot[:, 0, 0], brot[:, 0, 1], brot[:, 0, 2]], axis=-1)
    errs = []
    for qc in (q_a, q_b):
      mj_d.qpos[0:3] = bpos[0, 0]
      mj_d.qpos[3:7] = qc[0]
      mj_d.qpos[7:36] = dof[0]
      mujoco.mj_kinematics(mj_m, mj_d)
      # Compare ankle pos vs stored ankle pos
      bnames = list(d["body_names"])
      err = np.linalg.norm(mj_d.xpos[la_id] - bpos[0, bnames.index("left_ankle_roll_link")])
      errs.append(float(err))
    best_q = q_a if errs[0] <= errs[1] else q_b
    raw_clips.append((cname, "ember-lab-berkeley/AMASS_Retargeted_for_G1", _pack_from_qpos(bpos[:, 0], best_q, dof, in_fps=fps)))

  # Audit, ground-align, and categorize every clip
  clips_out: list[dict[str, np.ndarray]] = []
  motion_names: list[str] = []
  clip_meta: list[dict] = []
  cur_frame = 0

  for cname, src_repo, c in raw_clips:
    T = len(c["root_pos_w"])
    # Check frame-0 and global minimum foot/body clearance to prevent initial floor penetration
    mj_d.qpos[0:3] = c["root_pos_w"][0]
    mj_d.qpos[3:7] = c["root_quat_w"][0]
    mj_d.qpos[7:36] = c["joint_pos"][0]
    mujoco.mj_kinematics(mj_m, mj_d)
    f0_min_ank = min(float(mj_d.xpos[la_id, 2]), float(mj_d.xpos[ra_id, 2]))
    f0_min_hand = min(float(mj_d.xpos[lw_id, 2]), float(mj_d.xpos[rw_id, 2]))
    f0_min_body = min(float(mj_d.xpos[bid, 2]) for bid in robot_body_ids)
    # Foot sole is ~0.036 m below ankle_roll_link origin
    init_pen = min(f0_min_ank - 0.036, f0_min_hand - 0.035, f0_min_body - 0.025)
    z_lift = 0.0
    if init_pen < -0.005:
      z_lift = float(-init_pen + 0.002)
      c["root_pos_w"][:, 2] += z_lift

    # Compute full kinematic stats
    hzs, fzs, kzs, up_zs = [], [], [], []
    for t in range(0, T, 2):
      mj_d.qpos[0:3] = c["root_pos_w"][t]
      mj_d.qpos[3:7] = c["root_quat_w"][t]
      mj_d.qpos[7:36] = c["joint_pos"][t]
      mujoco.mj_kinematics(mj_m, mj_d)
      # True world up-vector of pelvis from xmat[:, 2]!
      up_zs.append(float(mj_d.xmat[pelv_id].reshape(3, 3)[2, 2]))
      hzs.append(min(float(mj_d.xpos[lw_id, 2]), float(mj_d.xpos[rw_id, 2])))
      fzs.append(max(float(mj_d.xpos[la_id, 2]), float(mj_d.xpos[ra_id, 2])))
      kzs.append(min(float(mj_d.xpos[lk_id, 2]), float(mj_d.xpos[rk_id, 2])))
    hzs_a, fzs_a, up_a = np.array(hzs), np.array(fzs), np.array(up_zs)
    hd = hzs_a < 0.28
    foot_at_hand = float(fzs_a[hd].max()) if hd.any() else 0.0
    foot_max = float(fzs_a.max())
    min_up = float(up_a.min())
    hand_min = float(hzs_a.min())

    # Categorize cleanly
    if (foot_at_hand > 1.05 and hand_min < 0.25) or ("cartwheel" in cname.lower()) or (min_up < -0.35 and hand_min < 0.25):
      category = "cartwheel_inversion"
    elif foot_max > 1.0 or min_up < -0.35:
      category = "aerial_flip_agility"
    else:
      category = "ground_contact_recovery"

    clips_out.append(c)
    motion_names.append(cname)
    clip_meta.append(
      {
        "name": cname,
        "source_repo": src_repo,
        "category": category,
        "start": cur_frame,
        "end": cur_frame + T,
        "num_frames": T,
        "duration_s": round(T / 50.0, 2),
        "pelvis_up_min": round(min_up, 3),
        "hand_min_z_m": round(hand_min, 3),
        "foot_at_hand_down_m": round(foot_at_hand, 3),
        "foot_max_z_m": round(foot_max, 3),
        "z_lift_m": round(z_lift, 4),
      }
    )
    cur_frame += T

  out = args.out_dir
  out.mkdir(parents=True, exist_ok=True)
  for k in MOTION_FIELDS:
    np.save(out / f"{k}.npy", np.concatenate([c[k] for c in clips_out], axis=0))
  np.save(out / "fps.npy", np.array(50.0, dtype=np.float32))
  np.save(out / "motion_ends.npy", np.array([c["end"] for c in clip_meta], dtype=np.int64))
  (out / "joint_names.json").write_text(json.dumps(G1_JOINT_NAMES, indent=2))
  (out / "motion_names.json").write_text(json.dumps(motion_names, indent=2))

  cat_counts: dict[str, int] = {}
  for c in clip_meta:
    cat_counts[c["category"]] = cat_counts.get(c["category"], 0) + 1
  meta = {
    "dataset": "extreme_acrobatics_g1",
    "fps": 50.0,
    "num_clips": len(clip_meta),
    "total_frames": cur_frame,
    "total_duration_s": round(cur_frame / 50.0, 1),
    "category_counts": cat_counts,
    "clips": clip_meta,
    "segments": [],
  }
  (out / "benchmark_meta.json").write_text(json.dumps(meta, indent=2))

  print(
    f"[ExtremeG1] DONE! {len(clip_meta)} clips ({cur_frame / 50.0 / 60.0:.1f} min), "
    f"categories={cat_counts}, saved to {out}"
  )
  cw = [c for c in clip_meta if c["category"] == "cartwheel_inversion"]
  print(f"  Cartwheel & inversion clips ({len(cw)}):")
  for c in sorted(cw, key=lambda x: x["foot_at_hand_down_m"], reverse=True)[:15]:
    print(
      f"    {c['name']:38s} | {c['duration_s']:4.1f}s | up_min={c['pelvis_up_min']:+.2f} "
      f"| hand_z={c['hand_min_z_m']:.2f} | foot@hand={c['foot_at_hand_down_m']:.2f}"
    )


if __name__ == "__main__":
  main()
