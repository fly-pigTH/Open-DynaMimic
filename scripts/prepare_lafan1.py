"""Download, convert (30 Hz CSV -> 50 Hz NPZ), pack, and analyze LAFAN1 G1 motions.

Downloads all 40 Unitree G1 retargeted LAFAN1 sequences from Hugging Face
(`lvhaidong/LAFAN1_Retargeting_Dataset`, using HF_ENDPOINT mirror when set),
interpolates them from 30 Hz to 50 Hz using exact SLERP + central SO(3)
derivatives (matching `mjlab.scripts.csv_to_npz`), packs them into a single
directory readable by `mjlab`'s `MotionLoader`, and computes per-clip & 10-second
segment metadata (non-foot contact detection + motion intensity grouping as in
DynaMimic Sec. 4.2 / Table 2).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import urllib.request
from pathlib import Path

import numpy as np
import torch

from dataset_security import get_hf_endpoint, get_revision

LAFAN_REPO = "lvhaidong/LAFAN1_Retargeting_Dataset"

G1_JOINT_NAMES = [
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
]

MOTION_FIELDS = (
  "root_pos_w",
  "root_quat_w",
  "root_lin_vel_w",
  "root_ang_vel_w",
  "joint_pos",
  "joint_vel",
)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
  bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
  return np.stack(
    [
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ],
    axis=-1,
  )


def _quat_conj(q: np.ndarray) -> np.ndarray:
  out = q.copy()
  out[..., 1:] *= -1.0
  return out


def _quat_slerp_batch(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
  """Vectorized shortest-path SLERP for wxyz unit quaternions."""
  q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True).clip(min=1e-12)
  q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True).clip(min=1e-12)
  dot = np.sum(q0 * q1, axis=-1, keepdims=True)
  q1 = np.where(dot < 0.0, -q1, q1)
  dot = np.abs(dot).clip(0.0, 1.0)
  t = t[..., None]
  linear = (1.0 - t) * q0 + t * q1
  linear = linear / np.linalg.norm(linear, axis=-1, keepdims=True).clip(min=1e-12)
  theta = np.arccos(dot.clip(0.0, 1.0 - 1e-7))
  sin_theta = np.sin(theta).clip(min=1e-7)
  w0 = np.sin((1.0 - t) * theta) / sin_theta
  w1 = np.sin(t * theta) / sin_theta
  slerped = w0 * q0 + w1 * q1
  slerped = slerped / np.linalg.norm(slerped, axis=-1, keepdims=True).clip(min=1e-12)
  return np.where(dot > 0.9995, linear, slerped)


def _so3_derivative(quats: np.ndarray, dt: float) -> np.ndarray:
  q_prev, q_next = quats[:-2], quats[2:]
  q_rel = _quat_mul(q_next, _quat_conj(q_prev))
  # Ensure shortest-arc hemisphere w >= 0
  q_rel = np.where(q_rel[..., 0:1] < 0.0, -q_rel, q_rel)
  v = q_rel[..., 1:]
  v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
  angle = 2.0 * np.arctan2(v_norm, q_rel[..., 0:1].clip(min=1e-12))
  scale = np.where(v_norm > 1e-8, angle / np.where(v_norm > 1e-8, v_norm, 1.0), 2.0)
  omega = (v * scale) / (2.0 * dt)
  return np.concatenate([omega[:1], omega, omega[-1:]], axis=0)


def convert_csv_to_clip(
  csv_path: Path, input_fps: float = 30.0, output_fps: float = 50.0
) -> dict[str, np.ndarray]:
  raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
  if raw.shape[1] != 7 + len(G1_JOINT_NAMES):
    raise ValueError(
      f"{csv_path}: expected {7 + len(G1_JOINT_NAMES)} cols, got {raw.shape[1]}"
    )
  pos_in = raw[:, :3]
  quat_in = raw[:, 3:7][:, [3, 0, 1, 2]]  # xyzw -> wxyz
  q_in = raw[:, 7:]

  n_in = raw.shape[0]
  duration = (n_in - 1) / input_fps
  output_dt = 1.0 / output_fps
  n_out = math.floor(duration / output_dt + 1e-6) + 1
  times = np.arange(n_out, dtype=np.float64) * output_dt
  phase = times / duration
  idx0 = np.floor(phase * (n_in - 1)).astype(np.int64)
  idx1 = np.minimum(idx0 + 1, n_in - 1)
  blend = phase * (n_in - 1) - idx0

  root_pos = (1.0 - blend[:, None]) * pos_in[idx0] + blend[:, None] * pos_in[idx1]
  root_quat = _quat_slerp_batch(quat_in[idx0], quat_in[idx1], blend)
  joint_pos = (1.0 - blend[:, None]) * q_in[idx0] + blend[:, None] * q_in[idx1]

  root_lin_vel = np.gradient(root_pos, output_dt, axis=0)
  joint_vel = np.gradient(joint_pos, output_dt, axis=0)
  root_ang_vel = _so3_derivative(root_quat, output_dt)

  return {
    "fps": np.array([output_fps], dtype=np.float32),
    "joint_names": np.array(G1_JOINT_NAMES),
    "root_pos_w": root_pos.astype(np.float32),
    "root_quat_w": root_quat.astype(np.float32),
    "root_lin_vel_w": root_lin_vel.astype(np.float32),
    "root_ang_vel_w": root_ang_vel.astype(np.float32),
    "joint_pos": joint_pos.astype(np.float32),
    "joint_vel": joint_vel.astype(np.float32),
  }


def download_lafan1_csvs(raw_dir: Path, hf_endpoint: str, max_workers: int = 8) -> list[Path]:
  raw_dir.mkdir(parents=True, exist_ok=True)
  rev = get_revision(LAFAN_REPO)
  api_url = f"{hf_endpoint.rstrip('/')}/api/datasets/{LAFAN_REPO}/tree/{rev}/g1"
  req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
  with urllib.request.urlopen(req, timeout=30) as r:
    entries = json.loads(r.read().decode())
  csv_entries = sorted(
    [e for e in entries if e["path"].endswith(".csv")], key=lambda e: e["path"]
  )
  print(f"[INFO] Found {len(csv_entries)} LAFAN1 G1 CSV files at {api_url}")

  def _fetch(entry: dict) -> Path:
    rel_path = entry["path"]
    fname = Path(rel_path).name
    dst = raw_dir / fname
    if dst.exists() and dst.stat().st_size == entry["size"]:
      return dst
    url = f"{hf_endpoint.rstrip('/')}/datasets/{LAFAN_REPO}/resolve/{rev}/{rel_path}"
    req_f = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dst.with_suffix(".tmp")
    with urllib.request.urlopen(req_f, timeout=60) as resp, open(tmp, "wb") as fh:
      fh.write(resp.read())
    tmp.replace(dst)
    return dst

  with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
    paths = list(pool.map(_fetch, csv_entries))
  print(f"[INFO] Downloaded/verified {len(paths)} CSVs in {raw_dir}")
  return sorted(paths)


def build_segment_metadata(packed_dir: Path, fps: float = 50.0) -> None:
  """Compute 10s segment breakdown & contact/intensity metadata (DynaMimic Sec. 4.2)."""
  from mjlab.asset_zoo.robots import get_g1_robot_cfg
  from mjlab.entity import Entity
  from mjlab.utils.forward_kinematics import ForwardKinematics

  root_pos = torch.from_numpy(np.load(packed_dir / "root_pos_w.npy"))
  root_quat = torch.from_numpy(np.load(packed_dir / "root_quat_w.npy"))
  root_lin_vel = torch.from_numpy(np.load(packed_dir / "root_lin_vel_w.npy"))
  root_ang_vel = torch.from_numpy(np.load(packed_dir / "root_ang_vel_w.npy"))
  joint_pos = torch.from_numpy(np.load(packed_dir / "joint_pos.npy"))
  joint_vel = torch.from_numpy(np.load(packed_dir / "joint_vel.npy"))
  motion_ends = np.load(packed_dir / "motion_ends.npy").tolist()
  motion_names = json.loads((packed_dir / "motion_names.json").read_text())

  robot = Entity(get_g1_robot_cfg())
  mj_model = robot.spec.compile()
  body_names = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
  ]
  body_ids = torch.tensor(
    [mj_model.body(name).id for name in robot.body_names], dtype=torch.long
  )
  joint_q_adr = torch.tensor(
    [mj_model.joint(name).qposadr[0] for name in robot.joint_names], dtype=torch.long
  )
  tracked_rows = torch.tensor(
    [robot.body_names.index(name) for name in body_names], dtype=torch.long
  )
  fk = ForwardKinematics(mj_model, body_ids, joint_q_adr, tracked_rows)

  non_foot_idx = [
    i for i, n in enumerate(body_names) if "ankle" not in n
  ]

  seg_len = int(round(10.0 * fps))
  segments = []
  clip_meta = []
  start = 0
  for clip_idx, (name, end) in enumerate(zip(motion_names, motion_ends, strict=True)):
    length = end - start
    # Evaluate FK in chunks for memory efficiency
    pos_w, _, lin_vel_w, _ = fk(
      root_pos[start:end],
      root_quat[start:end],
      joint_pos[start:end],
      root_lin_vel[start:end],
      root_ang_vel[start:end],
      joint_vel[start:end],
    )
    non_foot_min_z = float(pos_w[:, non_foot_idx, 2].min().item())
    mean_speed = float(torch.linalg.norm(lin_vel_w, dim=-1).mean().item())
    clip_meta.append(
      {
        "clip_idx": clip_idx,
        "name": name,
        "start": int(start),
        "end": int(end),
        "frames": int(length),
        "duration_s": round(length / fps, 2),
        "non_foot_min_z": round(non_foot_min_z, 4),
        "mean_link_speed": round(mean_speed, 4),
      }
    )
    for seg_off in range(0, length, seg_len):
      s0 = start + seg_off
      s1 = min(start + seg_off + seg_len, end)
      if s1 - s0 < 25:  # skip tiny <0.5s tail
        continue
      sub_pos = pos_w[seg_off : seg_off + (s1 - s0)]
      sub_vel = lin_vel_w[seg_off : seg_off + (s1 - s0)]
      min_nf_z = float(sub_pos[:, non_foot_idx, 2].min().item())
      intensity = float(torch.linalg.norm(sub_vel, dim=-1).mean().item())
      segments.append(
        {
          "clip_name": name,
          "start": int(s0),
          "end": int(s1),
          "frames": int(s1 - s0),
          "non_foot_contact": min_nf_z < 0.25,
          "non_foot_min_z": round(min_nf_z, 4),
          "intensity": round(intensity, 4),
        }
      )
    start = end

  median_intensity = float(np.median([s["intensity"] for s in segments]))
  for seg in segments:
    seg["high_intensity"] = seg["intensity"] >= median_intensity

  summary = {
    "num_clips": len(clip_meta),
    "total_frames": int(motion_ends[-1]),
    "total_hours": round(motion_ends[-1] / fps / 3600.0, 3),
    "num_segments": len(segments),
    "median_intensity": round(median_intensity, 4),
    "group_counts": {
      "no_nf_low": sum(
        not s["non_foot_contact"] and not s["high_intensity"] for s in segments
      ),
      "no_nf_high": sum(
        not s["non_foot_contact"] and s["high_intensity"] for s in segments
      ),
      "nf_low": sum(
        s["non_foot_contact"] and not s["high_intensity"] for s in segments
      ),
      "nf_high": sum(
        s["non_foot_contact"] and s["high_intensity"] for s in segments
      ),
    },
    "clips": clip_meta,
    "segments": segments,
  }
  meta_path = packed_dir / "benchmark_meta.json"
  meta_path.write_text(json.dumps(summary, indent=2))
  print(
    f"[INFO] Wrote {meta_path}: {summary['num_clips']} clips "
    f"({summary['total_hours']} h), {summary['num_segments']} 10s segments, "
    f"groups={summary['group_counts']}"
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--data-dir",
    type=Path,
    default=Path(os.environ.get("DYNAMIMIC_WS", ".")) / "data" / "lafan1_g1",
  )
  parser.add_argument(
    "--hf-endpoint",
    type=str,
    default=get_hf_endpoint(),
  )
  parser.add_argument("--input-fps", type=float, default=30.0)
  parser.add_argument("--output-fps", type=float, default=50.0)
  parser.add_argument("--skip-meta", action="store_true")
  args = parser.parse_args()

  raw_dir = args.data_dir / "raw_csv"
  npz_dir = args.data_dir / "npz_50hz"
  packed_dir = args.data_dir / "packed"
  npz_dir.mkdir(parents=True, exist_ok=True)
  packed_dir.mkdir(parents=True, exist_ok=True)

  csv_paths = download_lafan1_csvs(raw_dir, args.hf_endpoint)
  clips = []
  names = []
  for csv_path in csv_paths:
    stem = csv_path.stem
    npz_path = npz_dir / f"{stem}.npz"
    if npz_path.exists():
      with np.load(npz_path) as d:
        clip = {k: d[k] for k in d.files}
    else:
      clip = convert_csv_to_clip(csv_path, args.input_fps, args.output_fps)
      np.savez(npz_path, **clip)
    clips.append(clip)
    names.append(stem)

  lengths = [len(c["joint_pos"]) for c in clips]
  (packed_dir / "joint_names.json").write_text(json.dumps(G1_JOINT_NAMES))
  (packed_dir / "motion_names.json").write_text(json.dumps(names))
  np.save(packed_dir / "fps.npy", np.array([args.output_fps], dtype=np.float32))
  np.save(packed_dir / "motion_ends.npy", np.cumsum(lengths, dtype=np.int64))
  for field in MOTION_FIELDS:
    np.save(
      packed_dir / f"{field}.npy",
      np.concatenate([c[field] for c in clips], axis=0),
    )
  total_frames = sum(lengths)
  print(
    f"[INFO] Packed {len(clips)} LAFAN1 G1 clips ({total_frames} frames, "
    f"{total_frames / args.output_fps / 3600.0:.2f} h) into {packed_dir}"
  )

  if not args.skip_meta:
    build_segment_metadata(packed_dir, fps=args.output_fps)


if __name__ == "__main__":
  main()
