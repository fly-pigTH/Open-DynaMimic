"""Plot training curves (Fig. 3 style) and compile benchmark tables from run artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_jsonl(path: Path) -> list[dict]:
  rows = []
  if not path.exists():
    return rows
  for line in path.read_text().splitlines():
    line = line.strip()
    if line:
      rows.append(json.loads(line))
  return rows


def smooth(vals: np.ndarray, window: int = 5) -> np.ndarray:
  if len(vals) < window:
    return vals
  kernel = np.ones(window) / window
  return np.convolve(vals, kernel, mode="same")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--runs", nargs="+", required=True, help="label=path pairs")
  parser.add_argument("--out-dir", type=Path, required=True)
  parser.add_argument("--title", type=str, default="DynaMimic vs SuperMimic on LAFAN1 (G1)")
  args = parser.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)

  colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
  for idx, spec in enumerate(args.runs):
    label, path_str = spec.split("=", 1)
    run_dir = Path(path_str)
    rows = load_jsonl(run_dir / "metrics.jsonl")
    if not rows:
      continue
    steps = np.array([r["env_step"] for r in rows], dtype=np.float64) / 1000.0
    wm_loss = np.array([r.get("Loss/state", np.nan) for r in rows], dtype=np.float64)
    pol_rew = np.array([r.get("Policy/reward", np.nan) for r in rows], dtype=np.float64)
    ep_rew = np.array([r.get("Train/mean_reward", np.nan) for r in rows], dtype=np.float64)
    c = colors[idx % len(colors)]

    mask = np.isfinite(wm_loss)
    if mask.any():
      axes[0].plot(steps[mask], wm_loss[mask], label=label, color=c, alpha=0.85, linewidth=1.6)
    mask = np.isfinite(pol_rew)
    if mask.any():
      axes[1].plot(steps[mask], pol_rew[mask], label=label, color=c, alpha=0.85, linewidth=1.6)
    mask = np.isfinite(ep_rew)
    if mask.any():
      axes[2].plot(steps[mask], ep_rew[mask], label=label, color=c, alpha=0.85, linewidth=1.6)

  axes[0].set_title("World Model State Loss (↓)")
  axes[0].set_xlabel("Training steps (×1,000)")
  axes[0].set_ylabel("Normalized State MSE")
  axes[0].set_yscale("log")
  axes[0].grid(True, alpha=0.3)
  axes[0].legend(fontsize=8)

  axes[1].set_title("Imagined Policy Reward (↑)")
  axes[1].set_xlabel("Training steps (×1,000)")
  axes[1].set_ylabel("Per-step reward")
  axes[1].grid(True, alpha=0.3)
  axes[1].legend(fontsize=8)

  axes[2].set_title("Simulator Mean Episode Return (↑)")
  axes[2].set_xlabel("Training steps (×1,000)")
  axes[2].set_ylabel("Episode return")
  axes[2].grid(True, alpha=0.3)
  axes[2].legend(fontsize=8)

  fig.suptitle(args.title, fontsize=12)
  fig.tight_layout()
  out_png = args.out_dir / "training_curves.png"
  fig.savefig(out_png)
  print(f"[INFO] Saved {out_png}")


if __name__ == "__main__":
  main()
