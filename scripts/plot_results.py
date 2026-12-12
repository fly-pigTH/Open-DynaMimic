"""Generate DynaMimic reproduction plots (Fig. 3, Table 2/5 groups, Terrain) & markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
  "SuperMimic": "#1f77b4",
  "DynaMimic": "#d62728",
  "DynaMimic w/o contact": "#ff7f0e",
  "DynaMimic w/o contact supervision": "#ff7f0e",
  "SuperMimic w/ links": "#2ca02c",
  "DynaMimic w/o FD": "#9467bd",
  "SuperMimic (blind)": "#7f7f7f",
  "SuperMimic w/ Terrain": "#1f77b4",
  "DynaMimic w/ Terrain": "#d62728",
}


def load_jsonl(path: Path) -> list[dict]:
  rows = []
  if not path.exists():
    return rows
  for line in path.read_text().splitlines():
    line = line.strip()
    if line:
      rows.append(json.loads(line))
  return rows


def _color_for(label: str, idx: int) -> str:
  fallback = ["#1f77b4", "#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
  return PALETTE.get(label, fallback[idx % len(fallback)])


def plot_training_curves(run_specs: list[tuple[str, Path]], out_dir: Path, title: str, fname: str) -> None:
  fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=160)
  for idx, (label, run_dir) in enumerate(run_specs):
    rows = load_jsonl(run_dir / "metrics.jsonl")
    if not rows:
      continue
    steps = np.array([r["env_step"] for r in rows], dtype=np.float64) / 1000.0
    wm_loss = np.array([r.get("Loss/state", np.nan) for r in rows], dtype=np.float64)
    pol_rew = np.array([r.get("Policy/reward", np.nan) for r in rows], dtype=np.float64)
    ep_rew = np.array([r.get("Train/mean_reward", np.nan) for r in rows], dtype=np.float64)
    c = _color_for(label, idx)
    lw = 2.1 if "DynaMimic" in label and "w/o" not in label else 1.5

    for ax, arr in zip(axes, (wm_loss, pol_rew, ep_rew), strict=True):
      m = np.isfinite(arr)
      if m.any():
        ax.plot(steps[m], arr[m], label=label, color=c, alpha=0.9, linewidth=lw)

  axes[0].set_title("Online World Model State Loss (↓)")
  axes[0].set_xlabel("Training steps (×1,000)")
  axes[0].set_ylabel("Normalized State MSE")
  axes[0].set_yscale("log")
  axes[1].set_title("Imagined Policy Reward (↑)")
  axes[1].set_xlabel("Training steps (×1,000)")
  axes[1].set_ylabel("Per-step reward")
  axes[2].set_title("Simulator Mean Episode Return (↑)")
  axes[2].set_xlabel("Training steps (×1,000)")
  axes[2].set_ylabel("Mean episode return")
  for ax in axes:
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
  fig.suptitle(title, fontsize=12, fontweight="bold")
  fig.tight_layout()
  out = out_dir / fname
  fig.savefig(out)
  plt.close(fig)
  print(f"[PLOT] Saved {out}")


def plot_fig3_milestones(eval_specs: list[tuple[str, Path]], out_dir: Path, title: str, fname: str) -> None:
  """Reproduce DynaMimic Fig. 3: deterministic open-loop WM MSE & Ret. vs checkpoints."""
  fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=160)
  any_data = False
  for idx, (label, eval_path) in enumerate(eval_specs):
    if not eval_path.exists():
      continue
    data = json.loads(eval_path.read_text())
    ms = data.get("milestones", [])
    if not ms:
      continue
    any_data = True
    steps = np.array([m["step"] for m in ms], dtype=np.float64) / 1000.0
    wm_mse = np.array([m["full_clips"]["wm_mse"] for m in ms], dtype=np.float64)
    ret = np.array([m["full_clips"]["ret"] for m in ms], dtype=np.float64)
    mpjpe = np.array([m["full_clips"]["mpjpe_mm"] for m in ms], dtype=np.float64)
    c = _color_for(label, idx)
    lw = 2.2 if label == "DynaMimic" else 1.6
    marker = "o" if "DynaMimic" in label else "s"

    axes[0].plot(steps, wm_mse, label=label, color=c, marker=marker, linewidth=lw, markersize=5)
    axes[1].plot(steps, ret, label=label, color=c, marker=marker, linewidth=lw, markersize=5)
    axes[2].plot(steps, mpjpe, label=label, color=c, marker=marker, linewidth=lw, markersize=5)

  if not any_data:
    plt.close(fig)
    return

  axes[0].set_title("(a) 7-Step Open-Loop WM MSE (↓)")
  axes[0].set_ylabel("Normalized State MSE")
  axes[1].set_title("(b) Normalized Return (↑)")
  axes[1].set_ylabel("Normalized Return")
  axes[2].set_title("(c) World-Frame MPJPE (↓)")
  axes[2].set_ylabel("MPJPE (mm)")
  for ax in axes:
    ax.set_xlabel("Training steps (×1,000)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
  fig.suptitle(title, fontsize=12, fontweight="bold")
  fig.tight_layout()
  out = out_dir / fname
  fig.savefig(out)
  plt.close(fig)
  print(f"[PLOT] Saved {out}")


def plot_contact_groups(eval_specs: list[tuple[str, Path]], out_dir: Path, fname: str) -> None:
  """Grouped bar chart for DynaMimic Table 2 / Table 5 (non-foot contact x intensity)."""
  groups = [
    ("no_nf_low", "No NF\nLow Int."),
    ("no_nf_high", "No NF\nHigh Int."),
    ("nf_low", "Non-Foot\nLow Int."),
    ("nf_high", "Non-Foot\nHigh Int."),
  ]
  loaded = []
  for label, p in eval_specs:
    if p.exists():
      d = json.loads(p.read_text())
      bg = d.get("final", {}).get("segments_by_group")
      if bg:
        loaded.append((label, bg))
  if not loaded:
    return

  fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=160)
  x = np.arange(len(groups))
  n_m = len(loaded)
  w = 0.78 / max(n_m, 1)

  metrics = [
    ("ret", "Normalized Return (↑)"),
    ("mpjpe_mm", "World MPJPE (mm ↓)"),
    ("wm_mse", "7-Step WM MSE (↓)"),
  ]
  handles, labels = [], []
  for idx_ax, (ax, (mkey, mtitle)) in enumerate(zip(axes, metrics, strict=True)):
    for i, (label, bg) in enumerate(loaded):
      vals = [bg[gkey][mkey] for gkey, _ in groups]
      offset = (i - 0.5 * (n_m - 1)) * w
      bar = ax.bar(x + offset, vals, width=w, label=label, color=_color_for(label, i), alpha=0.92)
      if idx_ax == 0:
        handles.append(bar[0])
        labels.append(label)
    ax.set_xticks(x)
    ax.set_xticklabels([glabel for _, glabel in groups], fontsize=8.5)
    ax.set_title(mtitle)
    ax.grid(True, axis="y", alpha=0.3)
    if mkey == "ret":
      ax.set_ylim(0.85, 0.96)

  fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=len(labels), fontsize=8.5, frameon=True)
  fig.suptitle("LAFAN1 10-Second Segment Analysis by Contact Type × Motion Intensity (Table 2 / 5)", fontsize=11.5, fontweight="bold", y=0.995)
  fig.tight_layout(rect=(0, 0, 1, 0.87))
  out = out_dir / fname
  fig.savefig(out)
  plt.close(fig)
  print(f"[PLOT] Saved {out}")


def write_summary_markdown(
  lafan_evals: list[tuple[str, Path]],
  terrain_evals: list[tuple[str, Path]],
  out_path: Path,
) -> None:
  lines = ["# DynaMimic Reproduction — Quantitative Benchmark Summary", ""]

  if lafan_evals:
    lines += [
      "## 1. LAFAN1 Full Sequences (40 Clips, 2.45 h — Paper Table 1 Counterpart)",
      "",
      "| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |",
      "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, p in lafan_evals:
      if not p.exists():
        continue
      s = json.loads(p.read_text())["final"]["full_clips"]
      lines.append(
        f"| {label} | {s['ret']:.4f} | {s['completion_rate']*100:.1f}% | "
        f"{s['mpjpe_mm']:.2f} | {s['rel_mpjpe_mm']:.2f} | {s['vel_mm_frame']:.3f} | "
        f"{s['acc_mm_frame2']:.3f} | {s['wm_mse']:.6f} |"
      )
    lines.append("")

    # Table 2 / Table 5: 10-second segments
    lines += [
      "## 2. LAFAN1 10-Second Segments by Contact × Intensity (902 Segments — Paper Tables 2 & 5 Counterpart)",
      "",
    ]
    group_titles = [
      ("overall", "All 902 Segments (Overall)"),
      ("no_nf_low", "No Non-Foot Contact, Lower Intensity (283 segs)"),
      ("no_nf_high", "No Non-Foot Contact, Higher Intensity (120 segs)"),
      ("nf_low", "Detected Non-Foot Contact, Lower Intensity (168 segs)"),
      ("nf_high", "Detected Non-Foot Contact, Higher Intensity (331 segs)"),
    ]
    for gkey, gtitle in group_titles:
      lines += [
        f"### {gtitle}",
        "| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
      ]
      for label, p in lafan_evals:
        if not p.exists():
          continue
        fin = json.loads(p.read_text())["final"]
        s = fin.get("segments_overall") if gkey == "overall" else fin.get("segments_by_group", {}).get(gkey)
        if not s:
          continue
        lines.append(
          f"| {label} | {s['ret']:.4f} | {s['completion_rate']*100:.1f}% | "
          f"{s['mpjpe_mm']:.2f} | {s['rel_mpjpe_mm']:.2f} | {s['vel_mm_frame']:.3f} | "
          f"{s['acc_mm_frame2']:.3f} | {s['wm_mse']:.6f} |"
        )
      lines.append("")

  if terrain_evals:
    lines += [
      "## 3. Terrain-Conditioned Tracking Benchmark (672 Course Clips, 1.85 h — Paper Tables 3–4 Counterpart)",
      "",
      "| Method | Ret. ↑ | Comp. ↑ | MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | WM MSE ↓ |",
      "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, p in terrain_evals:
      if not p.exists():
        continue
      s = json.loads(p.read_text())["final"]["full_clips"]
      lines.append(
        f"| {label} | {s['ret']:.4f} | {s['completion_rate']*100:.1f}% | "
        f"{s['mpjpe_mm']:.2f} | {s['rel_mpjpe_mm']:.2f} | {s['vel_mm_frame']:.3f} | "
        f"{s['acc_mm_frame2']:.3f} | {s['wm_mse']:.6f} |"
      )
    lines.append("")

  out_path.write_text("\n".join(lines))
  print(f"[TABLE] Saved {out_path}")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--runs", nargs="*", default=[], help="label=run_dir pairs for LAFAN1")
  parser.add_argument("--terrain-runs", nargs="*", default=[], help="label=run_dir pairs for Terrain")
  parser.add_argument("--out-dir", type=Path, required=True)
  args = parser.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  lafan_runs = [(s.split("=", 1)[0], Path(s.split("=", 1)[1])) for s in args.runs]
  terrain_runs = [(s.split("=", 1)[0], Path(s.split("=", 1)[1])) for s in args.terrain_runs]

  if lafan_runs:
    plot_training_curves(
      lafan_runs, args.out_dir, "LAFAN1 G1 Online Training Curves (30k Steps)", "lafan1_training_curves.png"
    )
    lafan_evals = [(lbl, d / "milestone_eval.json") for lbl, d in lafan_runs]
    plot_fig3_milestones(
      lafan_evals, args.out_dir, "LAFAN1 Checkpoint Evaluation (Fig. 3 Counterpart)", "fig3_lafan1_milestones.png"
    )
    plot_contact_groups(lafan_evals, args.out_dir, "table2_contact_intensity.png")
  else:
    lafan_evals = []

  if terrain_runs:
    plot_training_curves(
      terrain_runs, args.out_dir, "Terrain Course G1 Training Curves (15k Steps)", "terrain_training_curves.png"
    )
    terrain_evals = [(lbl, d / "milestone_eval.json") for lbl, d in terrain_runs]
    plot_fig3_milestones(
      terrain_evals, args.out_dir, "Terrain Course Checkpoint Evaluation", "terrain_milestones.png"
    )
  else:
    terrain_evals = []

  write_summary_markdown(lafan_evals, terrain_evals, args.out_dir / "SUMMARY_TABLES.md")


if __name__ == "__main__":
  main()
