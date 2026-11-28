"""Generate publication-quality Phase 3 benchmark figures & tables.

Reads `milestone_eval.json` and `train_log.jsonl` for:
  1. OmniRetarget Box-Vault & Parkour (exp_parkour_blind / supermimic / dynamimic)
  2. Extreme Acrobatics & Cartwheel (exp_extreme_supermimic / dynamimic)
  3. NVIDIA GRAIL Real Terrain (exp_grail_blind / supermimic / dynamimic)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
  {
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
  }
)

STYLES = {
  "SuperMimic (blind)": dict(color="#7f7f7f", marker="s", ls="--", lw=2.0),
  "SuperMimic": dict(color="#1f77b4", marker="o", ls="-", lw=2.2),
  "SuperMimic w/ Terrain": dict(color="#1f77b4", marker="o", ls="-", lw=2.2),
  "DynaMimic": dict(color="#d62728", marker="^", ls="-", lw=2.6),
  "DynaMimic w/ Terrain": dict(color="#d62728", marker="^", ls="-", lw=2.6),
}


def _load_eval(runs_root: Path, name: str) -> dict | None:
  p = runs_root / name / "milestone_eval.json"
  if not p.exists() and name == "exp_grail_dynamimic":
    p = runs_root / "exp_grail_dynamimic_v2" / "milestone_eval.json"
  return json.loads(p.read_text()) if p.exists() else None


def _fmt_table(rows: list[tuple[str, dict]]) -> str:
  lines = [
    "| Method | Ret. ↑ | Comp. ↑ | World MPJPE (mm) ↓ | Rel. MPJPE (mm) ↓ | Vel. (mm/f) ↓ | Acc. (mm/f²) ↓ | 7-Step WM MSE ↓ |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
  ]
  for label, s in rows:
    lines.append(
      f"| {label} | {s['ret']:.4f} | {s['completion_rate']*100:.1f}% | "
      f"{s['mpjpe_mm']:.2f} | {s['rel_mpjpe_mm']:.2f} | "
      f"{s['vel_mm_frame']:.3f} | {s['acc_mm_frame2']:.3f} | {s['wm_mse']:.6f} |"
    )
  return "\n".join(lines)


def _plot_benchmark_suite(
  title: str,
  models: list[tuple[str, dict]],
  cat_order: list[tuple[str, str]],
  out_png: Path,
) -> None:
  fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))
  fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

  # Row 1: Milestone convergence curves (Return, World MPJPE, 7-Step WM MSE)
  metrics_row1 = [
    ("ret", "Normalized Return ↑", 1.0),
    ("mpjpe_mm", "World MPJPE (mm) ↓", 1.0),
    ("wm_mse", "7-Step Open-Loop WM MSE ↓", 1.0),
  ]
  for ax, (mkey, ylabel, scale) in zip(axes[0], metrics_row1, strict=True):
    for label, ev in models:
      steps = [m["step"] / 1000.0 for m in ev["milestones"]]
      vals = [m["full_clips"][mkey] * scale for m in ev["milestones"]]
      ax.plot(steps, vals, label=label, **STYLES[label], markersize=6)
    ax.set_xlabel("Training Steps (×1k)")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    ax.legend(fontsize=8.5)

  # Row 2: Per-category breakdown at final checkpoint (Return, World MPJPE, WM MSE)
  cats = [(k, lbl) for k, lbl in cat_order if all(k in ev["final"].get("clips_by_category", {}) for _, ev in models)]
  if cats:
    x = np.arange(len(cats))
    width = 0.72 / max(len(models), 1)
    for ax, (mkey, ylabel, _) in zip(axes[1], metrics_row1, strict=True):
      for mi, (label, ev) in enumerate(models):
        vals = [ev["final"]["clips_by_category"][k][mkey] for k, _ in cats]
        offset = (mi - 0.5 * (len(models) - 1)) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=label, color=STYLES[label]["color"], alpha=0.88)
        for b, v in zip(bars, vals, strict=True):
          fmt = f"{v:.3f}" if mkey == "ret" else (f"{v:.0f}" if mkey == "mpjpe_mm" else f"{v:.4f}")
          ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt, ha="center", va="bottom", fontsize=7.5)
      ax.set_xticks(x)
      ax.set_xticklabels([lbl for _, lbl in cats])
      ax.set_ylabel(ylabel)
      ax.set_title(f"Per-Category Final: {ylabel}")
      y0, y1 = ax.get_ylim()
      ax.set_ylim(y0, y1 * 1.32)
      ax.legend(fontsize=8.0, loc="upper left" if mkey == "wm_mse" else "upper right", ncol=1)
  else:
    for ax in axes[1]:
      ax.axis("off")

  fig.tight_layout(rect=[0, 0, 1, 0.95])
  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png, dpi=180)
  plt.close(fig)
  print(f"[PLOT] Saved {out_png}")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--runs-root", type=Path, default=Path("results/raw"))
  parser.add_argument("--out-dir", type=Path, default=Path("results"))
  args = parser.parse_args()

  md_parts = ["# Phase 3 Extended Benchmarks — Quantitative Summary\n"]

  suites = [
    (
      "1. OmniRetarget Box-Vault & Parkour Climbing (145 Clips, 270 Paired 3D Boxes — 15k Steps)",
      [
        ("SuperMimic (blind)", "exp_parkour_blind"),
        ("SuperMimic w/ Terrain", "exp_parkour_supermimic"),
        ("DynaMimic w/ Terrain", "exp_parkour_dynamimic"),
      ],
      [("box_vault", "Box Vault\n(15)"), ("hand_box_climb", "Hand-Box Climb\n(92)"), ("box_jump", "Box Jump\n(38)")],
      "phase3_parkour_benchmark.png",
    ),
    (
      "2. Extreme Non-Foot Acrobatics & Cartwheel Benchmark (79 Clips, 17 Cartwheels — 20k Steps)",
      [
        ("SuperMimic", "exp_extreme_supermimic"),
        ("DynaMimic", "exp_extreme_dynamimic"),
      ],
      [
        ("cartwheel_inversion", "Cartwheel / Inv.\n(17)"),
        ("aerial_flip_agility", "Aerial / Flips\n(11)"),
        ("ground_contact_recovery", "Ground Rolls\n(51)"),
      ],
      "phase3_extreme_cartwheel.png",
    ),
    (
      "3. NVIDIA GRAIL Real Terrain Benchmark (116 Clips, 36 Real USD Terrains — 15k Steps)",
      [
        ("SuperMimic (blind)", "exp_grail_blind"),
        ("SuperMimic w/ Terrain", "exp_grail_supermimic"),
        ("DynaMimic w/ Terrain", "exp_grail_dynamimic"),
      ],
      [("curb", "Curb\n(48)"), ("slope", "Slope\n(48)"), ("stair", "Staircase\n(20)")],
      "phase3_grail_terrain.png",
    ),
  ]

  for title, spec_models, cat_order, png_name in suites:
    loaded = []
    for label, rname in spec_models:
      ev = _load_eval(args.runs_root, rname)
      if ev is not None:
        loaded.append((label, ev))
    if not loaded:
      continue
    _plot_benchmark_suite(title, loaded, cat_order, args.out_dir / png_name)
    md_parts.append(f"## {title}\n")
    md_parts.append("### Overall\n")
    md_parts.append(_fmt_table([(lbl, ev["final"]["full_clips"]) for lbl, ev in loaded]) + "\n")
    for ckey, clbl in cat_order:
      cname = clbl.replace("\n", " ")
      if all(ckey in ev["final"].get("clips_by_category", {}) for _, ev in loaded):
        md_parts.append(f"### Category: {cname}\n")
        md_parts.append(
          _fmt_table([(lbl, ev["final"]["clips_by_category"][ckey]) for lbl, ev in loaded]) + "\n"
        )

  out_md = args.out_dir / "PHASE3_SUMMARY.md"
  out_md.write_text("\n".join(md_parts))
  print(f"[PLOT] Saved {out_md}")


if __name__ == "__main__":
  main()
