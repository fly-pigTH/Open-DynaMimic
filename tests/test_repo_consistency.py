"""CPU-only repository hygiene, script safety, README CLI, and JSON-table consistency checks."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_internal_paths_or_hostnames_in_repo() -> None:
  # Generic patterns catching machine-specific absolute paths or internal cluster hostnames
  forbidden = re.compile(
    r"/mnt/data\d+/|/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|8xpro\d+"
  )
  targets = [
    ROOT / "README.md",
    ROOT / "TRAJECTORY.md",
    ROOT / "THIRD_PARTY_NOTICES.md",
    ROOT / "pyproject.toml",
    ROOT / "docs" / "paper_analysis.md",
    ROOT / "results" / "SUMMARY_TABLES.md",
    ROOT / "results" / "PHASE3_SUMMARY.md",
  ]
  targets.extend(sorted((ROOT / "scripts").glob("*.sh")))
  targets.extend(sorted((ROOT / "scripts").glob("*.py")))
  targets.extend(sorted((ROOT / "results" / "raw").rglob("*.json")))

  hits: list[str] = []
  for p in targets:
    if not p.exists():
      continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if forbidden.search(txt):
      hits.append(str(p.relative_to(ROOT)))
  assert not hits, f"Internal identifiers found in: {hits}"


def test_readme_commands_match_script_cli_flags() -> None:
  readme = (ROOT / "README.md").read_text(encoding="utf-8")
  # prepare_lafan1.py uses --data-dir (not --out-dir)
  assert "prepare_lafan1.py" in readme
  assert "--data-dir" in readme
  assert "prepare_lafan1.py \\\n  --out-dir" not in readme
  # plot_results.py uses --runs and --terrain-runs (not --runs-root)
  assert "plot_results.py \\\n  --runs " in readme
  assert "plot_phase3_results.py \\\n  --runs-root " in readme
  # Official HuggingFace default, no hardcoded mirror default in prep scripts
  for name in ("prepare_lafan1.py", "prepare_omniretarget.py", "prepare_extreme_g1.py", "prepare_grail_terrain.py"):
    src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
    assert 'os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")' not in src


def test_launch_phase2_preserves_existing_runs_and_rejects_invalid_job(tmp_path: Path) -> None:
  ws = tmp_path / "ws"
  run_root = ws / "runs"
  existing = run_root / "exp_terrain_dynamimic"
  existing.mkdir(parents=True)
  sentinel = existing / "checkpoint.pt"
  sentinel.write_text("keep-me", encoding="utf-8")

  env = os.environ.copy()
  env["DYNAMIMIC_HOME"] = str(tmp_path)
  env["DYNAMIMIC_WS"] = str(ws)
  env["DYNAMIMIC_REPO"] = str(ROOT)
  env["RUN_ROOT"] = str(run_root)

  # 1. Existing run directory must NOT be deleted by default
  r1 = subprocess.run(
    ["bash", str(ROOT / "scripts" / "launch_phase2.sh"), "exp_terrain_dynamimic", "0"],
    env=env,
    capture_output=True,
    text=True,
  )
  assert r1.returncode != 0
  assert "already exists" in r1.stderr
  assert sentinel.exists() and sentinel.read_text(encoding="utf-8") == "keep-me"

  # 2. Invalid job name matching an existing directory must be rejected BEFORE touching filesystem
  bogus_dir = run_root / "bogus_existing"
  bogus_dir.mkdir(parents=True)
  bogus_file = bogus_dir / "model.pt"
  bogus_file.write_text("must-survive", encoding="utf-8")
  r2 = subprocess.run(
    ["bash", str(ROOT / "scripts" / "launch_phase2.sh"), "bogus_existing", "0"],
    env=env,
    capture_output=True,
    text=True,
  )
  assert r2.returncode != 0
  assert "Unknown job" in r2.stderr
  assert bogus_file.exists() and bogus_file.read_text(encoding="utf-8") == "must-survive"


def test_all_batch_launch_scripts_preserve_existing_runs(tmp_path: Path) -> None:
  cases = [
    ("launch_phase1.sh", "exp_lafan_dynamimic"),
    ("launch_phase3.sh", "exp_parkour_dynamimic"),
    ("gpu7_queue.sh", "exp_terrain_supermimic"),
  ]
  for script_name, exp_name in cases:
    ws = tmp_path / script_name.replace(".", "_")
    run_root = ws / "runs"
    existing = run_root / exp_name
    existing.mkdir(parents=True)
    sentinel = existing / "checkpoint.pt"
    sentinel.write_text("keep-me", encoding="utf-8")

    env = os.environ.copy()
    env["DYNAMIMIC_HOME"] = str(ws)
    env["DYNAMIMIC_WS"] = str(ws)
    env["DYNAMIMIC_REPO"] = str(ROOT)
    env["RUN_ROOT"] = str(run_root)

    res = subprocess.run(
      ["bash", str(ROOT / "scripts" / script_name)],
      env=env,
      capture_output=True,
      text=True,
    )
    assert res.returncode != 0, f"{script_name} unexpectedly succeeded on existing run"
    assert "Existing run directory found" in res.stderr
    assert sentinel.exists() and sentinel.read_text(encoding="utf-8") == "keep-me"


def test_sync_remote_does_not_pass_delete_by_default() -> None:
  txt = (ROOT / "scripts" / "sync_remote.sh").read_text(encoding="utf-8")
  assert "rsync -avz --delete" not in txt
  assert "DRY_RUN" in txt
  assert "DELETE_REMOTE" in txt


def test_summary_tables_match_raw_milestone_jsons() -> None:
  summary = (ROOT / "results" / "SUMMARY_TABLES.md").read_text(encoding="utf-8")
  readme = (ROOT / "README.md").read_text(encoding="utf-8")

  checks = [
    ("exp_lafan_supermimic", "full_clips", "ret"),
    ("exp_lafan_dynamimic", "full_clips", "ret"),
    ("exp_lafan_dynamimic", "full_clips", "wm_mse"),
    ("exp_lafan_dyn_nowrench", "full_clips", "wm_mse"),
    ("exp_lafan_dyn_nofd", "full_clips", "mpjpe_mm"),
    ("exp_terrain_dynamimic", "full_clips", "ret"),
    ("exp_extreme_dynamimic", "full_clips", "ret"),
    ("exp_extreme_dynamimic", "full_clips", "mpjpe_mm"),
    ("exp_parkour_blind", "full_clips", "ret"),
    ("exp_parkour_dynamimic", "full_clips", "ret"),
    ("exp_grail_dynamimic_v2", "full_clips", "ret"),
    ("exp_grail_supermimic", "full_clips", "ret"),
  ]
  for exp, section, field in checks:
    data = json.loads((ROOT / "results" / "raw" / exp / "milestone_eval.json").read_text(encoding="utf-8"))
    val = data["final"][section][field]
    fmt = f"{val:.6f}" if field == "wm_mse" else (f"{val:.2f}" if field == "mpjpe_mm" else f"{val:.4f}")
    assert fmt in summary, f"{exp}.{section}.{field}={fmt} missing from results/SUMMARY_TABLES.md"
    assert fmt in readme, f"{exp}.{section}.{field}={fmt} missing from README.md"
