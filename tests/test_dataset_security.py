"""CPU unit tests for dataset revision pinning and SHA256 pickle verification."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
  sys.path.insert(0, str(SCRIPTS_DIR))

import dataset_security as ds  # noqa: E402


def test_default_hf_endpoint_is_official(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delenv("HF_ENDPOINT", raising=False)
  assert ds.get_hf_endpoint() == "https://huggingface.co"


def test_hf_endpoint_respects_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com/")
  assert ds.get_hf_endpoint() == "https://hf-mirror.com"


def test_all_dataset_revisions_are_pinned_hex_shas() -> None:
  manifest = ds.load_manifest()
  revs = manifest["revisions"]
  expected_repos = {
    "lvhaidong/LAFAN1_Retargeting_Dataset",
    "omniretarget/OmniRetarget_Dataset",
    "elijahgalahad/any4hdmi-g1-amass-hard",
    "elijahgalahad/any4hdmi-g1-extreme-motions",
    "elijahgalahad/any4hdmi-g1-ground-motions",
    "ember-lab-berkeley/AMASS_Retargeted_for_G1",
    "openhe/g1-retargeted-motions",
    "nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL",
  }
  assert expected_repos.issubset(revs.keys())
  for repo, sha in revs.items():
    assert re.fullmatch(r"[0-9a-f]{40}", sha), f"Repo {repo} is not pinned to a 40-char Git SHA: {sha}"


def test_verify_pickle_sha256_accepts_matching_and_rejects_tampered(tmp_path: Path) -> None:
  good_bytes = b"not-executed-pickle-bytes-v1"
  good_sha = hashlib.sha256(good_bytes).hexdigest()
  manifest_path = tmp_path / "manifest.json"
  manifest_path.write_text(
    json.dumps(
      {
        "revisions": {"org/repo": "a" * 40},
        "pickle_sha256": {"org/repo": {"data/sample.pkl": good_sha}},
      }
    ),
    encoding="utf-8",
  )

  # Clear lru_cache to load temp manifest cleanly
  ds.load_manifest.cache_clear()
  try:
    pkl_path = tmp_path / "sample.pkl"
    pkl_path.write_bytes(good_bytes)
    assert ds.verify_pickle_sha256("org/repo", "data/sample.pkl", pkl_path, manifest_path=manifest_path) == good_sha

    # Tampered bytes must abort BEFORE joblib.load and identify the filename
    pkl_path.write_bytes(b"tampered-payload")
    with pytest.raises(ValueError, match="sample.pkl"):
      ds.verify_pickle_sha256("org/repo", "data/sample.pkl", pkl_path, manifest_path=manifest_path)

    # Unlisted file must fail unless allow_unlisted=True
    unlisted = tmp_path / "other.pkl"
    unlisted.write_bytes(b"unlisted")
    with pytest.raises(KeyError, match="other.pkl"):
      ds.verify_pickle_sha256("org/repo", "data/other.pkl", unlisted, manifest_path=manifest_path)
  finally:
    ds.load_manifest.cache_clear()
