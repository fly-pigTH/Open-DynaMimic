"""Pinned Hugging Face revisions and SHA256 integrity checks for dataset scripts.

Security notice:
  Several upstream Unitree G1 motion datasets distribute `.pkl` files loaded via
  `joblib.load` (Python pickle). Loading an untrusted pickle file can execute
  arbitrary Python code. This module:
    1. Defaults to official `https://huggingface.co` (mirror opt-in via `HF_ENDPOINT`).
    2. Pins immutable Git commit SHAs for both API tree listing and file downloads.
    3. Verifies SHA256 digests against `scripts/dataset_manifest.json` on BOTH
       freshly downloaded files and local cached files BEFORE deserialization.

  Important: A matching SHA256 hash only proves byte identity with our audited
  snapshot—it does NOT sandbox pickle execution. Only run scripts on datasets
  whose upstream source you trust.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

DEFAULT_HF_ENDPOINT = "https://huggingface.co"
MANIFEST_PATH = Path(__file__).resolve().parent / "dataset_manifest.json"


def get_hf_endpoint(override: str | None = None) -> str:
  base = override or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT
  return base.rstrip("/")


@lru_cache(maxsize=1)
def load_manifest(path: Path = MANIFEST_PATH) -> dict:
  return json.loads(path.read_text(encoding="utf-8"))


def get_revision(repo: str, manifest_path: Path = MANIFEST_PATH) -> str:
  revs = load_manifest(manifest_path)["revisions"]
  if repo not in revs:
    raise KeyError(f"Unpinned dataset repository '{repo}'. Add a trusted commit SHA to {manifest_path}.")
  return revs[repo]


def compute_sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def verify_pickle_sha256(
  repo: str,
  rpath: str,
  local_path: Path,
  *,
  manifest_path: Path = MANIFEST_PATH,
  allow_unlisted: bool = False,
) -> str:
  """Verify SHA256 of a local or downloaded `.pkl` file before calling `joblib.load`.

  Raises:
    FileNotFoundError: if `local_path` does not exist.
    KeyError: if `(repo, rpath)` is missing from the audited SHA256 manifest and
      `allow_unlisted` is False.
    ValueError: if the computed SHA256 does not match the manifest digest.
  """
  if not local_path.exists():
    raise FileNotFoundError(f"Cannot verify missing pickle file: {local_path}")

  actual = compute_sha256(local_path)
  table = load_manifest(manifest_path).get("pickle_sha256", {}).get(repo, {})
  expected = table.get(rpath)
  if expected is None:
    if allow_unlisted:
      return actual
    raise KeyError(
      f"Refusing to load unverified pickle file '{local_path}' ({repo}:{rpath}): "
      f"not found in SHA256 manifest {manifest_path}. "
      f"Inspect the upstream file and add its SHA256 ({actual}) to the manifest, "
      f"or pass --allow-unverified-pickle only if you explicitly trust the source."
    )
  if actual != expected:
    raise ValueError(
      f"SHA256 mismatch for pickle file '{local_path}' ({repo}:{rpath}):\n"
      f"  expected: {expected}\n"
      f"  actual:   {actual}\n"
      f"Refusing to deserialize with joblib.load. Delete the corrupted/modified cache file and retry."
    )
  return actual
