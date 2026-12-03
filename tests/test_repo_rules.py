"""Repository rules from plan.md §0 (rule 9): no tracked file >= 50 MB, no credentials in git."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 50 * 1024 * 1024


def _tracked():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / p for p in out.decode().split("\0") if p]


def test_no_large_files():
    big = [str(p.relative_to(ROOT)) for p in _tracked() if p.is_file() and p.stat().st_size >= LIMIT]
    assert not big, f"files >= 50 MB must go to a Release or Kaggle dataset: {big}"


def test_no_credentials_tracked():
    bad = [str(p.relative_to(ROOT)) for p in _tracked()
           if p.name in {"kaggle.json", ".env"} or p.name.endswith((".pem", ".key")) or ".local." in p.name]
    assert not bad, f"credential-like files are tracked: {bad}"
