"""Import helpers for upstream research code that is not a package (DMM, ChannelTokenFormer).

Both repos put top-level packages named ``layers``, ``models`` and ``utils`` on the path (and import themselves as
such), so two of them, or one of them and another library, collide in ``sys.modules``. ``isolated_repo`` imports
one repo with its own copy of those names and then removes them again; the classes keep their module globals, so
they keep working. ``reformer_pytorch`` (imported by the repos' attention files, never used by the models we run) is
replaced by an empty stub when it is not installed: its own dependencies are a chain of packages we do not need.
"""

from __future__ import annotations

import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TOP_LEVEL = ("layers", "models", "utils", "exp", "data_provider", "src")


def repo_dir(name: str, repo_path, env: str) -> Path:
    """``repo_path`` argument, else env var, else ``third_party/<name>``."""
    p = Path(repo_path or os.environ.get(env) or REPO_ROOT / "third_party" / name).resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"{name} clone not found at {p} (scripts/clone_third_party.sh, or set {env})")
    return p


@contextmanager
def isolated_repo(repo: Path):
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in TOP_LEVEL}
    stub = False
    if "reformer_pytorch" not in sys.modules:
        try:
            import reformer_pytorch  # noqa: F401
        except Exception:
            m = types.ModuleType("reformer_pytorch")
            m.LSHSelfAttention = None  # imported by layers/SelfAttention_Family.py, unused by the models we run
            sys.modules["reformer_pytorch"] = m
            stub = True
    sys.path.insert(0, str(repo))
    try:
        yield
    finally:
        try:
            sys.path.remove(str(repo))
        except ValueError:
            pass
        for k in list(sys.modules):
            if k.split(".")[0] in TOP_LEVEL:
                del sys.modules[k]
        sys.modules.update(saved)
        if stub:
            sys.modules.pop("reformer_pytorch", None)


def git_commit(repo: Path) -> str:
    """HEAD commit of a clone without calling git (reads .git/HEAD); '' when unavailable."""
    try:
        head = (repo / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = repo / ".git" / head.split(" ", 1)[1]
            if ref.is_file():
                return ref.read_text().strip()
            packed = repo / ".git" / "packed-refs"
            for line in packed.read_text().splitlines():
                if line.endswith(head.split(" ", 1)[1]):
                    return line.split()[0]
            return ""
        return head
    except Exception:
        return ""
