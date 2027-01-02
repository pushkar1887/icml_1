#!/usr/bin/env python3
"""Build one Python environment per model family, the same way on every executor (plan.md §12.4, §12.7; S3 pin
rule, Pushkar 2027-01-02: the same exact versions on Kaggle and the lab server, and every run saves its packages).

    python scripts/envs.py build <family> [<family> ...] [--cpu | --cuda-tag cu128] [--fresh] [--base DIR]
    python scripts/envs.py check <family> [<family> ...]

``configs/families.yaml`` (schema: ``src/mnarfm/families.py``) says which models a family runs, its pip extra, pins,
no-deps packages, post steps, clones and import check; ``configs/pins/<family>.txt`` holds the exact versions. An
environment lives in ``<base>/envs/<family>``; base = the repository's parent (``--base`` or ``MNARFM_BASE``
override). HOME, XDG_*, the pip and uv caches, TMPDIR and uv's Pythons all go to ``<base>/cache``; a path outside base
is refused (clones go to the repo's own ``third_party/<name>``).

Install order (``plan``); on Kaggle ``kernel_install`` runs the same plan in the kernel's own python, keeping
Kaggle's CUDA torch, which must equal the pinned version:
  1. venv: ``uv venv`` if uv is on PATH, else ``python -m venv``
  2. torch==<pin>+<tag> from download.pytorch.org/whl/<tag>; tag: --cpu, else --cuda-tag / MNARFM_CUDA_TAG, else the
     main venv's torch build, else the newest tag the driver supports (families.yaml ``build.cuda_tags``)
  3. constraints file = the pins with torch at the exact installed build
  4. ``-e <repo>[<extra>]`` under the constraints
  5. the pins as requirements (less torch and the no-deps packages) under the constraints
  6. the no-deps packages with ``--no-deps``
  7. post steps (``relax_tokenizers``; idempotent)
  8. clones at their commit
  9. package list -> ``<env>/freeze.txt`` (Kaggle: ``out/pip_freeze.txt``); every pin installed at its version;
     every model's wrapper module and every ``imports`` module imports
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "families.yaml"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
HARDWARE = re.compile(r"^(nvidia-.*|cuda-.*|triton|pip|setuptools|wheel)$", re.I)  # never pinned: torch picks them
PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9.+!_-]*)$")
VCS_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*) @ (git\+\S+@([0-9a-f]{40}))$")
TAG_RE = re.compile(r"^(cpu|cu\d{3})$")
# every cache and config of the build inside <base>/cache (same folders as scripts/server_run.sh)
CACHE_DIRS = {"HOME": "home", "XDG_CACHE_HOME": "xdg", "XDG_CONFIG_HOME": "xdg-config", "XDG_DATA_HOME": "xdg-data",
              "XDG_STATE_HOME": "xdg-state", "TMPDIR": "tmp", "PIP_CACHE_DIR": "pip", "UV_CACHE_DIR": "uv",
              "UV_PYTHON_INSTALL_DIR": "uv-python", "HF_HOME": "hf", "TORCH_HOME": "torch",
              "TRITON_CACHE_DIR": "triton", "MPLCONFIGDIR": "mpl", "CUDA_CACHE_PATH": "nv"}
CACHE_FLAGS = {"UV_NO_PROGRESS": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONNOUSERSITE": "1"}
DROP_ENV = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")  # a stale path could hide a missing package from the check


# --- pins -------------------------------------------------------------------------------------------------------

def norm(name: str) -> str:
    """PEP 503 name."""
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class Pin:
    name: str  # PEP 503
    line: str  # as written
    version: str | None = None
    commit: str | None = None  # VCS pins (TimesFM)


def parse_pin(line: str) -> Pin:
    if m := PIN_RE.match(line):
        return Pin(norm(m[1]), line, version=m[2])
    if m := VCS_RE.match(line):
        return Pin(norm(m[1]), line, commit=m[3])
    raise ValueError(f"not an exact pin (name==version, or name @ git+URL@<40-hex commit>): {line!r}")


def parse_pins(text: str) -> list[Pin]:
    pins, seen = [], set()
    for raw in text.splitlines():
        line = re.split(r"(?:^|\s)#", raw, maxsplit=1)[0].strip()
        if not line:
            continue
        p = parse_pin(line)
        if p.name in seen:
            raise ValueError(f"{p.name} pinned twice")
        seen.add(p.name)
        pins.append(p)
    return pins


def release(v: str):
    """Comparable release without the local tag: '2.11.0+cu128' == '2.11' == '2.11.0'."""
    v = v.split("+", 1)[0]
    parts = v.split(".")
    if all(p.isdigit() for p in parts):
        t = [int(p) for p in parts]
        while len(t) > 1 and t[-1] == 0:
            t.pop()
        return tuple(t)
    return v.lower()


def same_release(a: str, b: str) -> bool:
    return release(a) == release(b)


def local_tag(v: str | None) -> str | None:
    return v.split("+", 1)[1] if v and "+" in v else None


def validate_pins(pins: list[Pin], no_deps: list[str]) -> list[Pin]:
    """torch pinned without a local tag, no hardware packages, every no-deps spec exact and equal to its pin.
    Returns the no-deps pins."""
    by = {p.name: p for p in pins}
    if "torch" not in by or by["torch"].version is None or local_tag(by["torch"].version):
        raise ValueError("torch must be pinned as torch==X.Y.Z, without a local tag (+cu128)")
    hw = [p.name for p in pins if HARDWARE.match(p.name)]
    if hw:
        raise ValueError(f"platform packages must not be pinned: {hw}")
    out = []
    for spec in no_deps:
        p, q = parse_pin(spec), by.get(parse_pin(spec).name)
        same = q is not None and ((p.version is not None and q.version is not None and same_release(p.version, q.version))
                                  or (p.commit is not None and p.commit == q.commit))
        if not same:
            raise ValueError(f"no_deps {spec!r} differs from the pins ({q.line if q else 'not pinned'})")
        out.append(p)
    return out


def constraints_text(pins: list[Pin], torch_installed: str) -> str:
    """The pins as constraints, torch at the exact build installed (local tag kept). VCS lines are left out: not every
    pip accepts URL constraints; the extra and the pins step name the same commit."""
    lines = [f"torch=={torch_installed}" if p.name == "torch" else p.line for p in pins if p.commit is None]
    return "\n".join(lines) + "\n"


def requirements_text(pins: list[Pin], no_deps: list[Pin]) -> str:
    """The pins to install with their dependencies: all but torch (installed first) and the no-deps packages (their
    own pins clash with the stack; installed last with --no-deps)."""
    skip = {"torch"} | {p.name for p in no_deps}
    return "".join(p.line + "\n" for p in pins if p.name not in skip)


def parse_freeze(text: str) -> dict[str, tuple[str | None, str]]:
    """``pip freeze`` / ``uv pip freeze`` -> {name: (version or None, line)}; editable lines are skipped."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-e ", "--")):
            continue
        if "==" in line:
            name, ver = line.split("==", 1)
            out[norm(name.strip())] = (ver.strip(), line)
        elif " @ " in line:
            out[norm(line.split(" @ ", 1)[0].strip())] = (None, line)
    return out


def pin_mismatches(freeze: str, pins: list[Pin]) -> list[str]:
    """Pins not installed at their version (local tags ignored: torch 2.11.0+cu128 meets torch==2.11.0)."""
    inst, bad = parse_freeze(freeze), []
    for p in pins:
        got = inst.get(p.name)
        if got is None:
            bad.append(f"{p.line}: not installed")
        elif p.commit is not None:
            if p.commit not in got[1]:
                bad.append(f"{p.line}: installed {got[1]}")
        elif got[0] is None or not same_release(got[0], p.version):
            bad.append(f"{p.line}: installed {got[1]}")
    return bad


# --- families -----------------------------------------------------------------------------------------------------

def load_config(path: Path = CONFIG) -> tuple[dict, dict]:
    """(families, build defaults) from configs/families.yaml."""
    import yaml

    if str(ROOT / "src") not in sys.path:  # this checkout's loader (on Kaggle: the clone's)
        sys.path.insert(0, str(ROOT / "src"))
    from mnarfm import families as F

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return F.load(path), raw.get("build") or {}


def resolve_family(fams: dict, name: str) -> str:
    """A family key, or the family whose pip extra is ``name`` (kaggle_ops push --extra)."""
    if name in fams:
        return name
    hits = [f for f, s in fams.items() if s.get("extra") == name]
    if len(hits) != 1:
        raise SystemExit(f"unknown family {name!r}; configs/families.yaml has: {', '.join(fams)}")
    return hits[0]


def load_pins(repo: Path, spec: dict) -> tuple[list[Pin], list[Pin]]:
    path = guard(Path(repo) / spec["pins"], repo, "pins file")
    pins = parse_pins(path.read_text(encoding="utf-8"))
    return pins, validate_pins(pins, spec.get("no_deps") or [])


# --- paths and caches ---------------------------------------------------------------------------------------------

def default_base(repo: Path = ROOT) -> Path:
    return Path(os.environ.get("MNARFM_BASE") or Path(repo).resolve().parent).resolve()


def inside(path, base) -> bool:
    p, b = Path(path).resolve(), Path(base).resolve()
    return p == b or b in p.parents


def guard(path, base, what: str = "path") -> Path:
    if not inside(path, base):
        raise SystemExit(f"refusing: {what} {Path(path).resolve()} is outside {Path(base).resolve()}")
    return Path(path).resolve()


def env_dir(base, family: str) -> Path:
    if not NAME_RE.match(family):
        raise SystemExit(f"refusing: bad family name {family!r}")
    return guard(Path(base) / "envs" / family, base, "environment")


def env_python(env: Path) -> Path:
    return Path(env) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def cache_env(base) -> dict[str, str]:
    """HOME, XDG_*, pip/uv caches, TMPDIR, uv's Pythons and the model caches, all inside ``<base>/cache``."""
    c = Path(base).resolve() / "cache"
    env = {k: str(guard(c / d, base, k)) for k, d in CACHE_DIRS.items()}
    return {**env, **CACHE_FLAGS}


def clone_dir(repo: Path, name: str) -> Path:
    if not NAME_RE.match(name):
        raise SystemExit(f"refusing: bad clone name {name!r}")
    return guard(Path(repo) / "third_party" / name, repo, "clone")


def clone_argvs(dst: Path, url: str, commit: str) -> list[list[str]]:
    """Fetch one commit only (works on a fresh folder and on an existing clone)."""
    return [["git", "init", "-q", str(dst)], ["git", "-C", str(dst), "fetch", "-q", "--depth", "1", url, commit],
            ["git", "-C", str(dst), "checkout", "-q", "FETCH_HEAD"]]


# --- CUDA tag -----------------------------------------------------------------------------------------------------

def tag_from_torch(version: str | None) -> str | None:
    t = local_tag(version)
    return t if t and re.fullmatch(r"cu\d{3}", t) else None


def _tag_cuda(tag: str) -> tuple[int, int]:
    return int(tag[2:-1]), int(tag[-1])  # cu128 -> (12, 8)


def tag_from_driver(smi: str, tags) -> str | None:
    """Newest tag in ``tags`` that the driver's CUDA version (``nvidia-smi`` header) supports."""
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi or "")
    if not m:
        return None
    drv = (int(m[1]), int(m[2]))
    ok = [t for t in tags if re.fullmatch(r"cu\d{3}", t) and _tag_cuda(t) <= drv]
    return max(ok, key=_tag_cuda) if ok else None


def detect_cuda_tag(cpu: bool, explicit: str | None, main_python, tags, run=subprocess.run) -> tuple[str, str]:
    """(tag, where it came from)."""
    if cpu:
        return "cpu", "--cpu"
    if explicit:
        if not TAG_RE.match(explicit):
            raise SystemExit(f"bad CUDA tag {explicit!r} (cpu or cuXYZ)")
        return explicit, "--cuda-tag / MNARFM_CUDA_TAG"
    if main_python and Path(main_python).exists():
        r = run([str(main_python), "-c", "import importlib.metadata as m; print(m.version('torch'))"],
                capture_output=True, text=True)
        ver = r.stdout.strip() if r.returncode == 0 else ""
        if t := tag_from_torch(ver):
            return t, f"main venv torch {ver}"
    if shutil.which("nvidia-smi"):
        r = run(["nvidia-smi"], capture_output=True, text=True)
        if t := tag_from_driver(r.stdout, tags):
            return t, "driver (nvidia-smi)"
    raise SystemExit("no CUDA tag found (main venv torch, driver): pass --cuda-tag cuXYZ, or --cpu")


# --- post steps -----------------------------------------------------------------------------------------------------

TOK_PIN, TOK_RELAXED = '"tokenizers>=0.19,<0.20"', '"tokenizers>=0.19"'


def relax_tokenizers_text(s: str) -> tuple[str, bool]:
    """transformers 4.40.1 (Sundial's model card) pins tokenizers<0.20, which has no cp313 wheel, yet imports
    tokenizers unconditionally (R004). Sundial never tokenizes: keep the pinned tokenizers and relax only that pin in
    transformers' version table. Idempotent: (text, changed)."""
    if TOK_PIN in s:
        return s.replace(TOK_PIN, TOK_RELAXED), True
    if TOK_RELAXED in s:
        return s, False
    raise ValueError("tokenizers pin not found in transformers' dependency_versions_table.py")


def relax_tokenizers(py, runenv=None, run=subprocess.run) -> str:
    code = ("import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('transformers')"
            ".submodule_search_locations[0]) / 'dependency_versions_table.py')")
    path = Path(run([str(py), "-c", code], capture_output=True, text=True, check=True, env=runenv).stdout.strip())
    new, changed = relax_tokenizers_text(path.read_text(encoding="utf-8"))
    if changed:
        path.write_text(new, encoding="utf-8")
    msg = f"relaxed the tokenizers pin in {path}" if changed else "tokenizers pin already relaxed"
    print(msg, flush=True)
    return msg


POST = {"relax_tokenizers": relax_tokenizers}

CHECK = """
import importlib, json, sys
models, extra = json.loads(sys.argv[1]), json.loads(sys.argv[2])
import mnarfm.models as M
table = dict(M.REGISTRY)
try:
    from mnarfm.controls import CONTROLS
    table = {**CONTROLS, **table}
except ImportError:
    pass
mods = sorted({table[m][0] for m in models if m in table}) + list(extra)
for mod in mods:
    importlib.import_module(mod)
import torch
print("import check ok:", ", ".join(mods), "| torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
"""


def check_argv(py, spec: dict) -> list[str]:
    return [str(py), "-c", CHECK, json.dumps(spec.get("models") or []), json.dumps(spec.get("imports") or [])]


# --- the plan -----------------------------------------------------------------------------------------------------

def pip_prefix(py, uv: str | None) -> list[str]:
    return [uv, "pip", "install", "-q", "--python", str(py)] if uv else [str(py), "-m", "pip", "install", "-q"]


def freeze_argv(py, uv: str | None) -> list[str]:
    return [uv, "pip", "freeze", "--python", str(py)] if uv else [str(py), "-m", "pip", "freeze"]


def venv_argv(python, env: Path, uv: str | None) -> list[str]:
    return [uv, "venv", "-q", "--python", str(python), str(env)] if uv else [str(python), "-m", "venv", str(env)]


def plan(spec: dict, pins: list[Pin], no_deps: list[Pin], *, repo: Path, pip: list[str], workdir: Path,
         torch_index: str | None, tag: str | None = None, uv: bool = False) -> list[tuple]:
    """Steps after the environment exists, as (kind, argv or argument). ``torch_index`` None keeps the interpreter's
    own torch (Kaggle), which must equal the pin."""
    torch_pin = next(p for p in pins if p.name == "torch").version
    cons, reqs = Path(workdir) / "constraints.txt", Path(workdir) / "requirements.txt"
    more = []
    steps: list[tuple] = []
    if torch_index:
        steps.append(("torch", [*pip, f"torch=={torch_pin}+{tag}" if tag else f"torch=={torch_pin}",
                                "--index-url", torch_index]))
        more = ["--extra-index-url", torch_index] + (["--index-strategy", "unsafe-best-match"] if uv else [])
    else:
        steps.append(("torch_keep", torch_pin))
    steps.append(("constraints", (cons, reqs)))
    steps.append(("extra", [*pip, "-c", str(cons), "-e", f"{Path(repo)}[{spec['extra']}]", *more]))
    if requirements_text(pins, no_deps):
        steps.append(("pins", [*pip, "-c", str(cons), "-r", str(reqs), *more]))
    if no_deps:
        steps.append(("no_deps", [*pip, "--no-deps", *(p.line for p in no_deps)]))
    for name in spec.get("post") or []:
        if name not in POST:
            raise SystemExit(f"unknown post step {name!r} (scripts/envs.py POST: {', '.join(POST)})")
        steps.append(("post", name))
    for c in spec.get("clones") or []:
        steps.append(("clone", c))
    steps += [("freeze", None), ("verify", None), ("check", None)]
    return steps


def sh(argv, env=None, cwd=None) -> None:
    print("+", " ".join(str(a) for a in argv), flush=True)
    subprocess.run([str(a) for a in argv], check=True, env=env, cwd=cwd)


def installed_torch(py, runenv=None) -> str:
    r = subprocess.run([str(py), "-c", "import importlib.metadata as m; print(m.version('torch'))"],
                       capture_output=True, text=True, env=runenv)
    if r.returncode != 0:
        raise SystemExit(f"torch is not installed in {py}")
    return r.stdout.strip()


def git_head(dst: Path) -> str:
    r = subprocess.run(["git", "-C", str(dst), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def execute(steps, *, family: str, spec: dict, pins: list[Pin], no_deps: list[Pin], repo: Path, py,
            freeze_cmd: list[str], freeze_out: Path, runenv=None, cwd=None) -> None:
    for kind, arg in steps:
        if kind in ("torch", "extra", "pins", "no_deps"):
            sh(arg, env=runenv, cwd=cwd)
        elif kind == "torch_keep":
            have = installed_torch(py, runenv)
            if not same_release(have, arg):
                raise SystemExit(f"STOP: this machine's torch is {have}, the pins want torch=={arg} "
                                 f"(configs/pins/{family}.txt). Kaggle's image changed: re-pin every family to one "
                                 "torch on both executors before running S3 units.")
            print(f"torch {have} kept (pin torch=={arg})", flush=True)
        elif kind == "constraints":
            cons, reqs = arg
            cons.write_text(constraints_text(pins, installed_torch(py, runenv)), encoding="utf-8")
            reqs.write_text(requirements_text(pins, no_deps), encoding="utf-8")
        elif kind == "post":
            POST[arg](py, runenv)
        elif kind == "clone":
            dst = clone_dir(repo, arg["name"])
            if git_head(dst) != arg["commit"]:
                for argv in clone_argvs(dst, arg["url"], arg["commit"]):
                    sh(argv, env=runenv)
            if git_head(dst) != arg["commit"]:
                raise SystemExit(f"{dst} is not at {arg['commit']}")
            print(f"clone {arg['name']} at {arg['commit'][:7]}", flush=True)
        elif kind == "freeze":
            text = subprocess.run([str(a) for a in freeze_cmd], capture_output=True, text=True, check=True,
                                  env=runenv).stdout
            Path(freeze_out).parent.mkdir(parents=True, exist_ok=True)
            Path(freeze_out).write_text(text, encoding="utf-8")
            print(f"package list -> {freeze_out} ({len(text.splitlines())} lines)", flush=True)
        elif kind == "verify":
            bad = pin_mismatches(Path(freeze_out).read_text(encoding="utf-8"), pins)
            if bad:
                raise SystemExit(f"{family}: {len(bad)} pin(s) not met:\n  " + "\n  ".join(bad))
            print(f"{family}: all {len(pins)} pins met", flush=True)
        elif kind == "check":
            print(f"+ {py} -c <import check> models {spec.get('models')} imports {spec.get('imports') or []}",
                  flush=True)
            subprocess.run(check_argv(py, spec), check=True, env=runenv, cwd=cwd)
        else:
            raise AssertionError(kind)


# --- entry points -------------------------------------------------------------------------------------------------

def _runenv(base) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
    env.update(cache_env(base))
    for k in CACHE_DIRS:
        Path(env[k]).mkdir(parents=True, exist_ok=True)
    return env


def build(names, *, base: Path, repo: Path = ROOT, config: Path = CONFIG, cpu: bool = False,
          cuda_tag: str | None = None, python=None, main_python=None, use_uv: bool = True, fresh: bool = False):
    fams, cfg = load_config(config)
    base = Path(base).resolve()
    resolved = [resolve_family(fams, n) for n in names]
    runenv = _runenv(base)
    uv = shutil.which("uv") if use_uv else None
    main = Path(main_python) if main_python else Path(repo) / cfg.get("main_python", ".venv/bin/python")
    tag, why = detect_cuda_tag(cpu, cuda_tag, main, cfg.get("cuda_tags") or [])
    index = f"{cfg.get('torch_index', 'https://download.pytorch.org/whl').rstrip('/')}/{tag}"
    python = python or (main if main.exists() else sys.executable)
    print(f"base {base}; torch build {tag} ({why}); installer {'uv' if uv else 'pip'}; python {python}", flush=True)
    for fam in resolved:
        spec = fams[fam]
        pins, no_deps = load_pins(repo, spec)
        env = env_dir(base, fam)
        print(f"=== {fam} -> {env}", flush=True)
        if fresh and env.exists():
            shutil.rmtree(guard(env, base / "envs", "environment"))
        py = env_python(env)
        if not py.exists():
            sh(venv_argv(python, env, uv), env=runenv)
        steps = plan(spec, pins, no_deps, repo=repo, pip=pip_prefix(py, uv), workdir=env, torch_index=index,
                     tag=tag, uv=bool(uv))
        execute(steps, family=fam, spec=spec, pins=pins, no_deps=no_deps, repo=repo, py=py,
                freeze_cmd=freeze_argv(py, uv), freeze_out=env / "freeze.txt", runenv=runenv, cwd=env)
    return resolved


def check(names, *, base: Path, repo: Path = ROOT, config: Path = CONFIG, use_uv: bool = True) -> int:
    """Import check and pin check of built environments; 0 when all pass."""
    fams, _ = load_config(config)
    runenv, uv, status = _runenv(base), (shutil.which("uv") if use_uv else None), 0
    for fam in (resolve_family(fams, n) for n in names):
        spec, env = fams[fam], env_dir(base, fam)
        py = env_python(env)
        if not py.exists():
            print(f"{fam}: no environment at {env} (python scripts/envs.py build {fam})", flush=True)
            status = 1
            continue
        pins, _ = load_pins(repo, spec)
        freeze = subprocess.run([str(a) for a in freeze_argv(py, uv)], capture_output=True, text=True,
                                env=runenv).stdout
        bad = pin_mismatches(freeze, pins)
        print(f"{fam}: " + (f"{len(bad)} pin(s) not met:\n  " + "\n  ".join(bad) if bad else "all pins met"), flush=True)
        r = subprocess.run(check_argv(py, spec), env=runenv, cwd=env)
        status |= int(bool(bad) or r.returncode != 0)
    return status


def kernel_install(repo, name: str, out, python: str = sys.executable) -> str:
    """Kaggle: install family ``name`` (or its pip extra) into this kernel's own python with the plan above, keeping
    Kaggle's CUDA torch (stops if it is not the pinned version); the package list goes to ``out/pip_freeze.txt``."""
    repo = Path(repo)
    fams, _ = load_config(repo / "configs" / "families.yaml")
    fam = resolve_family(fams, name)
    spec = fams[fam]
    pins, no_deps = load_pins(repo, spec)
    work = Path(tempfile.mkdtemp(prefix=f"envs-{fam}-"))
    steps = plan(spec, pins, no_deps, repo=repo, pip=pip_prefix(python, None), workdir=work, torch_index=None)
    execute(steps, family=fam, spec=spec, pins=pins, no_deps=no_deps, repo=repo, py=python,
            freeze_cmd=freeze_argv(python, None), freeze_out=Path(out) / "pip_freeze.txt")
    return fam


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "check"):
        p = sub.add_parser(name)
        p.add_argument("families", nargs="+", help="family names in configs/families.yaml (or their pip extras)")
        p.add_argument("--base", help="folder that holds envs/ and cache/ (default: MNARFM_BASE, else the repo's parent)")
        p.add_argument("--config", default=str(CONFIG))
        p.add_argument("--no-uv", action="store_true", help="use python -m venv and pip even if uv is on PATH")
    b = sub.choices["build"]
    b.add_argument("--cpu", action="store_true", help="CPU torch (CI)")
    b.add_argument("--cuda-tag", default=os.environ.get("MNARFM_CUDA_TAG"), help="e.g. cu128 (default: detected)")
    b.add_argument("--python", default=os.environ.get("MNARFM_ENV_PYTHON"),
                   help="interpreter for new environments (default: the main venv's, else this one)")
    b.add_argument("--main-python", default=os.environ.get("MNARFM_MAIN_PYTHON"),
                   help="the machine's main venv python, first source of the CUDA tag (default: build.main_python)")
    b.add_argument("--fresh", action="store_true", help="delete the environment first, then build it")
    a = ap.parse_args(argv)
    base = Path(a.base).resolve() if a.base else default_base()
    if a.cmd == "build":
        build(a.families, base=base, config=Path(a.config), cpu=a.cpu, cuda_tag=a.cuda_tag, python=a.python,
              main_python=a.main_python, use_uv=not a.no_uv, fresh=a.fresh)
        return 0
    return check(a.families, base=base, config=Path(a.config), use_uv=not a.no_uv)


if __name__ == "__main__":
    sys.exit(main())
