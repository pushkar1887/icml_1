"""Environment families (plan.md §12.4, §12.7): which Python environment runs which model.

``configs/families.yaml`` is the single source. The server's environment builder (``scripts/envs.py``), the Kaggle
launcher and the scheduler (``scripts/sched.py``) all read it, so adding a model or a family is one edit there, on any
machine. Schema (one entry per family)::

    families:
      <family>:
        models: [<payload.model / mnarfm.models.REGISTRY name>, ...]
        extra: <pip extra in pyproject.toml>
        pins: configs/pins/<family>.txt          # exact versions, requirements format
        no_deps: [<pip spec>, ...]                # pip install --no-deps after the extra (optional)
        post: [relax_tokenizers]                  # named post-install steps (optional)
        clones: [{name: ..., url: ..., commit: ...}]   # into third_party/<name> (optional)
        gpu_gb_hint: 2.5                          # first GPU-memory estimate per worker, GB (optional)
        imports: [<module>, ...]                  # upstream modules the build imports (optional)
        cpu_models: [<model>, ...]                # models that need no GPU: CPU jobs (optional)

    build: {torch_index: ..., cuda_tags: [...], main_python: ...}   # scripts/envs.py defaults (top level)
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "families.yaml"


def load(path: str | Path | None = None) -> dict[str, dict]:
    """The families map; refuses a model listed in two families (the environment of a unit must be unambiguous)."""
    import yaml

    fams = yaml.safe_load(Path(path or DEFAULT).read_text(encoding="utf-8"))["families"]
    owner: dict[str, str] = {}
    for fam, spec in fams.items():
        for model in spec.get("models", []):
            if model in owner:
                raise ValueError(f"model {model!r} is listed in families {owner[model]!r} and {fam!r}")
            owner[model] = fam
    return fams


def needs_gpu(model: str, families: dict[str, dict]) -> bool:
    """False for a family's ``cpu_models`` (classical baselines): the scheduler runs them on CPUs, not on a GPU."""
    return model not in families[family_of(model, families)].get("cpu_models", [])


def family_of(model: str, families: dict[str, dict]) -> str:
    for fam, spec in families.items():
        if model in spec.get("models", []):
            return fam
    raise KeyError(f"model {model!r} is in no family of configs/families.yaml")
