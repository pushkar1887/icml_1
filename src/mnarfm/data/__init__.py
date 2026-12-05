"""Dataset builders (plan.md §9). Each module exposes ``build(raw_dir) -> (series, meta)`` and, if the set has a
shadow series (plan.md §9.3), ``build_shadow(raw_dir)`` saved as ``<name>_shadow``. Raw files are downloaded on
the GitHub Actions runner only (rule 7) and never committed."""

BUILDERS = {
    "d00_synthetic": "mnarfm.data.d00_synthetic",
    "d01_camelsh": "mnarfm.data.d01_camelsh",
    "d08_ett": "mnarfm.data.d08_ett",
    "d09_weather": "mnarfm.data.d09_weather",
    "d10_finance": "mnarfm.data.d10_finance",
    "d11_pemsbay": "mnarfm.data.d11_pemsbay",
    "d12_skab": "mnarfm.data.d12_skab",
}


# Licences that do not allow redistributing processed copies: rebuilt from source in every session,
# never committed (plan.md §19, 2026-12-03). ETDataset is CC BY-ND 4.0; the LSTNet exchange data has no licence.
BUILD_IN_SESSION = {"d08_ett", "d10_finance"}

# Processed files >= 50 MB (D1: ~0.3 GB) cannot go in git (rule 9). prepare.yml publishes them as assets of this
# public release; the hash in the committed <name>.json still decides whether a copy is the right one.
RELEASE = "https://github.com/pushkar1887/icml_1/releases/download/data-v1/{file}"


def builder(name: str):
    """(module, function name) that builds ``name``; ``<set>_shadow`` is the set's ``build_shadow``."""
    import importlib

    if name.endswith("_shadow"):
        return importlib.import_module(BUILDERS[name[: -len("_shadow")]]), "build_shadow"
    return importlib.import_module(BUILDERS[name]), "build"


def _from_release(path, expected: str | None) -> bool:
    """Download ``path`` from the data release; keep it only if its values hash matches. False if absent."""
    import urllib.error
    import urllib.request

    from .. import io

    tmp = path.with_name(path.name + ".part")
    try:
        urllib.request.urlretrieve(RELEASE.format(file=path.name), tmp)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    if expected and io.values_sha256(io.load_series(tmp)) != expected:
        tmp.unlink()
        raise RuntimeError(f"{path.name}: the release copy differs from the committed hash")
    tmp.replace(path)
    return True


def ensure(path) -> None:
    """Make a processed dataset available: the local file, else the data release (large sets), else a rebuild
    from source (licence-restricted sets); always checked against the committed hash."""
    import json
    from pathlib import Path

    from .. import io

    path = Path(path)
    if path.exists():
        return
    name = path.stem
    meta_path = path.with_suffix(".json")
    expected = json.loads(meta_path.read_text()).get("values_sha256") if meta_path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    if name not in BUILD_IN_SESSION and expected and _from_release(path, expected):
        return
    module, fn = builder(name)
    series, meta = getattr(module, fn)(path.parent.parent / "raw" / name.removesuffix("_shadow"))
    got = io.values_sha256(series)
    if expected and got != expected:
        raise RuntimeError(f"{name}: rebuilt data differs from the committed hash; masks would not line up")
    io.save_series(series, path, meta)
