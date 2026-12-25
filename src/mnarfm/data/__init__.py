"""Dataset builders (plan.md §9). Each module exposes ``build(raw_dir) -> (series, meta)`` and, if the set has a
shadow series (plan.md §9.3), ``build_shadow(raw_dir)`` saved as ``<name>_shadow``. Raw files are downloaded on
the GitHub Actions runner only (rule 7) and never committed."""

import re

BUILDERS = {
    "d00_synthetic": "mnarfm.data.d00_synthetic",
    "d00_var": "mnarfm.data.d00_var",  # H12's panel with a known answer (V2 S0)
    "d01_camelsh": "mnarfm.data.d01_camelsh",
    "d02_aqs": "mnarfm.data.d02_aqs",
    "d03_coops": "mnarfm.data.d03_coops",
    "d04_wind": "mnarfm.data.d04_wind",
    "d05_penmanshiel": "mnarfm.data.d05_penmanshiel",
    "d06_sepsis": "mnarfm.data.d06_sepsis",
    "d07_cgm": "mnarfm.data.d07_cgm",
    "d08_ett": "mnarfm.data.d08_ett",
    "d09_weather": "mnarfm.data.d09_weather",
    "d10_finance": "mnarfm.data.d10_finance",
    "d11_pemsbay": "mnarfm.data.d11_pemsbay",
    "d01_camelsh_post": "mnarfm.data.d01_post",
    "d02_aqs_holdout": "mnarfm.data.d02_holdout",
    "d03_coops_holdout": "mnarfm.data.d03_holdout",
    "d04_wind_holdout": "mnarfm.data.d04_holdout",
    "d09_weather_2025": "mnarfm.data.d09_fresh",
    "d10_fx_fresh": "mnarfm.data.d10_fx_fresh",
    "d11_fresh": "mnarfm.data.d11_fresh",
    "d12_skab": "mnarfm.data.d12_skab",
}


# Licences that do not allow redistributing processed copies: rebuilt from source in every session,
# never committed (plan.md §19, 2026-12-03). ETDataset is CC BY-ND 4.0; the LSTNet exchange data has no licence.
BUILD_IN_SESSION = {"d08_ett", "d10_finance"}

# Processed files >= 50 MB (D1: ~0.3 GB) cannot go in git (rule 9). prepare.yml publishes them as assets of the
# campaign's public release (data-v1, data-v2, ...); the hash in the committed <name>.json still decides whether a
# copy is the right one.
RELEASE = "https://github.com/pushkar1887/icml_1/releases/download/data-{version}/{file}"

# Masks of the sets a config lists under ``mask_release`` (from S3 batch 2: D1's span masks ~140 MB, Tier B ~75 MB)
# are in the campaign's masks release (masks-v1, masks-v2, ...), one tar per run and dataset
# (<run_id>--<dataset>.tar, the json's ``release_asset``); the committed <mask_id>.json carries the mask file's
# sha256 (plan.md §19 2026-12-06).
RELEASE_MASKS = "https://github.com/pushkar1887/icml_1/releases/download/masks-{version}/{file}"

# Campaign folders: data/processed/<version>/<set>.parquet and data/masks/<version>/<set>/<mask_id>.parquet.
# A path without a version folder is from before the v1/v2 split (tag v1-archive) and belongs to v1.
_VERSION = re.compile(r"v\d+")


def campaign(folder) -> str:
    """``folder``'s name if it is a campaign folder (``v1``, ``v2``, ...), else ``v1``."""
    from pathlib import Path

    name = Path(folder).name
    return name if _VERSION.fullmatch(name) else "v1"


def data_root(path):
    """The ``data/`` folder of a processed-data path, with or without a campaign folder."""
    from pathlib import Path

    folder = Path(path).parent
    return folder.parent.parent if _VERSION.fullmatch(folder.name) else folder.parent


def mask_asset_name(path) -> str:
    from pathlib import Path

    path = Path(path)
    return f"{path.parent.name}--{path.name}"


def ensure_mask(path) -> None:
    """A mask file: the local copy (git, or just made), else the masks release, checked against the json.

    Release masks travel in one tar per (run, dataset), named in the json's ``release_asset``: GitHub's secondary
    rate limit stopped per-file uploads after 180 of ~490 (R014 prep attempt 4). The archive is fetched once per
    machine (``_archives/``, git-ignored) and each member is checked against its own ``file_sha256``."""
    import json
    import os
    import tarfile
    import urllib.request
    from pathlib import Path

    from .. import io

    path = Path(path)
    if path.exists():
        return
    meta_path = path.with_suffix(".json")
    if not meta_path.exists():
        raise FileNotFoundError(f"{path}: no mask file and no committed json")
    meta = json.loads(meta_path.read_text())
    expected = meta.get("file_sha256")
    if not expected:
        raise FileNotFoundError(f"{path}: not in git and its json has no file_sha256 (not a release mask)")
    # one temp file per process: the two GPU workers of a kernel reach a new mask at the same time; each
    # fetches and checks its own copy and the atomic replace leaves one identical file
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    archive = meta.get("release_asset")
    if archive:
        local = path.parent / "_archives" / archive
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            part = local.with_name(f"{local.name}.{os.getpid()}.part")
            urllib.request.urlretrieve(RELEASE_MASKS.format(version=campaign(path.parent.parent), file=archive), part)
            os.replace(part, local)
        with tarfile.open(local) as tf:
            tmp.write_bytes(tf.extractfile(path.name).read())
    else:
        urllib.request.urlretrieve(
            RELEASE_MASKS.format(version=campaign(path.parent.parent), file=mask_asset_name(path)), tmp)
    if io.file_sha256(tmp) != expected:
        tmp.unlink()
        raise RuntimeError(f"{path.name}: the release copy differs from the committed hash")
    os.replace(tmp, path)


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
        urllib.request.urlretrieve(RELEASE.format(version=campaign(path.parent), file=path.name), tmp)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    if expected and io.values_sha256(io.load_series(tmp)) != expected:
        tmp.unlink()
        raise RuntimeError(f"{path.name}: the release copy differs from the committed hash")
    tmp.replace(path)
    return True


def _laptop_guard(path) -> None:
    """AGENTS.md rule 8: the laptop is not a data store. Fetching a processed set (release) or rebuilding one from raw
    source into this repository's own ``data/`` runs only on Kaggle or Actions, or with ``MNARFM_ALLOW_RAW=1``.
    Paths outside the repository (tests' temporary folders) are not affected. R024: a local check called ``ensure``
    and pulled D1 (262 MB) and the raw D8 / D10 files onto the laptop."""
    import os
    from pathlib import Path

    if (os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working") or os.environ.get("GITHUB_ACTIONS")
            or os.environ.get("MNARFM_ALLOW_RAW")):
        return
    repo_data = Path(__file__).resolve().parents[3] / "data"
    try:
        Path(path).resolve().relative_to(repo_data)
    except ValueError:
        return
    raise RuntimeError(f"{path} is not local and would be fetched or rebuilt from raw data on this machine; the laptop "
                       "holds no raw data (AGENTS.md rule 8): run on Kaggle or Actions, or set MNARFM_ALLOW_RAW=1")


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
    _laptop_guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if name not in BUILD_IN_SESSION and expected and _from_release(path, expected):
        return
    module, fn = builder(name)
    series, meta = getattr(module, fn)(data_root(path) / "raw" / name.removesuffix("_shadow"))
    got = io.values_sha256(series)
    if expected and got != expected:
        raise RuntimeError(f"{name}: rebuilt data differs from the committed hash; masks would not line up")
    committed = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if committed.get("spec_sha256"):  # V2 jsons: the structure must match too (timestamps, entities, splits)
        probe = {**meta, "n_entities": len(series), "lengths": [int(len(y)) for y in series], "values_sha256": got}
        if io.spec_sha256(probe) != committed["spec_sha256"]:
            raise RuntimeError(f"{name}: rebuilt data's specification differs from the committed json "
                               f"({io.compare_meta(probe, committed)['spec_keys_differing']})")
    io.save_series(series, path, meta)
