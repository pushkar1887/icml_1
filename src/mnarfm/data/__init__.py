"""Dataset builders (plan.md §9). Each module exposes ``build(raw_dir) -> (series, meta)``; raw files
are downloaded on the GitHub Actions runner only (rule 7) and never committed."""

BUILDERS = {
    "d00_synthetic": "mnarfm.data.d00_synthetic",
    "d08_ett": "mnarfm.data.d08_ett",
    "d09_weather": "mnarfm.data.d09_weather",
    "d10_finance": "mnarfm.data.d10_finance",
    "d11_pemsbay": "mnarfm.data.d11_pemsbay",
    "d12_skab": "mnarfm.data.d12_skab",
}


# Licences that do not allow redistributing processed copies: rebuilt from source in every session,
# never committed (plan.md §19, 2026-12-03). ETDataset is CC BY-ND 4.0; the LSTNet exchange data has no licence.
BUILD_IN_SESSION = {"d08_ett", "d10_finance"}


def ensure(path) -> None:
    """Build a processed dataset if its parquet is missing, and check it against the committed hash."""
    import importlib
    import json
    from pathlib import Path

    from .. import io

    path = Path(path)
    if path.exists():
        return
    name = path.stem
    meta_path = path.with_suffix(".json")
    expected = json.loads(meta_path.read_text()).get("values_sha256") if meta_path.exists() else None
    series, meta = importlib.import_module(BUILDERS[name]).build(path.parent.parent / "raw" / name)
    got = io.values_sha256(series)
    if expected and got != expected:
        raise RuntimeError(f"{name}: rebuilt data differs from the committed hash; masks would not line up")
    io.save_series(series, path, meta)
