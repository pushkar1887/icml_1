"""Dataset builders (plan.md §9). Each module exposes ``build(raw_dir) -> (series, meta)``; raw files
are downloaded on the GitHub Actions runner only (rule 7) and never committed."""

BUILDERS = {
    "d00_synthetic": "mnarfm.data.d00_synthetic",
    "d08_ett": "mnarfm.data.d08_ett",
    "d09_weather": "mnarfm.data.d09_weather",
    "d11_pemsbay": "mnarfm.data.d11_pemsbay",
}
