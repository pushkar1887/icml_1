"""Build processed series for one dataset, and its shadow if it has one (runs on GitHub Actions; raw files
stay on the runner).

    python scripts/prepare_data.py --dataset d08_ett --raw data/raw --out data/processed
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mnarfm import io  # noqa: E402
from mnarfm.data import BUILDERS  # noqa: E402


def save(name: str, series, meta, out_dir: Path, reference: Path | None = None) -> None:
    out = out_dir / f"{name}.parquet"
    old_meta = out.with_suffix(".json")
    if old_meta.exists():  # a rebuild must reproduce the committed values exactly (masks depend on them)
        expected = json.loads(old_meta.read_text()).get("values_sha256")
        if expected and expected != io.values_sha256(series):
            sys.exit(f"{name}: values differ from the committed hash; refusing to overwrite (source changed?)")
    ref = None if reference is None else reference / f"{name}.json"
    if ref is not None and ref.exists():  # V1-vs-V2 comparison (plan.md §17 Q23): recorded, explained before masks
        probe = {**meta, "n_entities": len(series), "lengths": [int(len(y)) for y in series],
                 "values_sha256": io.values_sha256(series)}
        cmp = io.compare_meta(probe, json.loads(ref.read_text()))
        meta = {**meta, "reference_comparison": {"reference": ref.as_posix(), **cmp}}
        verdict = "identical" if cmp["values_equal"] and cmp["spec_equal"] else "DIFFERS"
        print(f"{name} vs {ref.as_posix()}: {verdict} (values equal: {cmp['values_equal']}, spec keys differing: "
              f"{cmp['spec_keys_differing'] or 'none'}) — every difference must be explained before masks are made",
              flush=True)
    elif ref is not None:
        print(f"{name}: no reference build at {ref.as_posix()}", flush=True)
    io.save_series(series, out, meta)
    print(f"{name}: {len(series)} series, {sum(map(len, series))} points -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(BUILDERS))
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/v2")
    ap.add_argument("--no-shadow", action="store_true", help="skip the shadow series of a Tier R set")
    ap.add_argument("--reference", default=None,
                    help="folder of an earlier campaign's builds to compare with (default: data/processed/v1 when "
                         "--out is a later campaign folder; 'none' to skip)")
    a = ap.parse_args()
    out = Path(a.out)
    if a.reference is None:
        a.reference = "none" if out.name in ("v1", "processed") else str(out.parent / "v1")
    reference = None if a.reference == "none" else Path(a.reference)
    module = importlib.import_module(BUILDERS[a.dataset])
    raw = Path(a.raw) / a.dataset
    save(a.dataset, *module.build(raw), out, reference)
    if hasattr(module, "build_shadow") and not a.no_shadow:  # plan.md §9.3: <set>_shadow, same entities and grid
        save(f"{a.dataset}_shadow", *module.build_shadow(raw), out, reference)


if __name__ == "__main__":
    main()
