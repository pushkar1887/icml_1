"""Build processed series for one dataset (runs on GitHub Actions; raw files stay on the runner).

    python scripts/prepare_data.py --dataset d08_ett --raw data/raw --out data/processed
"""

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mnarfm import io  # noqa: E402
from mnarfm.data import BUILDERS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(BUILDERS))
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    series, meta = importlib.import_module(BUILDERS[a.dataset]).build(Path(a.raw) / a.dataset)
    out = Path(a.out) / f"{a.dataset}.parquet"
    io.save_series(series, out, meta)
    print(f"{a.dataset}: {len(series)} series, {sum(map(len, series))} points -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
