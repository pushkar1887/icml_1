"""Eligible T-fc windows per dataset (the ``--caps`` of scripts/s2_precision.py): how many test windows S3 could use.

    python scripts/s2_caps.py --config configs/v2/S2_pilot.yaml --dest caps.csv

A cap is the window count ``build_units`` would draw with ``n_windows = all`` under the config's own split, span,
stride and entity filter (the same ``sample_windows`` call), so "windows needed > cap" means the set cannot reach the
target precision at any size (R024 prediction 4: D8 already uses every window). Needs the processed series
(``ensure``: release or in-session rebuild), so it runs where aggregate_v2 runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_units", ROOT / "scripts" / "build_units.py")
bu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bu)  # also puts src/ on sys.path


def caps(cfg: dict) -> pd.DataFrame:
    datasets = list(dict.fromkeys(ds for blk in cfg["blocks"] for ds in blk["datasets"]))
    rows = []
    for ds in datasets:
        L, H = bu.per_ds(cfg["L"], ds), bu.per_ds(cfg["H"], ds)
        dpath = f"{cfg['data_dir']}/{bu.base_of(ds)}.parquet"
        bu.ensure(dpath)
        ys = bu.io.load_series(dpath)
        meta_path = Path(dpath).with_suffix(".json")
        split = bu.resolve_split(cfg, ds, meta_path)
        ents = bu.entity_filter(cfg, ds, meta_path)
        wins = bu.sample_windows(ys, L, H, split, bu.per_ds(cfg["stride"], ds), None,
                                 seed=cfg.get("window_seed", cfg["run_id"]), entities=ents)
        rows.append({"dataset": ds, "cap": len(wins), "L": L, "H": H,
                     "pilot_n": bu.per_ds(cfg["n_windows"], ds)})
        print(f"{ds}: {len(wins)} eligible windows", file=sys.stderr)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    out = caps(cfg)
    Path(a.dest).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.dest, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
