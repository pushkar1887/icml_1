"""aggregate_v2 + s2_precision one dataset at a time, then the cross-set tables from the concatenation. CPU only.

    python scripts/aggregate_v2_by_dataset.py --out-dir <part> [--out-dir ...] --run-id R024_S2 \
        --units u1.json [--units ...] --dest <dir> [--caps caps.csv] [--data-dir data/processed/v2] [--no-precision]

Why: R024's pooled aggregation (35 M rows of six parts, T-now quantile arrays and strings as Python objects) was
killed for memory on a 30 GB Kaggle CPU kernel. Every table of aggregate_v2 is per dataset except ``pooled``
(random effects across sets) and ``h2c`` (built from h2); s2_precision's are per dataset except ``precision_h1c``
(cells across sets). Each set runs in its own process (memory is returned), its CSVs are concatenated, and the
three cross-set tables are rebuilt from the concatenated h1 / h2. Bootstrap draws are seeded per set, so CIs differ
from a single run's by resampling noise only.

Output: ``<dest>/tables/*.csv`` (aggregate_v2's names), ``<dest>/precision/*.csv``, ``<dest>/by_dataset/<set>/`` and
``<dest>/by_dataset_status.csv`` (return code per set and step; a failed set does not stop the others).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def datasets_of(units_files, run_id) -> list[str]:
    out = []
    for f in units_files:
        for u in json.loads(Path(f).read_text(encoding="utf-8")):
            kind = u["config_id"].split("|")[0]
            if u["run_id"] == run_id and kind != "leak":  # leakage checks alone give aggregate_v2 nothing to score
                out.append(u["config_id"].split("|")[1])
    return list(dict.fromkeys(out))


def _read(p: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def combine(dirs: list[Path], dest: Path) -> dict[str, pd.DataFrame]:
    names = sorted({f.name for d in dirs for f in d.glob("*.csv")})
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for n in names:
        parts = [x for x in (_read(d / n) for d in dirs) if not x.empty]
        out[n.removesuffix(".csv")] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", action="append", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--units", action="append", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--caps", default=None)
    ap.add_argument("--data-dir", default="data/processed/v2")
    ap.add_argument("--no-precision", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest)
    py, status = sys.executable, []
    sets = datasets_of(a.units, a.run_id)
    print("sets:", sets, flush=True)
    for ds in sets:
        d = dest / "by_dataset" / ds.replace("@", "-")
        steps = [("aggregate", [py, str(ROOT / "scripts" / "aggregate_v2.py"),
                                *[x for o in a.out_dir for x in ("--out-dir", o)], "--run-id", a.run_id,
                                "--data-dir", a.data_dir, "--dest", str(d / "tables"), "--dataset", ds,
                                *[x for u in a.units for x in ("--units", u)]])]
        if not a.no_precision:
            steps.append(("precision", [py, str(ROOT / "scripts" / "s2_precision.py"), "--out-dir", *a.out_dir,
                                        "--run-id", a.run_id, "--units", *a.units, "--agg-dir", str(d / "tables"),
                                        "--dest", str(d / "precision"), "--data-dir", a.data_dir, "--dataset", ds,
                                        *(["--caps", a.caps] if a.caps else [])]))
        for name, cmd in steps:
            d.mkdir(parents=True, exist_ok=True)
            with open(d / f"{name}.txt", "w") as log:
                r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            status.append({"dataset": ds, "step": name, "returncode": r.returncode})
            print(f"{ds} {name}: {r.returncode}", flush=True)
            if r.returncode:
                print((d / f"{name}.txt").read_text()[-1500:], flush=True)
                break
    pd.DataFrame(status).to_csv(dest / "by_dataset_status.csv", index=False)

    agg = _module("aggregate_v2")
    dirs = sorted((dest / "by_dataset").glob("*/tables"))
    tables = combine(dirs, dest / "tables")
    h1, h2 = tables.get("h1", pd.DataFrame()), tables.get("h2", pd.DataFrame())
    tables["pooled"] = agg.pooled_table(h1, h2)
    tables["h2c"] = agg.h2c_table(h2) if not h2.empty else pd.DataFrame()
    for k, v in tables.items():
        v.to_csv(dest / "tables" / f"{k}.csv", index=False)
    if not a.no_precision:
        prec = combine(sorted((dest / "by_dataset").glob("*/precision")), dest / "precision")
        prec["precision_h1c"] = _module("s2_precision").precision_h1c(h1, h2)
        for k, v in prec.items():
            v.to_csv(dest / "precision" / f"{k}.csv", index=False)
    bad = [s for s in status if s["returncode"]]
    print(f"{len(sets)} sets, {len(bad)} failed steps; tables: {sorted(tables)}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
