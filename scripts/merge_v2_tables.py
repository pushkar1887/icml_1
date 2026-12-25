"""Replace one set's rows of some tasks in an aggregate_v2 / s2_precision output by a rerun's, then rebuild the
cross-set tables. CPU only, tables only (no data, so it runs on the laptop).

    python scripts/merge_v2_tables.py --base <R024 pool agg> --patch <R024b pool agg> \
        --dataset d08_ett@ETTh1 --tasks tnow tnowretro tnowmc --dest results/v2/tables/S2/R024

Why (R024b): R024's d08_ett@ETTh1 T-now units forecast ETTm1 gaps (onset-key bug); R024b reran exactly those units.
Every row of ``--base`` whose dataset is ``--dataset`` and whose task is in ``--tasks`` is dropped and the matching
rows of ``--patch`` are appended; tables without a task column are copied from the base. ``pooled``, ``h2c`` and
``precision_h1c`` (built across sets) are rebuilt from the merged ``h1`` / ``h2``. Reads ``<dir>/tables/*.csv`` and
``<dir>/precision/*.csv``; writes the same layout plus ``merge_report.csv`` (rows dropped and added per table).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REBUILT = {"pooled", "h2c", "precision_h1c"}


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(p: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _hit(df: pd.DataFrame, dataset: str, tasks: set) -> pd.Series:
    return (df["dataset"] == dataset) & df["task"].isin(tasks)


def merge(base: Path, patch: Path, dest: Path, dataset: str, tasks: list[str]) -> pd.DataFrame:
    tasks, report, merged = set(tasks), [], {}
    for sub in ("tables", "precision"):
        (dest / sub).mkdir(parents=True, exist_ok=True)
        for f in sorted((base / sub).glob("*.csv")):
            name = f.stem
            if name in REBUILT:
                continue
            b, p = _read(f), _read(patch / sub / f.name)
            if b.empty or not {"dataset", "task"} <= set(b.columns):
                out, dropped, added = b, 0, 0
            else:
                keep = b[~_hit(b, dataset, tasks)]
                new = p[_hit(p, dataset, tasks)] if not p.empty and {"dataset", "task"} <= set(p.columns) else p.iloc[0:0]
                out = pd.concat([keep, new], ignore_index=True) if not new.empty else keep
                dropped, added = len(b) - len(keep), len(new)
            merged[name] = out
            out.to_csv(dest / sub / f.name, index=False)
            report.append({"table": f"{sub}/{name}", "rows_base": len(b), "dropped": dropped, "added": added,
                           "rows_out": len(out)})
    agg, prec = _module("aggregate_v2"), _module("s2_precision")
    h1, h2 = merged.get("h1", pd.DataFrame()), merged.get("h2", pd.DataFrame())
    rebuilt = {"tables/pooled": agg.pooled_table(h1, h2),
               "tables/h2c": agg.h2c_table(h2) if not h2.empty else pd.DataFrame(),
               "precision/precision_h1c": prec.precision_h1c(h1, h2)}
    for k, v in rebuilt.items():
        v.to_csv(dest / f"{k}.csv", index=False)
        report.append({"table": k, "rows_base": len(_read(base / f"{k}.csv")), "dropped": None, "added": None,
                       "rows_out": len(v)})
    rep = pd.DataFrame(report)
    rep.to_csv(dest / "merge_report.csv", index=False)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    a = ap.parse_args()
    print(merge(Path(a.base), Path(a.patch), Path(a.dest), a.dataset, a.tasks).to_string(index=False))


if __name__ == "__main__":
    main()
