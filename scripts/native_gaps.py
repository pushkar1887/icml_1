"""Native (raw) gap statistics per dataset and period (plan.md §5.2 "Durations"; §11.2 R4, R5, R22).

    python scripts/native_gaps.py --data-dir data/processed/v2 --out results/v2/tables/S0/native_gaps.csv

For every dataset json in ``--data-dir`` and every named period of its ``split_index`` (plus ``all``): the number of
native gaps (interior NaN runs; runs touching a series' first or last point are not gaps), the raw-missing share, the
median / 90th / 99th percentile / longest duration, the share of single-point gaps, the share of long gaps
(≥ 24 steps and ≥ the dataset's context length L) and the share of gap points inside long gaps; for sets whose entities
share one time grid (equal lengths), the share of native-missing points at times when ≥ 2 entities are missing
(simultaneous multi-sensor gaps). The empirical-duration pool (R5) is the calibration period; ``ks_vs_calibration``
compares each other period's duration distribution with it (the "checked against held-out native gaps" step).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import io  # noqa: E402
from mnarfm.data import ensure  # noqa: E402
from mnarfm.masks import native_gap_lengths  # noqa: E402

DEFAULT_L = 512


def period_stats(ys, L: int) -> dict:
    g = native_gap_lengths(ys)
    n = sum(len(y) for y in ys)
    raw = sum(int((~np.isfinite(y)).sum()) for y in ys)
    out = {"n_points": n, "raw_missing_share": raw / n if n else float("nan"), "n_gaps": int(g.size)}
    if g.size:
        out.update(median=float(np.median(g)), p90=float(np.quantile(g, 0.9)), p99=float(np.quantile(g, 0.99)),
                   longest=int(g.max()), single_point_share=float(np.mean(g == 1)),
                   long24_share=float(np.mean(g >= 24)), longL_share=float(np.mean(g >= L)),
                   points_in_long24_share=float(g[g >= 24].sum() / g.sum()))
    lengths = {len(y) for y in ys}
    if len(ys) > 1 and len(lengths) == 1:
        miss = np.stack([~np.isfinite(y) for y in ys])
        k = miss.sum(axis=0)
        tot = miss.sum()
        out["simultaneous_share"] = float(miss[:, k >= 2].sum() / tot) if tot else 0.0
    return out, g


def dataset_rows(path: Path, L: int) -> list[dict]:
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    ensure(path)
    ys = io.load_series(path)
    periods = {"all": None, **{k: v for k, v in (meta.get("split_index") or {}).items()
                                if isinstance(v, (list, tuple)) and len(v) == 2}}
    rows, cal = [], None
    for name, span in periods.items():
        sl = ys if span is None else [y[int(span[0]) : int(span[1])] for y in ys]
        st, g = period_stats(sl, L)
        if name == "calibration":
            cal = g
        rows.append({"dataset": meta.get("name", path.stem), "period": name, **st, "_g": g})
    for r in rows:
        g = r.pop("_g")
        if cal is not None and r["period"] not in ("calibration", "all") and g.size and cal.size:
            r["ks_vs_calibration"] = float(ks_2samp(g, cal).statistic)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", default="{}", help='JSON map dataset -> L, e.g. \'{"d10_finance": 256}\' (default 512)')
    ap.add_argument("--datasets", nargs="*", default=None, help="only these dataset names (default: every json)")
    a = ap.parse_args()
    Ls = json.loads(a.L)
    rows = []
    out = Path(a.out)
    if out.exists() and a.datasets:  # one table for the campaign: replace these datasets' rows, keep the others
        old = pd.read_csv(out)
        rows = old[~old["dataset"].isin(a.datasets)].to_dict("records")
    for j in sorted(Path(a.data_dir).glob("*.json")):
        if a.datasets is not None and j.stem not in a.datasets:
            continue
        p = j.with_suffix(".parquet")
        if not p.exists() and not j.exists():
            continue
        try:
            rows += dataset_rows(p, int(Ls.get(j.stem, DEFAULT_L)))
        except FileNotFoundError as e:  # a release-only file that cannot be fetched here
            print(f"{j.stem}: skipped ({e})", file=sys.stderr)
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        cols = ["dataset", "period", "raw_missing_share", "n_gaps", "median", "p90", "p99", "longest", "single_point_share"]
        print(df.reindex(columns=cols).to_string(index=False))  # a set with no native gap has no duration columns


if __name__ == "__main__":
    main()
