"""H13: is each D10 Exchange series (``exchange/k``) the FRED H.10 rate ``d10_fx_fresh`` builds as ``exchange/k``?

    python scripts/check_fx_parent.py [--data-dir data/processed/v2] [--end YYYY-MM-DD]

Runs on GitHub Actions: the parent ``d10_finance`` is rebuilt in session through ``mnarfm.data.ensure`` (which refuses on
the laptop, AGENTS.md rule 8). FRED files go to a temporary folder, never into ``data/``. The currencies, codes and
orientation come from ``mnarfm.data.d10_fx_fresh.RATES``, so the check tests exactly what the fresh builder pairs.

The parent has no dates (LSTNet's exchange_rate.txt: 7,588 rows from January 1990; its calendar is not documented), so
its rows are aligned to FRED dates by their values: row i goes to the date, at or after row i - 1's and within a short
look-ahead, whose rates (U.S. dollars per unit) are closest in median absolute log ratio over the currencies FRED
records that day; the row counts as aligned when that median is below ``ALIGN_TOL`` (H.10 quotes carry 4-6 digits, so a
true match sits near 1e-5 and the neighbouring day near 3e-3). The median over eight currencies keeps one mislabelled or
inverted currency from steering the alignment, so each currency is then tested on the aligned rows:
corr(parent k, FRED k) > 0.999 and |median(parent k / FRED k) - 1| < 0.01. At least ``MIN_ALIGNED`` of the parent's rows
must align. Exit code 1 on any failure. The aligned date range is the parent's calendar (printed).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import io  # noqa: E402
from mnarfm.data import d10_fx_fresh as fx  # noqa: E402
from mnarfm.data import ensure  # noqa: E402

PARENT_START = pd.Timestamp("1990-01-01")
ALIGN_TOL = 5e-4      # median |log(parent / FRED)| of an aligned row
LOOK, FIRST_LOOK, RECOVER = 10, 30, 260  # FRED dates searched per row: usual, first row, after a miss
MIN_CORR, MAX_RATIO_DEV, MIN_ALIGNED = 0.999, 0.01, 0.5  # R030 attempt 1: 55% of the parent's rows align (rows on no-quote days); the per-currency test is the check


def fred_panel(raw_dir, start, end) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """FRED dates in [start, end] with at least one recorded rate, and the (dates, 8) rates in U.S. dollars per unit,
    in the parent's order (NaN where FRED records none)."""
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    grid = pd.bdate_range(start, end)
    cols = [fx._series(fx.fetch(code, start, end, raw_dir), code, rec, grid) for code, rec in fx.RATES.values()]
    panel = np.stack(cols, axis=1)
    keep = np.isfinite(panel).any(axis=1)
    return grid[keep], panel[keep]


def align(parent: np.ndarray, fred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """parent (N, K), fred (M, K), same orientation -> (j, cost): row i's FRED index (non-decreasing; a repeated row may
    share its predecessor's date) and the median over recorded currencies of |log(parent / fred)| there. A row with no
    date below ``ALIGN_TOL`` within ``RECOVER`` dates keeps its predecessor's index, with the best cost found."""
    lp, lf = np.log(parent), np.log(fred)
    j_of, cost = np.zeros(len(lp), int), np.full(len(lp), np.inf)
    j = 0
    for i, row in enumerate(lp):
        for width in (FIRST_LOOK if i == 0 else LOOK, RECOVER):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                c = np.nanmedian(np.abs(lf[j : j + width] - row), axis=1)
            if np.isfinite(c).any():
                k = int(np.nanargmin(c))
                cost[i] = min(cost[i], c[k])
                if c[k] < ALIGN_TOL:
                    j += k
                    break
        j_of[i] = j
    return j_of, cost


def compare(parent: np.ndarray, fred: np.ndarray, j: np.ndarray, ok: np.ndarray) -> pd.DataFrame:
    rows = []
    for k, (currency, (code, rec)) in enumerate(fx.RATES.items()):
        p, f = parent[ok, k], fred[j[ok], k]
        both = np.isfinite(p) & np.isfinite(f)
        p, f = p[both], f[both]
        corr = float(np.corrcoef(p, f)[0, 1]) if len(p) > 2 else np.nan
        ratio = float(np.median(p / f)) if len(p) else np.nan
        rows.append({"entity": fx.ENTITIES[k], "currency": currency, "fred": code, "reciprocal": rec, "n": int(len(p)),
                     "corr": corr, "median_ratio": ratio,
                     "pass": bool(corr > MIN_CORR and abs(ratio - 1) < MAX_RATIO_DEV)})
    return pd.DataFrame(rows)


def load_parent(data_dir) -> np.ndarray:
    """(N, 8) parent rates in ``fx.ENTITIES`` order, read as every consumer reads it (``ensure``, then the file)."""
    path = Path(data_dir) / f"{fx.PARENT}.parquet"
    ensure(path)
    names = [str(n) for n in json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["entities"]]
    ys = io.load_series(path)
    return np.stack([np.asarray(ys[names.index(e)], float) for e in fx.ENTITIES], axis=1)


def check(parent: np.ndarray, raw_dir, end) -> tuple[bool, pd.DataFrame, dict]:
    dates, fred = fred_panel(raw_dir, PARENT_START, end)
    j, cost = align(parent, fred)
    ok = cost < ALIGN_TOL
    table = compare(parent, fred, j, ok)
    used = dates[j[ok]]
    info = {"parent_rows": len(parent), "aligned": int(ok.sum()), "aligned_share": float(ok.mean()),
            "first_date": str(used[0].date()) if ok.any() else None,
            "last_date": str(used[-1].date()) if ok.any() else None,
            "rows_sharing_a_date": int((np.diff(j[ok]) == 0).sum()),
            "fred_dates_skipped": int(len(dates[(dates >= used[0]) & (dates <= used[-1])]) - len(set(j[ok])))
            if ok.any() else None}
    passed = bool(table["pass"].all() and info["aligned_share"] >= MIN_ALIGNED)
    return passed, table, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "processed" / "v2"))
    ap.add_argument("--end", default=str((fx.START - pd.Timedelta(days=1)).date()),
                    help="last FRED date fetched (the parent's last date is not documented; default: the day before "
                         "the fresh period)")
    a = ap.parse_args(argv)
    parent = load_parent(a.data_dir)
    with tempfile.TemporaryDirectory(prefix="fx_parent_") as raw:
        passed, table, info = check(parent, raw, pd.Timestamp(a.end))
    print(json.dumps(info))
    print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"aligned rows: {info['aligned']} of {info['parent_rows']} (need >= {MIN_ALIGNED:.0%}); per currency: corr > "
          f"{MIN_CORR}, |median ratio - 1| < {MAX_RATIO_DEV}")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
