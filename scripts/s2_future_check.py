"""S2 delivered-vs-read check of the known-future covariate input (R025; plan.md §19 2026-12-24).

    python scripts/s2_future_check.py units      # -> units/v2/R025_s2fut_<model>.json (from R023's D0-VAR units)
    python scripts/s2_future_check.py report --pulled data/tmp/R025 --dest results/v2/tables/S2/future_check.csv

Same D0-VAR windows as R023 (channel x_t = rho y_t + sqrt(1 - rho^2) eta_t, known over the gap), at rho = 0.5 and 0.9,
M2a up / down at b in {0, 1, inf}, m = 30%. Three arms per unit:
  mnar+fut      the channel over the context and the gap (R023's MC-future; a repeat, so it must equal R023 exactly)
  mnar+futperm  the gap block permuted in time inside each window (same values, same horizon mean and sd)
  mnar+futswap  each onset gets another onset's gap block (a seeded derangement)
A model whose forecast reads the horizon values must move under futperm and futswap. A model that sees the horizon
only through a per-variate scaler (Moirai 2.0's reading of the upstream code: forecast tokens attend to time <= the
last context patch; the scaler's mean and sd include the horizon) must not move under futperm and moves slightly under
futswap. Report: per model x cell x arm, mean |median - median(fut)| in units of the target's sd (1 for D0-VAR), its
max, and the R023 repeat difference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["chronos2", "t0", "moirai2"]
ARMS = ["mnar+fut", "mnar+futperm", "mnar+futswap"]
GROUPS = {"g1": 0.5, "g3": 0.9}  # R023's rho groups (d0var.RHOS = 0.3, 0.5, 0.7, 0.9)


def build_units():
    for model in MODELS:
        src = json.loads((ROOT / f"units/v2/R023_s1var_{model}.json").read_text())
        out = []
        for u in src:
            kind, tag, g, _, arm = u["config_id"].split("|")
            if arm != "MCfut" or g not in GROUPS or "-polar" in tag:
                continue
            p = {**u["payload"], "arms": ARMS}
            out.append({"run_id": "R025_s2fut", "config_id": f"s2fut|{tag}|{g}|{model}", "shard_id": 0,
                        "cost": u["cost"] * 3, "payload": p})
        dst = ROOT / f"units/v2/R025_s2fut_{model}.json"
        dst.write_text(json.dumps(out))
        print(f"{model}: {len(out)} units -> {dst.relative_to(ROOT)}", file=sys.stderr)


def _medians(df: pd.DataFrame) -> pd.DataFrame:
    q = np.stack(df["q"].to_numpy())
    return df.assign(med=q[:, 4])[["config_id", "arm", "entity", "onset", "step", "med"]]


def report(pulled: Path, dest: Path, r023: Path):
    rows = []
    for model in MODELS:
        files = sorted((pulled / model).rglob("part-*.parquet"))
        if not files:
            print(f"{model}: no outputs under {pulled / model}", file=sys.stderr)
            continue
        df = _medians(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
        ref = None
        rfiles = sorted((r023 / model).rglob("part-*.parquet"))
        if rfiles:
            ref = _medians(pd.concat([pd.read_parquet(f) for f in rfiles], ignore_index=True))
            ref = ref[ref.arm == "mnar+fut"]
            ref["cell"] = ref.config_id.str.split("|").str[1] + "|" + ref.config_id.str.split("|").str[2]
        df["cell"] = df.config_id.str.split("|").str[1] + "|" + df.config_id.str.split("|").str[2]
        key = ["cell", "entity", "onset", "step"]
        w = df.pivot_table(index=key, columns="arm", values="med")
        for cell, sub in w.groupby(level="cell"):
            row = {"model": model, "cell": cell, "rho": GROUPS[cell.split("|")[1]], "n": len(sub)}
            for arm in ARMS[1:]:
                d = (sub[arm] - sub["mnar+fut"]).abs()
                row[f"{arm}_mean_abs"] = float(d.mean())
                row[f"{arm}_max_abs"] = float(d.max())
            if ref is not None:
                r = ref[ref.cell == cell].set_index(key)["med"]
                j = sub["mnar+fut"].to_frame().join(r.rename("r023"), how="inner")
                row["repeat_n"] = len(j)
                row["repeat_max_abs"] = float((j["mnar+fut"] - j["r023"]).abs().max()) if len(j) else np.nan
            rows.append(row)
    out = pd.DataFrame(rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(out.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("units")
    r = sub.add_parser("report")
    r.add_argument("--pulled", required=True, type=Path, help="folder with <model>/... runner outputs of R025")
    r.add_argument("--r023", type=Path, default=ROOT / "data/tmp/R023", help="R023's pulled outputs (repeat check)")
    r.add_argument("--dest", required=True, type=Path)
    a = ap.parse_args()
    if a.cmd == "units":
        build_units()
    else:
        report(a.pulled, a.dest, a.r023)


if __name__ == "__main__":
    main()
