"""Merge the S1 parts into the S1 tables and a readable report (plan.md §11 S1 row).

    python scripts/s1_report.py --parts <dir with cells_*.csv / checks_*.csv> --regression <dir of theory_checks.py>
                                --out results/v2/tables/S1

Writes ``checks.csv`` (every check row), ``cells_ar1.csv`` / ``cells_var.csv`` / ``cells_m3.csv`` / ``coverage.csv``,
``summary.json`` (pass counts; the MUST failures) and ``S1_report.md`` (the same in plain language). Adds the one
check that needs several φ: H4c's history term relative to T1's selection term grows with φ.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from mnarfm.s1.checks import Checks, spearman
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mnarfm.s1.checks import Checks, spearman

EXPLAIN = {
    "L17_rate": "the realised missing rate follows its Poisson-binomial law",
    "L21_coupling": "every strength of a direction uses the same uniforms (common random numbers)",
    "T1_all": "T1: the full-history predictor's bias on masked points equals the exact selection term",
    "T1_scored": "the same on the T-now targets (first H points of each gap)",
    "gapblind_bias": "the gap-blind predictor's bias equals its exact value (renewal over gap positions)",
    "oracle_bias": "the MNAR-aware oracle is unbiased",
    "oracle_exceed": "the oracle's 0.1 and 0.9 quantiles are exceeded 10% of the time on masked points",
    "oracle_crps": "the oracle's CRPS is never worse than the gap-blind one (identical when b = 0)",
    "oracle_beats": "the oracle is strictly better than the gap-blind predictor when b > 0 (z > 3)",
    "oracle_z2": "the oracle's standardised squared error averages 1",
    "disc_gapblind": "the grid reproduces the gap-blind mean φ^j·a (discretisation)",
    "fh_exceed": "the full-history quantile exceedances equal their exact values",
    "gapblind_exceed": "the gap-blind quantile exceedances equal their exact values",
    "H4c_sanity_phi0": "H4c sanity: no history term when φ = 0",
    "polar_share": "two-tail masks: the share of hidden points above the mean equals its exact value",
    "L4_probit": "L4: probit masks on Gaussian data give Heckman's closed-form recorded / missing moments",
    "logit_vs_probit": "logistic(b) and probit(b/1.702) masks give the same selection term (within 0.02σ)",
    "L20_dose_fh": "L20 / H2c shape: the selection term grows with b (Spearman ≥ 0.9)",
    "H2c_dose_gb": "H2c shape for the gap-blind reference: its distortion grows with b",
    "H4c_history_b": "H4c: the history term grows with b",
    "H4c_history_phi": "H4c: the history term relative to the selection term grows with φ",
    "H4d_markov": "H4d: the references' forecasts are identical under the C and D histories (D − C = 0 exactly)",
    "H4d_m0_arm": "H4d: random thinning that removes the onset's neighbour (arm B) costs the references CRPS",
    "VAR_rates": "D0-VAR masks meet their rate law",
    "VAR_T1_exact": "H12's law: a contemporaneous channel shrinks the selection term by exactly 1 − ρ² (Stein)",
    "VAR_kalman_first": "on a gap's first point the Kalman-with-channel equals the full-history predictor",
    "VAR_kalman_all": "the Kalman-with-channel bias ratio over all gap points vs 1 − ρ² (plan's criterion)",
    "M3_rate": "generative M3 meets its rate law",
    "M3_T1": "T1 holds under latent-regime selection with the induced recording probability",
    "coverage": "the production bootstrap's 95% CIs cover the known truth ≥ 95% − 3 s.e.",
    "coverage_t": "the candidate t-corrected interval (t_{G−1}, factor √(G/(G−1))) covers ≥ 95% − 3 s.e.",
}


def history_phi_checks(ar1: pd.DataFrame) -> pd.DataFrame:
    """H4c across φ: |history| / |selection term| increases with φ (computed exactly beforehand; plan.md §19 2026-12-23)."""
    ck = Checks()
    lg = ar1[(ar1.link == "logistic") & ar1.direction.isin(["up", "down"]) & (ar1.b_num > 0)]
    for (law, d, m, b), g in lg.groupby(["law", "direction", "m", "b"]):
        g = g.sort_values("phi")
        if g.phi.nunique() < 3:
            continue
        rel = (g["hist"].abs() / g["fh_err"].abs()).to_numpy()
        rel_exact = ((g.exact_bias_gb - g.exact_bias_fh).abs() / g.exact_bias_fh.abs()).to_numpy()
        ck.add("H4c_history_phi", f"{law},M2a-{d}_b{b}_m{int(round(100 * m))}",
               "Spearman ρ of |history| / |selection term| with φ", 0.8, spearman(g.phi, rel), 0, 0.0, kind="ge",
               note="exact: " + " ".join(f"{v:.2f}" for v in rel_exact))
    out = pd.DataFrame(ck.rows)
    out.insert(0, "block", "cross_phi")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True)
    ap.add_argument("--regression")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    parts, out = Path(a.parts), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    checks = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(parts / "checks_*.csv")))], ignore_index=True)
    cells = {}
    for kind in ("ar1", "var", "m3", "coverage"):
        fs = sorted(glob.glob(str(parts / f"cells_{kind}*.csv")))
        if fs:
            cells[kind] = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if "ar1" in cells:
        checks = pd.concat([checks, history_phi_checks(cells["ar1"])], ignore_index=True)
    checks.to_csv(out / "checks.csv", index=False)
    for kind, df in cells.items():
        df.to_csv(out / ("coverage.csv" if kind == "coverage" else f"cells_{kind}.csv"), index=False)
    meta = {Path(f).stem.removeprefix("meta_"): json.loads(Path(f).read_text())
            for f in sorted(glob.glob(str(parts / "meta_*.json")))}
    for v in meta.values():
        v.pop("replicates", None)

    by = (checks.groupby(["priority", "check"])
          .agg(rows=("passed", "size"), passed=("passed", "sum"),
               with_power=("se_ok", lambda s: int((s == True).sum())))  # noqa: E712
          .reset_index())
    must_fail = checks[(checks.priority == "MUST") & (checks.verdict == "fail")]
    must_low = checks[(checks.priority == "MUST") & (checks.verdict == "low-power")]
    regression = None
    if a.regression and (Path(a.regression) / "summary.json").exists():
        reg = json.loads((Path(a.regression) / "summary.json").read_text())
        regression = {k: bool(v.get("pass")) for k, v in reg.get("checks", {}).items()}
    summary = {"checks": int(len(checks)), "passed": int(checks.passed.sum()),
               "must_rows": int((checks.priority == "MUST").sum()), "must_failures": int(len(must_fail)),
               "must_low_power": int(len(must_low)),
               "should_failures": int(((checks.priority == "SHOULD") & ~checks.passed).sum()),
               "by_check": by.to_dict(orient="records"), "blocks": meta, "r007_regression": regression,
               "must_failure_rows": must_fail[["block", "check", "case", "quantity", "predicted", "measured", "mc_se",
                                               "tolerance"]].to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (out / "S1_report.md").write_text(report_md(checks, by, cells, regression, must_fail, must_low), encoding="utf-8")
    print(f"S1: {len(checks)} checks, {int(checks.passed.sum())} pass; MUST failures (bug signal) {len(must_fail)}; "
          f"MUST low-power {len(must_low)}; SHOULD failures {summary['should_failures']}")


def report_md(checks, by, cells, regression, must_fail, must_low) -> str:
    L = ["# S1 on D0 — check report", "",
         "Generated by `scripts/s1_report.py` from the parts of `scripts/s1_d0.py` (plan.md §11 S1 row). "
         "MUST checks are exact laws: a failure is a bug. SHOULD checks are model laws or shapes: a failure is a "
         "finding. Biases are prediction − truth in units of the series' sd.", "",
         "## Pass counts", "", "| Priority | Check | What it tests | Rows | Pass | With power |", "|---|---|---|---|---|---|"]
    for _, r in by.sort_values(["priority", "check"]).iterrows():
        L.append(f"| {r.priority} | `{r.check}` | {EXPLAIN.get(r.check, '')} | {r.rows} | {r.passed} | {r.with_power} |")
    L += ["", f"MUST failures with a bug signal (outside the tolerance and |z| ≥ 4): **{len(must_fail)}**. "
          f"MUST rows outside the tolerance without power (|z| < 4): {len(must_low)}.", ""]
    for title, df in (("Bug signals", must_fail), ("Low power", must_low)):
        if len(df):
            L += [f"### {title}", "", "| Block | Check | Case | Quantity | Predicted | Measured | s.e. | z |",
                  "|---|---|---|---|---|---|---|---|"]
            for _, r in df.head(60).iterrows():
                L.append(f"| {r.block} | {r.check} | {r.case} | {r.quantity} | {r.predicted:.4g} | {r.measured:.4g} | "
                         f"{r.mc_se:.2g} | {r.z:.1f} |")
            L.append("")
    if regression is not None:
        L += ["## R007 regression (V1's T1–T5 checks at the V2 commit)", "",
              ", ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in regression.items()), ""]
    if "ar1" in cells:
        a = cells["ar1"]
        g = a[(a.law == "gauss") & (a.link == "logistic") & (a.m == 0.3) & a.direction.isin(["up", "down"])]
        L += ["## H4c decomposition on Gaussian AR(1), m = 30% (measured; exact in brackets)", "",
              "| φ | direction | b | selection term (i) | history term (ii) − (i) | gap-blind (ii) | oracle | CRPS gain of the oracle |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in g.sort_values(["direction", "phi", "b_num"]).iterrows():
            L.append(f"| {r.phi:g} | {r.direction} | {r.b} | {r.fh_err:+.3f} [{r.exact_bias_fh:+.3f}] | {r['hist']:+.3f} "
                     f"[{r.exact_bias_gb - r.exact_bias_fh:+.3f}] | {r.gb_err:+.3f} [{r.exact_bias_gb:+.3f}] | "
                     f"{r.or_err:+.3f} | {r.crps_gb_minus_or:.4f} |")
        L.append("")
    if "var" in cells:
        v = cells["var"]
        L += ["## H12's law on D0-VAR (m = 30%, b = 1)", "", "| ρ | direction | 1 − ρ² | full-history MC/U | Kalman MC/U | Kalman MV/U |",
              "|---|---|---|---|---|---|"]
        for _, r in v[(v.m == 0.3) & (v.b.astype(str) == "1")].iterrows():
            L.append(f"| {r.rho:g} | {r.direction} | {r.factor:.3f} | {r.ratio_fh:.3f} ± {r.ratio_fh_se:.3f} | "
                     f"{r.ratio_kal_MC:.3f} | {r.ratio_kal_MV:.3f} |")
        L.append("")
    if "coverage" in cells:
        c = cells["coverage"]
        L += ["## Bootstrap coverage (production `resample.Cells`, B = 2000)", "",
              "| Panel | Statistic | Units G | Coverage (production) | Width | Coverage (t-corrected) | Width | Binomial s.e. |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in c.iterrows():
            L.append(f"| {r.kind} | {r.statistic} | {r.units} | {r.coverage:.3f} | {r.mean_width:.4f} | {r.coverage_t:.3f} | "
                     f"{r.mean_width_t:.4f} | {r.binomial_se:.3f} |")
        L.append("")
    if "m3" in cells:
        L += ["## Generative M3", "", "| b | m | T1 predicted | T1 measured | s.e. |", "|---|---|---|---|---|"]
        for _, r in cells["m3"].iterrows():
            L.append(f"| {r.b:g} | {r.m:g} | {r.t1_predicted:+.4f} | {r.t1_measured:+.4f} | {r.se:.4f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
