"""The S1 check table and its Monte-Carlo standard errors.

Every row is  check | case | quantity | predicted | measured | mc_se | tolerance | kind | pass  (as in V1's R007):

* ``predicted`` comes from a formula or a quadrature (no sampling);
* ``measured`` from the simulation; ``mc_se`` from a delete-one-group jackknife over the independent series, so
  correlation inside a series (strong at φ = 0.98) is accounted for;
* ``tolerance`` is fixed here, before any run, and never tuned (plan.md §5.4);
* ``kind`` is ``abs`` (|measured − predicted| ≤ tol), ``ge`` / ``le`` (one-sided, tol in s.e. units), or ``eq``.
* ``se_ok`` says whether the check had power (mc_se ≤ tol / 5).
* ``priority``: MUST checks are exact laws (a failure is a bug); SHOULD checks are model laws or shapes (a failure is
  a finding, plan.md §5.4).
* ``verdict`` (fixed before the full run, 2026-12-23): ``pass``; ``fail`` = outside the tolerance and, for an ``abs``
  check with a Monte-Carlo s.e., also |z| ≥ 4 (a bug signal); ``low-power`` = outside the tolerance with |z| < 4 (the
  check could not tell; the remedy is more series, not a code change). Only MUST ``fail`` rows fail S1.
"""

from __future__ import annotations

import numpy as np

# Tolerances, fixed before any run (σ_y = 1, so bias tolerances are in units of the series' sd).
TOL = {
    "bias": 0.02,  # a predictor's mean error (V1 R007)
    "share": 0.015,  # an exceedance share or tail share
    "high_share": 0.02,  # realised share of masked points above the mean (polar balance)
    "z2": 0.05,  # mean squared standardised error of the oracle (1 if calibrated)
    "disc": 2e-3,  # grid mean vs exact mean of the gap-blind predictor
    "zero": 1e-6,  # quantities that are 0 by construction
    "ratio": 0.05,  # D0-VAR shrink factors
    "cov": 0.0,  # placeholder: coverage uses its own binomial rule
}

PRIORITY = {
    "L17_rate": "MUST", "L21_coupling": "MUST", "T1_all": "MUST", "T1_scored": "MUST", "gapblind_bias": "MUST",
    "oracle_bias": "MUST", "oracle_exceed": "MUST", "oracle_crps": "MUST", "disc_gapblind": "MUST",
    "H4c_sanity_phi0": "MUST", "L4_probit": "MUST", "polar_share": "MUST", "fh_exceed": "MUST",
    "gapblind_exceed": "MUST", "oracle_z2": "SHOULD", "oracle_beats": "SHOULD", "logit_vs_probit": "SHOULD",
    "L20_dose_fh": "SHOULD", "H2c_dose_gb": "SHOULD", "H4c_history_b": "SHOULD", "H4c_history_phi": "SHOULD",
    "H4d_markov": "MUST", "H4d_m0_arm": "SHOULD",
    "VAR_T1_exact": "MUST", "VAR_kalman_first": "MUST", "VAR_kalman_all": "SHOULD", "VAR_rates": "MUST",
    "M3_T1": "MUST", "M3_rate": "MUST", "coverage": "SHOULD", "coverage_t": "SHOULD",
}


class Checks:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, check, case, quantity, predicted, measured, mc_se=0.0, tol=0.0, kind="abs", note="", **extra):
        predicted, measured, mc_se = float(predicted), float(measured), float(mc_se)
        diff = measured - predicted
        if kind == "abs":
            ok = abs(diff) <= tol
        elif kind == "ge":  # measured ≥ predicted − tol·se
            ok = measured >= predicted - tol * mc_se
        elif kind == "le":
            ok = measured <= predicted + tol * mc_se
        elif kind == "eq":
            ok = measured == predicted
        else:
            raise ValueError(kind)
        if not np.isfinite(measured) or not np.isfinite(predicted):
            ok = False
        z = diff / mc_se if mc_se > 0 else np.nan
        if ok:
            verdict = "pass"
        elif kind == "abs" and mc_se > 0 and np.isfinite(z) and abs(z) < 4:
            verdict = "low-power"
        else:
            verdict = "fail"
        self.rows.append(dict(check=check, priority=PRIORITY.get(check, "SHOULD"), case=case, quantity=quantity,
                              predicted=predicted, measured=measured, mc_se=mc_se, tolerance=float(tol), kind=kind,
                              diff=diff, z=z, se_ok=bool(mc_se <= tol / 5) if (kind == "abs" and tol > 0) else None,
                              passed=bool(ok), verdict=verdict, note=note, **extra))


def jackknife_mean(values, series, n_series, groups: int = 20) -> tuple[float, float]:
    """Mean of ``values`` and its delete-one-group jackknife s.e., groups = contiguous blocks of series."""
    v = np.asarray(values, float)
    if v.size == 0:
        return float("nan"), float("nan")
    G = min(groups, n_series)
    grp = (np.asarray(series) * G) // max(n_series, 1)
    s = np.bincount(grp, weights=v, minlength=G)
    c = np.bincount(grp, minlength=G).astype(float)
    est = s.sum() / c.sum()
    keep = c.sum() - c > 0
    loo = (s.sum() - s[keep]) / (c.sum() - c[keep])
    g = keep.sum()
    se = np.sqrt((g - 1) / g * ((loo - loo.mean()) ** 2).sum()) if g > 1 else np.nan
    return float(est), float(se)


def jackknife_moments(values, series, n_series, groups: int = 20) -> dict:
    """Mean and variance of ``values`` with delete-one-group jackknife s.e. (for L4's recorded variance)."""
    v = np.asarray(values, float)
    G = min(groups, n_series)
    grp = (np.asarray(series) * G) // max(n_series, 1)
    s1 = np.bincount(grp, weights=v, minlength=G)
    s2 = np.bincount(grp, weights=v * v, minlength=G)
    c = np.bincount(grp, minlength=G).astype(float)

    def stats(a1, a2, n):
        mu = a1 / n
        return mu, a2 / n - mu * mu

    mu, var = stats(s1.sum(), s2.sum(), c.sum())
    keep = c.sum() - c > 0
    lm, lv = stats(s1.sum() - s1[keep], s2.sum() - s2[keep], c.sum() - c[keep])
    g = keep.sum()
    f = (g - 1) / g
    return {"mean": float(mu), "mean_se": float(np.sqrt(f * ((lm - lm.mean()) ** 2).sum())),
            "var": float(var), "var_se": float(np.sqrt(f * ((lv - lv.mean()) ** 2).sum()))}


def spearman(x, y) -> float:
    """Spearman's ρ (average ranks for ties); NaN with fewer than 3 points or a constant input."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    from scipy.stats import rankdata

    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])
