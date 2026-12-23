"""Stage S1: checks on synthetic data with a known answer (plan.md §11 S1 row, §5.3, §5.4, §2.4 H2c / H4c / H4d / H12).

Real data cannot tell us how large the MNAR damage *should* be. D0 can: we choose the process, the innovation law and
the recording probability π, so every reference predictor and every law can be computed exactly and compared with the
simulation. A mismatch on an exact law is a bug; a mismatch on a model law is a finding (plan.md §5.4, "Reading the
catalogue").

Modules (each does one thing):

    ar1          the AR(1) process with Gaussian, t₃ or generalised-Pareto innovations, and its grid
    selection    π(y) for every M2a variant, and masks made with the production code (``mnarfm.masks``)
    references   the three H4c reference predictors on T-now targets: full-history, gap-blind, MNAR-aware oracle
    exact        population values by quadrature: T1's selection term, the gap-blind bias, rates, tail shares
    var          D0-VAR (H12's law): the target with a correlated companion channel, Kalman references
    regime       generative M3 on D0: a hidden regime drives both the level and the missingness
    coverage     does the production bootstrap (``mnarfm.resample``) reach 95% on data with a known truth?
    checks       the check table: predicted | measured | Monte-Carlo s.e. | tolerance | pass

The runner is ``scripts/s1_d0.py``; ``scripts/s1_report.py`` turns its CSVs into ``results/v2/tables/S1``.
"""
