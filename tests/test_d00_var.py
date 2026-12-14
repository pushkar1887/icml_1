"""D0-VAR (plan.md §2.4 H12): the companion channel shrinks the one-step predictive variance by exactly (1 − ρ²)."""

import numpy as np
import pytest

from mnarfm.data import d00_var


@pytest.mark.parametrize("rho", d00_var.RHOS)
def test_variance_factor(rho):
    y, x = d00_var.pair(200_000, 0.9, rho, np.random.default_rng(1))
    assert abs(np.corrcoef(y, x)[0, 1] - rho) < 0.01
    assert abs(y.var() - 1) < 0.05 and abs(x.var() - 1) < 0.05
    # regress y_t on (y_{t-1}, x_t, x_{t-1}): the residual variance is (1 - rho^2)(1 - phi^2)
    A = np.column_stack([y[:-1], x[1:], x[:-1]])
    coef, *_ = np.linalg.lstsq(A, y[1:], rcond=None)
    resid = y[1:] - A @ coef
    base = y[1:] - 0.9 * y[:-1]
    assert abs(resid.var() / base.var() - (1 - rho**2)) < 0.01


def test_build_layout():
    series, meta = d00_var.build(n_per_rho=2, length=512)
    assert len(series) == 16 and meta["entities"][:2] == ["rho0.3/000/y", "rho0.3/000/x"]
    assert meta["split_index"]["test"] == [409, 512]
