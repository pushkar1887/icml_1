"""A CPU reference forecaster: N(loc, scale²) for every horizon step, where loc/scale are the
observed-moment context statistics (the same estimator as Chronos-2 and TiRex, §5.5).

It is a real "context climatology" baseline, and it lets the full pipeline (tasks, runner, oracle
hook, L6 equivariance) be tested on GitHub Actions without a GPU.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .base import Forecaster


class NaiveGaussian(Forecaster):
    name = "naive-gaussian"
    missing_path = "NaN ignored; observed-moment loc/scale"
    native_levels = tuple(np.round(np.arange(0.01, 1.0, 0.01), 2))
    supports_loc_scale = True

    def __init__(self, device: str = "cpu", **_):
        self.device = device

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        x = np.asarray(contexts, float)
        ls = self.own_loc_scale(x) if loc_scale is None else np.asarray(loc_scale, float)
        z = norm.ppf(np.asarray(taus, float))
        q = ls[:, 0, None] + ls[:, 1, None] * z[None, :]  # (N, K)
        return np.repeat(q[:, None, :], H, axis=1).astype(np.float32)
