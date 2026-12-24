"""Common forecaster interface.

Every wrapper:
- takes contexts with NaN where a value is not recorded and lets the model use its own documented
  missing-input path (plan.md §5.5); ``missing_path`` records which one, and goes into ``env.json``;
- returns quantiles of shape (N, H, K) for the requested levels, in fp32;
- for observed-moment models, accepts ``loc_scale`` = (N, 2) array of (loc, scale) that replaces
  the model's own context statistics (the H4 oracle intervention, law L7);
- implements ``own_loc_scale`` with the model's own estimator, so that the **identity test** holds:
  passing ``loc_scale = own_loc_scale(contexts)`` must reproduce the plain forecast exactly. That test
  proves the hook is aligned with the batch (S0 check, diagnostic ladder step 3).

Input modes (plan.md §2.3; V2 S0, R16). Shapes: N windows, C channels, L context steps, H horizon, K levels.
- **U** (every model): ``predict_quantiles(contexts (N, L), H, taus) -> (N, H, K)``.
- **MC** (``supports_covariates``): the same call with ``covariates`` = (N, C, L), the panel's other channels over
  the same context steps, **past only** (NaN = not recorded). The forecast is still of the target channel only.
  A model without a covariate path raises if ``covariates`` is given (never silently ignores them).
- **MC with known-future covariates** (``supports_future_covariates``; R023, D0-VAR): ``future_covariates`` =
  (N, C, H), the same C channels over the forecast steps [o, o + H) (NaN = not recorded). Given together with the
  past block ``covariates``; a model without that path raises.
- **MV** (``supports_multivariate``): ``predict_quantiles_mv(panels (N, C, L), H, taus) -> (N, C, H, K)``, every
  channel forecast jointly. The base implementation is the channel-independent reference (each channel alone),
  used for univariate models and as the CI arm of joint models (``joint=False``).
- **Retrospective T-now** (``supports_retrospective``): ``impute_quantiles(windows (N, W), taus) -> (N, W, K)``
  with NaN anywhere in the window (two-sided imputers; plan.md §7.1 "two T-now tracks").
"""

from __future__ import annotations

import numpy as np


class Forecaster:
    name: str = "base"
    missing_path: str = "undefined"
    native_levels: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    supports_loc_scale: bool = False
    supports_covariates: bool = False  # MC mode: past-only covariates (N, C, L)
    supports_future_covariates: bool = False  # MC mode with the same channels known over the horizon (N, C, H)
    supports_multivariate: bool = False  # MV mode: joint forecast of a panel (N, C, L)
    supports_retrospective: bool = False  # two-sided T-now track: impute_quantiles

    def predict_quantiles(self, contexts, H: int, taus, loc_scale=None, batch_size: int | None = None) -> np.ndarray:
        raise NotImplementedError

    def predict_quantiles_mv(self, panels, H: int, taus, batch_size: int | None = None, joint: bool = True) -> np.ndarray:
        """(N, C, L) -> (N, C, H, K). Base: channel-independent (each channel forecast alone, univariate path). Joint
        models override it and honour ``joint=False`` by calling this base version."""
        x = np.asarray(panels, float)
        if x.ndim != 3:
            raise ValueError(f"panels must be (N, C, L), got {x.shape}")
        n, c, length = x.shape
        q = self.predict_quantiles(x.reshape(n * c, length), H, taus, batch_size=batch_size)
        return q.reshape(n, c, H, q.shape[-1])

    def impute_quantiles(self, windows, taus, batch_size: int | None = None) -> np.ndarray:
        raise NotImplementedError(f"{self.name} has no two-sided (retrospective) imputation path")

    def own_loc_scale(self, contexts) -> np.ndarray:
        """Default: observed-moment estimator (nanmean, population std, eps for constant series)."""
        x = np.asarray(contexts, float)
        loc = np.nan_to_num(np.nanmean(x, axis=-1), nan=0.0)
        scale = np.nan_to_num(np.sqrt(np.nanmean((x - loc[:, None]) ** 2, axis=-1)), nan=1.0)
        scale = np.where(scale == 0, 1e-5, scale)
        return np.stack([loc, scale], axis=-1)

    def describe(self) -> dict:
        return {"model": self.name, "missing_path": self.missing_path, "native_levels": list(self.native_levels),
                "supports": {"loc_scale": self.supports_loc_scale, "covariates": self.supports_covariates,
                             "future_covariates": self.supports_future_covariates,
                             "multivariate": self.supports_multivariate, "retrospective": self.supports_retrospective}}


def check_covariates(model: "Forecaster", contexts, covariates):
    """Validate an MC call: refuse covariates for a model without a covariate path; shapes must align."""
    if covariates is None:
        return None
    if not model.supports_covariates:
        raise ValueError(f"{model.name} has no covariate path (MC mode); it is a channel-independent reference")
    cov = np.asarray(covariates, float)
    x = np.asarray(contexts)
    if cov.ndim != 3 or cov.shape[0] != x.shape[0] or cov.shape[2] != x.shape[-1]:
        raise ValueError(f"covariates must be (N, C, L) aligned with contexts {x.shape}, got {cov.shape}")
    return cov


def check_future_covariates(model: "Forecaster", covariates, future_covariates, H: int):
    """Validate the known-future block: it needs the past block of the same channels, shape (N, C, H)."""
    if future_covariates is None:
        return None
    if not model.supports_future_covariates:
        raise ValueError(f"{model.name} has no known-future covariate path")
    if covariates is None:
        raise ValueError("future_covariates need the past block of the same channels (covariates)")
    fut, cov = np.asarray(future_covariates, float), np.asarray(covariates)
    if fut.ndim != 3 or fut.shape[:2] != cov.shape[:2] or fut.shape[2] != H:
        raise ValueError(f"future_covariates must be (N, C, H) = ({cov.shape[0]}, {cov.shape[1]}, {H}), got {fut.shape}")
    return fut


def set_deterministic(torch) -> None:
    """Cross-GPU determinism (plan.md §12.7): fp32, deterministic cuDNN, no TF32."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def select_levels(q: np.ndarray, native, taus) -> np.ndarray:
    """Pick requested levels from a native grid; refuse to extrapolate beyond it (L11 / T3 matter)."""
    native = [round(float(t), 6) for t in native]
    idx = []
    for t in taus:
        t = round(float(t), 6)
        if t not in native:
            raise ValueError(f"level {t} not in the model's native grid {native}")
        idx.append(native.index(t))
    return q[..., idx]
