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
"""

from __future__ import annotations

import numpy as np


class Forecaster:
    name: str = "base"
    missing_path: str = "undefined"
    native_levels: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    supports_loc_scale: bool = False

    def predict_quantiles(self, contexts, H: int, taus, loc_scale=None, batch_size: int | None = None) -> np.ndarray:
        raise NotImplementedError

    def own_loc_scale(self, contexts) -> np.ndarray:
        """Default: observed-moment estimator (nanmean, population std, eps for constant series)."""
        x = np.asarray(contexts, float)
        loc = np.nan_to_num(np.nanmean(x, axis=-1), nan=0.0)
        scale = np.nan_to_num(np.sqrt(np.nanmean((x - loc[:, None]) ** 2, axis=-1)), nan=1.0)
        scale = np.where(scale == 0, 1e-5, scale)
        return np.stack([loc, scale], axis=-1)

    def describe(self) -> dict:
        return {"model": self.name, "missing_path": self.missing_path, "native_levels": list(self.native_levels)}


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
