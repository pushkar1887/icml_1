"""Chronos-3 wrapper (plan.md §8.1, §5.5; chronos-forecasting 3.0.0, Apache-2.0).

Missing path [verified in code, chronos3/model.py:282-306, layers.py:40-86]: NaN kept; the context mask is
``~isnan``; InstanceNorm standardizes with loc = nanmean and scale = population nan-std over recorded points
(constant rows: loc = the value, scale = eps), then applies arcsinh. Same observed-moment estimator as
Chronos-2, so ``own_loc_scale`` is the base default.

Pipeline options fixed here (plan.md §19, 2026-12-05):
- ``cross_learning=False``: upstream's default is True, which lets every window in a batch attend to every
  other, so a forecast would depend on which windows share its shard.
- ``clip_nonnegative=False``, ``snap_integers=False``: output rules outside the network. Snapping breaks L6
  (round(3 + 2q) != 3 + 2 round(q)) and no other wrapper post-processes its quantiles.
- ``context_upsampling`` stays on (upstream's recipe). Every context here has L <= 1024 and 4H <= 1024, so
  every row of a batch is upsampled x4 and the forecast is one forward pass (no unrolling).
- ``symmetric_averaging`` (upstream default) is done here, not in the pipeline: the average of f(x) and
  -f(-x) with the quantile axis flipped, except on rows whose minimum recorded value is exactly 0. The oracle
  hook must see (-loc, scale) on the negated pass, which the pipeline cannot pass through. The S0 check
  ``pipeline_parity`` (scripts/smoke_model.py) shows this equals the pipeline's own averaging.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .base import Forecaster, select_levels, set_deterministic

OPTIONS = {"cross_learning": False, "clip_nonnegative": False, "snap_integers": False,
           "context_upsampling": True, "trend_differencing": False}


class Chronos3(Forecaster):
    name = "chronos3"
    model_id = "amazon/chronos-3-base"
    missing_path = "NaN + mask; observed-moment InstanceNorm (nanmean, population nan-std) + arcsinh"
    native_levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # replaced by the checkpoint's 103 levels
    supports_loc_scale = True

    def __init__(self, device: str = "cuda", model_id: str | None = None, batch_size: int = 128,
                 symmetric_averaging: bool = True, context_upsampling: bool = True):
        import torch
        from chronos import Chronos3Pipeline
        from chronos.chronos3.layers import LocScale

        self.torch, self.LocScale = torch, LocScale
        set_deterministic(torch)
        self.batch_size = batch_size
        self.symmetric = symmetric_averaging
        self.options = {**OPTIONS, "context_upsampling": context_upsampling}
        self.model_id = model_id or self.model_id
        # fp32 (plan.md §12.7): the checkpoint is 16-bit (947 MB for 473M parameters) and loads as such on CUDA
        # unless a dtype is given; transformers 5 names the argument ``dtype``
        self.pipe = Chronos3Pipeline.from_pretrained(self.model_id, device_map=device, dtype=torch.float32)
        self.native_levels = tuple(float(q) for q in self.pipe.quantiles)

    def describe(self) -> dict:
        return {**super().describe(), "model_id": self.model_id, "pipeline_options": self.options,
                "symmetric_averaging": self.symmetric}


class Chronos3Small(Chronos3):
    """Chronos-3 small (156M): the extra audited row's S3 size (58 windows/s per T4 in R011c vs 19 for base)."""

    name = "chronos3-small"
    model_id = "amazon/chronos-3-small"

    @contextmanager
    def _oracle(self, loc_scale):
        """Replace the context's (loc, scale); calls that pass loc_scale themselves (future covariates) are
        untouched. Raises if the norm sees a batch the supplied statistics do not align with."""
        if loc_scale is None:
            yield
            return
        torch = self.torch
        norm = self.pipe.model.instance_norm
        original = norm.forward
        loc = torch.as_tensor(np.asarray(loc_scale)[:, 0], dtype=torch.float32).view(-1, 1)
        scale = torch.as_tensor(np.asarray(loc_scale)[:, 1], dtype=torch.float32).view(-1, 1)

        def forward(x, loc_scale=None, adjust_loc_scale=None, skip=None):
            if loc_scale is None:
                if x.shape[0] != loc.shape[0]:
                    raise RuntimeError("oracle loc_scale is not aligned with the model batch")
                loc_scale = self.LocScale(loc.to(x.device), scale.to(x.device))
            return original(x, loc_scale)

        norm.forward = forward
        try:
            yield
        finally:
            del norm.forward

    def _raw(self, x: np.ndarray, H: int, loc_scale, bs: int) -> np.ndarray:
        """(B, H, Q) on the native levels, one pipeline pass without averaging."""
        out = []
        for i in range(0, len(x), bs):
            chunk = x[i : i + bs][:, None, :]  # (B, 1, L): a batch of univariate series
            ls = None if loc_scale is None else np.asarray(loc_scale)[i : i + bs]
            with self._oracle(ls):
                preds = self.pipe.predict(chunk, prediction_length=H, batch_size=len(chunk),
                                          symmetric_averaging=False, **self.options)
            out.extend(p[0].float().cpu().numpy().T for p in preds)  # each (1, Q, H) -> (H, Q)
        return np.stack(out)

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        bs = batch_size or self.batch_size
        x = np.asarray(contexts, np.float32)
        q = self._raw(x, H, loc_scale, bs)
        if self.symmetric:
            ls_neg = None
            if loc_scale is not None:
                ls_neg = np.asarray(loc_scale, float).copy()
                ls_neg[:, 0] *= -1
            mirrored = -self._raw(-x, H, ls_neg, bs)[..., ::-1]  # negation swaps q and 1 - q
            floored = np.where(np.isnan(x), np.inf, x).min(axis=1) == 0
            q = np.where(floored[:, None, None], q, (q + mirrored) / 2)
        return select_levels(q, self.native_levels, taus)
