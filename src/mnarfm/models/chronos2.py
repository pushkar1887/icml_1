"""Chronos-2 and Chronos-Bolt wrappers (plan.md §8.1, §5.5).

Missing path [verified in code]: NaN kept; InstanceNorm computes loc = nanmean and scale = population
nan-std over recorded points (chronos_bolt.py:95); after patching, missing points are set to 0 and a
mask is used. The oracle hook wraps ``model.instance_norm.forward`` so the *context* call (the one
with ``loc_scale=None``) uses the supplied statistics; calls that already pass loc_scale (future
covariates, targets) are untouched.

**Not a linear standardisation for Chronos-2** [verified 2026-12-10: amazon/chronos-2 config.json has
``use_arcsinh: true``; chronos_bolt.py:119, 133]: the context enters as arcsinh((x - loc) / scale) and
forecasts leave as sinh(y) * scale + loc. Swapping (loc, scale) changes the shape of the input, and sinh
amplifies upward extrapolation, so the oracle arms are not L7's linear loc/scale intervention here
(plan.md §19 2026-12-10; R015: OS-scale +4,128% on D1). Chronos-Bolt keeps use_arcsinh=False.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .base import Forecaster, select_levels, set_deterministic


class Chronos2(Forecaster):
    name = "chronos2"
    model_id = "amazon/chronos-2"
    missing_path = "NaN + mask; observed-moment InstanceNorm (nanmean, population nan-std)"
    native_levels = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    supports_loc_scale = True

    def __init__(self, device: str = "cuda", model_id: str | None = None, batch_size: int = 256):
        import torch
        from chronos import BaseChronosPipeline

        self.torch = torch
        set_deterministic(torch)
        self.batch_size = batch_size
        self.pipe = BaseChronosPipeline.from_pretrained(
            model_id or self.model_id, device_map=device, torch_dtype=torch.float32
        )
        self.native_levels = tuple(float(q) for q in getattr(self.pipe, "quantiles", self.native_levels))

    @contextmanager
    def _oracle(self, loc_scale):
        if loc_scale is None:
            yield
            return
        torch = self.torch
        norm = self.pipe.model.instance_norm
        original = norm.forward
        loc = torch.as_tensor(np.asarray(loc_scale)[:, 0], dtype=torch.float32).view(-1, 1)
        scale = torch.as_tensor(np.asarray(loc_scale)[:, 1], dtype=torch.float32).view(-1, 1)

        def forward(x, ls=None):
            if ls is None:
                if x.shape[0] != loc.shape[0]:
                    raise RuntimeError("oracle loc_scale is not aligned with the model batch")
                ls = (loc.to(x.device, x.dtype), scale.to(x.device, x.dtype))
            return original(x, ls)

        norm.forward = forward
        try:
            yield
        finally:
            del norm.forward

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        bs = batch_size or self.batch_size
        x = np.asarray(contexts, np.float32)
        out = []
        for i in range(0, len(x), bs):
            chunk = x[i : i + bs][:, None, :]  # (B, 1, L): batch of univariate series
            ls = None if loc_scale is None else np.asarray(loc_scale)[i : i + bs]
            with self._oracle(ls):
                q, _ = self.pipe.predict_quantiles(
                    chunk, prediction_length=H, quantile_levels=list(self.native_levels), batch_size=bs
                )
            out.extend(qq[0].float().cpu().numpy() for qq in q)  # each (1, H, K) -> (H, K)
        return select_levels(np.stack(out), self.native_levels, taus)


class ChronosBolt(Chronos2):
    """Same InstanceNorm as Chronos-2; the Bolt pipeline takes a (B, L) tensor and returns (B, H, K)."""

    name = "chronos-bolt"
    model_id = "amazon/chronos-bolt-base"
    native_levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        bs = batch_size or self.batch_size
        x = np.asarray(contexts, np.float32)
        out = []
        for i in range(0, len(x), bs):
            chunk = self.torch.as_tensor(x[i : i + bs])
            ls = None if loc_scale is None else np.asarray(loc_scale)[i : i + bs]
            with self._oracle(ls):
                q, _ = self.pipe.predict_quantiles(
                    chunk, prediction_length=H, quantile_levels=list(self.native_levels)
                )
            out.append(q.float().cpu().numpy())
        return select_levels(np.concatenate(out), self.native_levels, taus)
