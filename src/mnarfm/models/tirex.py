"""TiRex wrapper (plan.md §8.1, §5.5).

Missing path [verified in code]: NaN -> 0 with a per-point mask concatenated to each token
(tirex.py:185, 243); StandardScaler loc = nanmean, scale = population nan-std, scale 0 -> |loc| + eps
(patcher.py:22). The oracle hook replaces ``tokenizer.scaler.get_loc_scale``.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .base import Forecaster, select_levels, set_deterministic


class TiRex(Forecaster):
    name = "tirex"
    model_id = "NX-AI/TiRex"
    missing_path = "NaN -> 0 + per-point mask; observed-moment StandardScaler"
    native_levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    supports_loc_scale = True

    def __init__(self, device: str = "cuda", model_id: str | None = None, batch_size: int = 512):
        import torch
        from tirex import load_model

        self.torch = torch
        set_deterministic(torch)
        self.batch_size = batch_size
        self.model = load_model(model_id or self.model_id, device=device, backend="torch")

    def own_loc_scale(self, contexts):
        ls = super().own_loc_scale(contexts)
        ls[:, 1] = np.where(ls[:, 1] == 1e-5, np.abs(ls[:, 0]) + 1e-5, ls[:, 1])  # TiRex zero-scale rule
        return ls

    @contextmanager
    def _oracle(self, loc_scale):
        if loc_scale is None:
            yield
            return
        torch = self.torch
        scaler = self.model.tokenizer.scaler
        original = scaler.get_loc_scale
        loc = torch.as_tensor(np.asarray(loc_scale)[:, 0], dtype=torch.float32).view(-1, 1)
        scale = torch.as_tensor(np.asarray(loc_scale)[:, 1], dtype=torch.float32).view(-1, 1)

        def get_loc_scale(x, eps=1e-5):
            if x.shape[0] != loc.shape[0]:
                raise RuntimeError("oracle loc_scale is not aligned with the model batch")
            state = original(x, eps)
            return type(state)(loc=loc.to(x.device, x.dtype), scale=scale.to(x.device, x.dtype))

        scaler.get_loc_scale = get_loc_scale
        try:
            yield
        finally:
            del scaler.get_loc_scale

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        bs = batch_size or self.batch_size
        x = np.asarray(contexts, np.float32)
        out = []
        for i in range(0, len(x), bs):
            chunk = self.torch.as_tensor(x[i : i + bs])
            ls = None if loc_scale is None else np.asarray(loc_scale)[i : i + bs]
            with self._oracle(ls):
                q, _ = self.model.forecast(context=chunk, prediction_length=H, output_type="numpy", batch_size=bs)
            q = np.asarray(q, np.float32)
            if q.shape != (len(chunk), H, len(self.native_levels)):
                raise RuntimeError(f"unexpected TiRex output shape {q.shape}")  # [to verify in S0]
            out.append(q)
        return select_levels(np.concatenate(out), self.native_levels, taus)
