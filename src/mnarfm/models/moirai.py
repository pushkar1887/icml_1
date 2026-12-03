"""Moirai 2.0 wrapper (plan.md §8.1, §5.5).

Upstream: Salesforce/uni2ts ``src/uni2ts/model/moirai2`` (pinned clone in ``third_party/uni2ts``, v2.0.0),
weights ``Salesforce/moirai-2.0-R-small`` (README.md:18; example/moirai_forecast.ipynb).

Missing path [verified in code, and by running the imputation on a toy series]:
* ``observed_mask = ~isnan(x)`` is computed **before** any filling (forecast.py:456 for ``predict``;
  gluonts ``AddObservedValuesIndicator`` for the default transform, forecast.py:1026-1031).
* NaNs are then filled and the filled series is the network input; the mask is concatenated to every
  patch token (module.py:149-151), so the network sees which points were filled.
* The scaler sees only recorded context points: ``observed_mask * ~prediction_mask`` (module.py:142-147).
  ``PackedStdScaler()`` (module.py:78, defaults correction=1, minimum_scale=1e-5; packed_scaler.py:84-125):
  ``loc = sum(x*m)/n``, ``var = sum((x-loc)^2*m)/(n-1)``, ``scale = sqrt(var + 1e-5)`` (the 1e-5 is added
  to the variance, it is not a floor on the scale), computed in float64, returned as float32, with
  ``(loc, scale) = (0, 1)`` for fully padded tokens (sample_id == 0). The statistic is per token
  ``(B, seq, 1)``; the future tokens share the context group's value, so ``preds * scale + loc``
  (module.py:164) uses the context statistic for the forecast tokens.

Two upstream entry points differ in the fill value, so both are exposed (``entry=``):
* ``"transform"`` (default): ``Moirai2Forecast.get_default_transform()`` (forecast.py:1019-1039; gluonts
  ``CausalMeanValueImputation``: leading NaN -> first recorded value, later NaN -> running mean of the
  past) followed by ``forward``. This is what ``create_predictor`` (README / example notebook) runs.
  We call the transform and ``forward`` ourselves because gluonts >= 0.15 ``QuantileForecastGenerator``
  applies ``np.moveaxis(output, -1, 0)`` (forecast_generator.py:150 in 0.17), which would transpose the
  (K, H) output of Moirai 2 (forecast.py:1014: ``num_quantiles (seq patch) dim``).
* ``"predict"``: ``Moirai2Forecast.predict`` (forecast.py:437-532), which fills with uni2ts
  ``CausalMeanImputation`` (forecast.py:472-480) on an (L, 1) array. That function expects (dim, L) after
  its internal transpose (imputation.py:75-96), so on (L, 1) every NaN becomes **0.0 in raw units**
  (verified on a toy series). Kept for completeness; it is a different missing path.

Oracle hook [verified]: replace ``module.scaler`` (an ``nn.Module`` attribute) by a scaler that returns the
supplied (loc, scale) per series, broadcast to every token with sample_id != 0. Moirai 2 decodes
``num_predict_token = 4`` patches of 16 steps per forward (config.json); for H > 64 it recurses
(forecast.py:316-428) and calls the scaler again with batch shape (B, K) on a sequence that now contains
the 4 predicted tokens as *recorded* points, so the model's own statistic changes between calls.
``oracle_scope="first"`` (default) replaces only the first call (the context-only statistic), so the
identity test ``loc_scale = own_loc_scale(x)`` is exact for every H; ``"all"`` replaces every call, the
purist oracle, for which identity holds only when H <= 64.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .base import Forecaster, select_levels, set_deterministic


class Moirai2(Forecaster):
    name = "moirai2"
    model_id = "Salesforce/moirai-2.0-R-small"
    missing_path = ("NaN -> causal-mean fill (gluonts CausalMeanValueImputation) + per-point observed mask; "
                    "observed-moment PackedStdScaler (Bessel, scale = sqrt(var + 1e-5))")
    native_levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    supports_loc_scale = True
    # PackedStdScaler defaults as shipped (packed_scaler.py; module.py:78). __init__ re-reads them from the loaded
    # scaler; the class values let own_loc_scale run without weights (aggregate.py's OS-out arm, on the CPU)
    _correction = 1
    _min_scale = 1e-5

    def __init__(self, device: str = "cuda", model_id: str | None = None, batch_size: int = 256,
                 entry: str = "transform", oracle_scope: str = "first", module=None):
        import torch

        if entry not in ("transform", "predict"):
            raise ValueError("entry must be 'transform' or 'predict'")
        if oracle_scope not in ("first", "all"):
            raise ValueError("oracle_scope must be 'first' or 'all'")
        self.torch = torch
        set_deterministic(torch)
        self.device = device
        self.batch_size = batch_size
        self.entry = entry
        self.oracle_scope = oracle_scope
        if module is None:  # ``module`` lets tests inject a randomly initialised Moirai2Module
            from uni2ts.model.moirai2 import Moirai2Module

            module = Moirai2Module.from_pretrained(model_id or self.model_id)
        self.module = module.to(device).float().eval()
        scaler = self.module.scaler
        if type(scaler).__name__ != "PackedStdScaler":
            raise RuntimeError(f"expected PackedStdScaler, got {type(scaler).__name__}")
        self._correction = int(scaler.correction)
        self._min_scale = float(scaler.minimum_scale)
        self.model_id = model_id or self.model_id
        self.native_levels = tuple(round(float(q), 6) for q in self.module.quantile_levels)
        self.patch_size = int(self.module.patch_size)
        self._fc = {}  # (L, H) -> Moirai2Forecast sharing self.module

    def describe(self) -> dict:
        d = super().describe()
        d.update(entry=self.entry, oracle_scope=self.oracle_scope, patch_size=self.patch_size,
                 num_predict_token=int(self.module.num_predict_token), model_id=self.model_id)
        return d

    # ---- statistics -------------------------------------------------------------------------------
    def own_loc_scale(self, contexts) -> np.ndarray:
        """Replicates ``PackedStdScaler`` (packed_scaler.py:98-125) on the context: float32 input, float64
        arithmetic, recorded points only, Bessel correction, ``sqrt(var + minimum_scale)``, float32 output.
        Exact for H <= num_predict_token * patch_size (64); for longer H the model's later recursion steps
        use their own statistic (see module docstring)."""
        x = np.asarray(contexts, np.float32).astype(np.float64)
        obs = ~np.isnan(x)
        n = obs.sum(-1).astype(np.float64)
        loc = np.where(obs, x, 0.0).sum(-1) / np.where(n == 0, 1.0, n)  # safe_div: denom 0 -> 1
        d2 = np.where(obs, (x - loc[:, None]) ** 2, 0.0).sum(-1)
        den = n - self._correction
        var = d2 / np.where(den == 0, 1.0, den)
        scale = np.sqrt(var + self._min_scale)
        return np.stack([loc, scale], axis=-1).astype(np.float32).astype(np.float64)

    @contextmanager
    def _oracle(self, loc_scale):
        if loc_scale is None:
            yield
            return
        torch = self.torch
        original = self.module.scaler
        ls = np.asarray(loc_scale, np.float64)
        loc = torch.as_tensor(ls[:, 0], dtype=torch.float32)
        scale = torch.as_tensor(ls[:, 1], dtype=torch.float32)
        first_only = self.oracle_scope == "first"

        class OracleScaler(torch.nn.Module):
            def forward(self, target, observed_mask=None, sample_id=None, variate_id=None):
                if first_only and sample_id.dim() != 2:  # recursion calls carry a (B, K) batch
                    return original(target, observed_mask, sample_id, variate_id)
                if target.shape[0] != loc.shape[0]:
                    raise RuntimeError("oracle loc_scale is not aligned with the model batch")
                shape = (loc.shape[0],) + (1,) * sample_id.dim()  # (B, 1, ..., 1) incl. trailing dim
                live = (sample_id != 0).unsqueeze(-1)  # padded tokens keep (0, 1), as upstream
                lo = loc.to(target.device).view(shape).expand(*sample_id.shape, 1)
                sc = scale.to(target.device).view(shape).expand(*sample_id.shape, 1)
                return torch.where(live, lo, torch.zeros_like(lo)), torch.where(live, sc, torch.ones_like(sc))

        self.module.scaler = OracleScaler()
        try:
            yield
        finally:
            self.module.scaler = original

    # ---- inference --------------------------------------------------------------------------------
    def _forecaster(self, L: int, H: int):
        key = (L, H)
        if key not in self._fc:
            from uni2ts.model.moirai2 import Moirai2Forecast

            fc = Moirai2Forecast(prediction_length=H, target_dim=1, feat_dynamic_real_dim=0,
                                 past_feat_dynamic_real_dim=0, context_length=L, module=self.module)
            self._fc[key] = fc.to(self.device)
        return self._fc[key]

    def _run(self, fc, chunk: np.ndarray) -> np.ndarray:
        """chunk: (B, L) float32 copy (upstream fills in place). Returns (B, K, H)."""
        torch = self.torch
        if self.entry == "predict":
            return fc.predict(list(chunk))
        entries = list(fc.get_default_transform()(iter([{"target": row} for row in chunk]), is_train=False))
        past = np.stack([e["target"].T for e in entries])  # (B, L, 1)
        obs = np.stack([e["observed_target"].T for e in entries])  # (B, L, 1), computed before filling
        dev = fc.device
        with torch.no_grad():
            out = fc(past_target=torch.as_tensor(past, dtype=torch.float32, device=dev),
                     past_observed_target=torch.as_tensor(obs, dtype=torch.bool, device=dev),
                     past_is_pad=torch.zeros(past.shape[:2], dtype=torch.bool, device=dev))
        return out.detach().float().cpu().numpy()

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        bs = batch_size or self.batch_size
        x = np.array(contexts, dtype=np.float32, copy=True)  # never let upstream mutate the caller's array
        fc = self._forecaster(x.shape[1], int(H))
        out = []
        for i in range(0, len(x), bs):
            ls = None if loc_scale is None else np.asarray(loc_scale)[i : i + bs]
            with self._oracle(ls):
                q = self._run(fc, x[i : i + bs].copy())
            q = np.asarray(q, np.float32)
            if q.shape != (len(x[i : i + bs]), len(self.native_levels), H):
                raise RuntimeError(f"unexpected Moirai2 output shape {q.shape}")
            out.append(q.transpose(0, 2, 1))  # (B, K, H) -> (B, H, K)
        return select_levels(np.concatenate(out), self.native_levels, taus)
