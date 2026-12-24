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

Input modes (plan.md §2.3; V2 S0). Upstream = third_party/chronos-forecasting @ 1224faf (chronos 2.3.3.dev0),
``src/chronos/chronos2/``. Chronos-2 supports both, Chronos-Bolt neither.
* **MC, past-only covariates** [verified]: ``Chronos2Pipeline.predict`` takes a list of dicts
  ``{"target": (L,), "past_covariates": {name: (L,)}}`` (pipeline.py:468-545); a covariate that is not named in
  ``future_covariates`` is past-only and its future rows are NaN (preprocess.py:_build_prepared_inputs; dataset.py
  _construct_slice, TEST mode). No future values are needed or given. NaN in a covariate is kept
  (``to_numpy(dtype=float32, na_value=nan)``, preprocess.py) and read as missing by the model: the context mask is
  ``~isnan`` (model.py:_prepare_patched_context) and an all-NaN covariate row gets (loc, scale) = (0, 1) and an empty
  mask (layers/InstanceNorm, chronos_bolt.py:95-101). Every dict is one group (dataset.py:_build_batch assigns
  ``group_id = index in the batch``); group attention connects only rows with the same group id (model.py:123-142),
  so windows do not interact and a forecast does not depend on its batch (``cross_learning=False``, the default,
  is never switched on). Only the target rows are returned (``target_idx_ranges``, pipeline.py:_predict_batch).
  The loc_scale oracle is refused with covariates (it is one pair per window; the covariate rows have their own).
* **MV, joint targets** [verified]: a 3-d array ``(N, C, L)`` is N groups of C target rows (preprocess.from_tensor),
  forecast jointly by group attention and returned as a list of ``(C, K, H)`` (pipeline.py:549-565). There is no
  channel cap in the code (the batch mask is ``(rows, rows)``; memory only), none is documented [to verify in the
  paper]. Normalisation is per row (InstanceNorm is applied to every row of the batch, model.py:408), so each channel
  keeps its own observed-moment (loc, scale) and arcsinh.
* ``batch_size`` for MC/MV bounds the number of *rows* of a chunk (as upstream defines it), so a chunk holds
  ``batch_size // (1 + C)`` (MC) or ``batch_size // C`` (MV) windows; results do not depend on it.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .base import Forecaster, check_covariates, check_future_covariates, select_levels, set_deterministic


class Chronos2(Forecaster):
    name = "chronos2"
    model_id = "amazon/chronos-2"
    missing_path = "NaN + mask; observed-moment InstanceNorm (nanmean, population nan-std)"
    native_levels = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    supports_loc_scale = True
    supports_covariates = True  # MC: past-only covariates (dict inputs)
    supports_future_covariates = True  # MC: the same names under "future_covariates" (pipeline.py:500-502)
    supports_multivariate = True  # MV: one group of C target rows per window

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

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None, covariates=None,
                          future_covariates=None):
        cov = check_covariates(self, contexts, covariates)
        fut = check_future_covariates(self, cov, future_covariates, H)
        if cov is not None and cov.shape[1] > 0:
            if loc_scale is not None:
                raise NotImplementedError("loc_scale with covariates is not defined: the oracle hook sets one "
                                          "(loc, scale) per window, the covariate rows have their own")
            return self._predict_mc(np.asarray(contexts, np.float32), cov.astype(np.float32), H, taus,
                                    batch_size or self.batch_size,
                                    None if fut is None else fut.astype(np.float32))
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

    def _predict_mc(self, x: np.ndarray, cov: np.ndarray, H, taus, bs: int, fut: np.ndarray | None = None) -> np.ndarray:
        """Target + covariates: one dict, hence one attention group, per window -> (N, H, K). With ``fut`` (N, C, H)
        every covariate is also known over the horizon (``future_covariates``, same names; NaN there is masked by the
        model itself, model.py:458-461) [verified in code]."""
        n, c, _ = cov.shape
        per = max(1, bs // (c + 1))
        out = []
        for i in range(0, n, per):
            inputs = [{"target": x[j], "past_covariates": {f"c{k:04d}": cov[j, k] for k in range(c)}}
                      for j in range(i, min(n, i + per))]
            if fut is not None:
                for j, d in zip(range(i, min(n, i + per)), inputs):
                    d["future_covariates"] = {f"c{k:04d}": fut[j, k] for k in range(c)}
            q, _ = self.pipe.predict_quantiles(inputs, prediction_length=H, quantile_levels=list(self.native_levels),
                                               batch_size=per * (c + 1))
            out.extend(qq[0].float().cpu().numpy() for qq in q)  # each (1, H, K): the target row only
        return select_levels(np.stack(out), self.native_levels, taus)

    def predict_quantiles_mv(self, panels, H, taus, batch_size=None, joint: bool = True):
        """(N, C, L) -> (N, C, H, K). ``joint=True``: each window is one group of C target rows (group attention
        mixes the channels of a window and nothing else); ``joint=False``: the channel-independent reference."""
        if not joint:
            return super().predict_quantiles_mv(panels, H, taus, batch_size=batch_size)
        x = np.asarray(panels, np.float32)
        if x.ndim != 3:
            raise ValueError(f"panels must be (N, C, L), got {x.shape}")
        n, c, _ = x.shape
        per = max(1, (batch_size or self.batch_size) // c)
        out = []
        for i in range(0, n, per):
            q, _ = self.pipe.predict_quantiles(x[i : i + per], prediction_length=H,
                                               quantile_levels=list(self.native_levels), batch_size=per * c)
            out.extend(qq.float().cpu().numpy() for qq in q)  # each (C, H, K)
        return select_levels(np.stack(out), self.native_levels, taus)


class ChronosBolt(Chronos2):
    """Same InstanceNorm as Chronos-2; the Bolt pipeline takes a (B, L) tensor and returns (B, H, K)."""

    name = "chronos-bolt"
    model_id = "amazon/chronos-bolt-base"
    native_levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    supports_covariates = False  # univariate pipeline: no group ids, no covariates
    supports_multivariate = False
    predict_quantiles_mv = Forecaster.predict_quantiles_mv  # the channel-independent reference, not Chronos-2's

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None, covariates=None):
        check_covariates(self, contexts, covariates)  # raises when covariates are given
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
