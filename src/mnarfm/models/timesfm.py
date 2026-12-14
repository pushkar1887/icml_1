"""TimesFM 2.5 (200M, PyTorch) wrapper (plan.md §8.1, §5.5).

All upstream references are to ``third_party/timesfm/src/timesfm/`` at commit 918df02 (v3.0.2 tree;
the 2.5 code lives in the ``timesfm`` package, 3.0 in ``timesfm3``, which we do not use).

Missing path [verified in code]: ``TimesFM_2p5.forecast`` strips leading NaN and linearly
interpolates the rest with ``np.interp`` before the network (timesfm_2p5/timesfm_2p5_base.py:33-83,
called at :180). Interior NaN are filled by the line between the neighbouring recorded points,
trailing NaN take the last recorded value (np.interp holds the edge value), so the network sees no
trace of them. Leading NaN are different: the shortened series is left-padded with zeros and a point
mask is True on the padding (:181-186); the mask is concatenated to every token and masks attention
(timesfm_2p5/timesfm_2p5_torch.py:94, :104). So the model is mask-blind for interior and trailing
gaps and mask-aware only for the leading padding.

Normaliser [verified in code]: two layers, neither is an observed-moment scaler.
  (1) Optional global z-score ``normalize_inputs`` (timesfm_2p5_torch.py:452-458, reversed at :519-520)
      of the interpolated, zero-padded series (Bessel std).
  (2) Causal per-patch running mean/std of the *unmasked* points (timesfm_2p5_torch.py:130-142,
      pooled-variance update torch/util.py:33-74, population std, applied by ``revin`` at :168 and
      reversed at :173-175; sigma < 1e-6 is replaced by 1, torch/util.py:91).

``supports_loc_scale = False``. Layer (1) cannot carry an oracle hook: layer (2) re-normalises its
output, and the same (mu, sigma) is used to undo it, so swapping (mu, sigma) leaves the forecast
unchanged (the hook would be dead, ``hook_live`` would fail). Layer (2) is a causal recursion inside
``decode`` with no replaceable scaler object, so an H4 oracle needs a code patch (plan.md §5.5 marks
it as not applied). Passing ``loc_scale`` raises.

Output layout [verified]: quantile array (N, H, 10); index 0 is the point/mean head, indices 1..9 are
the quantiles 0.1..0.9 (configs.py:20-22, timesfm_2p5_base.py:94-96, timesfm_2p5_torch.py:55 and
:403-405, :530). Point forecast ``[..., 5]`` is the median.

Config choices (all exposed as arguments and written to ``describe()``):
  normalize_inputs=True              fp32-safe at level >> scale (SKILL.md "always set True").
  use_continuous_quantile_head=True  quantiles from the 1024-step head (timesfm_2p5_torch.py:490-496).
  force_flip_invariance=True         upstream default (configs.py:63): average with the -x pass.
  fix_quantile_crossing=True         upstream-recommended; monotone, so affine-equivariant (:505-517).
  infer_is_positive=True             upstream default, kept so the audit tests the model as shipped (plan
                                     §19, 2026-12-03). It clamps the *rescaled* forecast at
                                     0 for non-negative inputs (:447-449, :522-527). It is not
                                     affine-equivariant in general, but it is inactive when the
                                     forecast stays >= 0, as on our positive-valued datasets.
fp32 only, no ``torch.compile`` (``torch_compile=False``, :280-285, :300-304), no TF32.

Input modes (plan.md §2.3; V2 S0): **neither MC nor MV is supported**; ``supports_covariates`` and
``supports_multivariate`` stay False and ``predict_quantiles(..., covariates=...)`` raises.
* MC [verified]: the only covariate path is ``forecast_with_covariates`` (timesfm_2p5_base.py:202-448), an in-context
  *linear regression* (``xreg_lib.BatchedInContextXRegLinear``, ridge) fitted on the context and applied to the
  covariates over the horizon; the foundation model itself sees no covariate. Dynamic covariates must span context +
  horizon (the horizon is read as ``len(covariate) - len(input)``, :281-291; the future part is ``covariate_value[
  input_len:]``, :331). With past-only covariates ``test_len = 0``, the adjustment is sliced to nothing
  (``output[-max_horizon:][:test_len]``, :379, :426) and no forecast is returned. It also needs
  ``return_backcast=True`` in the forecast config (:244-246), which this wrapper does not set. Past-only MC is
  therefore not defined, and future covariate values are never fed.
* MV [verified]: ``forecast(horizon, inputs: list[np.ndarray])`` takes independent 1-d series (:157-200); there is no
  channel axis and no group. ``predict_quantiles_mv`` is the base channel-independent reference.
"""

from __future__ import annotations

import math

import numpy as np

from .base import Forecaster, check_covariates, select_levels, set_deterministic

_PATCH = 32  # input patch length (timesfm_2p5_base.py:91)
_OUT_PATCH = 128  # output patch length (timesfm_2p5_base.py:92)


def _ceil_to(n: int, m: int) -> int:
    return int(math.ceil(n / m) * m)


class TimesFM25(Forecaster):
    name = "timesfm2.5"
    model_id = "google/timesfm-2.5-200m-pytorch"  # timesfm_2p5_torch.py:274
    missing_path = (
        "leading NaN stripped (left-padded + masked), rest linearly interpolated (np.interp), "
        "mask-blind; causal per-patch running-moment RevIN "
        "(timesfm_2p5_base.py:33-83,180-186; timesfm_2p5_torch.py:130-142)"
    )
    native_levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    supports_loc_scale = False

    def __init__(
        self,
        device: str = "cuda",
        model_id: str | None = None,
        batch_size: int = 256,
        max_context: int = 512,
        max_horizon: int = _OUT_PATCH,
        revision: str | None = None,
        normalize_inputs: bool = True,
        use_continuous_quantile_head: bool = True,
        force_flip_invariance: bool = True,
        fix_quantile_crossing: bool = True,
        infer_is_positive: bool = True,
    ):
        import timesfm
        import torch
        from huggingface_hub import hf_hub_download

        self.torch = torch
        set_deterministic(torch)
        self.batch_size = batch_size
        self.device = device
        self.revision = revision
        self._flags = dict(
            normalize_inputs=normalize_inputs,
            use_continuous_quantile_head=use_continuous_quantile_head,
            force_flip_invariance=force_flip_invariance,
            fix_quantile_crossing=fix_quantile_crossing,
            infer_is_positive=infer_is_positive,
        )
        self._fc_cls = timesfm.ForecastConfig
        self.model_id = model_id or self.model_id

        # Same steps as ``from_pretrained`` (timesfm_2p5_torch.py:307-366), done by hand because the
        # module hard-codes cuda:0 (timesfm_2p5_torch.py:74-79) and counts every visible GPU into the
        # global batch (:76, :388-389). Weights are loaded straight onto ``device``.
        path = hf_hub_download(
            repo_id=self.model_id,
            filename=timesfm.TimesFM_2p5_200M_torch.WEIGHTS_FILENAME,  # model.safetensors, :275
            revision=revision,
        )
        self.tfm = timesfm.TimesFM_2p5_200M_torch(torch_compile=False)
        self.tfm.model.device = torch.device(device)
        self.tfm.model.device_count = 1
        self.tfm.load_checkpoint(path, torch_compile=False)  # to(device) + eval(), :81-86, :289-304
        self._compile(max_context, max_horizon)

    def _compile(self, max_context: int, max_horizon: int) -> None:
        # compile() rounds context to a multiple of 32 and horizon to a multiple of 128 and checks
        # context + horizon <= 16384 (timesfm_2p5_torch.py:407-428). Its decode call reads the
        # *unrounded* max_horizon (:462-464), so round here to keep both views identical.
        self.max_context = _ceil_to(max_context, _PATCH)
        self.max_horizon = _ceil_to(max_horizon, _OUT_PATCH)
        self.tfm.compile(
            self._fc_cls(
                max_context=self.max_context,
                max_horizon=self.max_horizon,
                per_core_batch_size=self.batch_size,
                **self._flags,
            )
        )

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            model_id=self.model_id,
            revision=self.revision,
            max_context=self.max_context,
            max_horizon=self.max_horizon,
            output_layout="(N,H,10): index 0 = mean head, 1..9 = quantiles 0.1..0.9",
            **self._flags,
        )
        return d

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None, covariates=None):
        check_covariates(self, contexts, covariates)  # raises: no past-only covariate path (module docstring)
        if loc_scale is not None:
            raise NotImplementedError(
                "TimesFM 2.5 has no replaceable observed-moment scaler (causal running stats, "
                "timesfm_2p5_torch.py:130-142); the H4 oracle is not available"
            )
        # float64 in: np.interp runs in double and the fp32 cast happens once, on the filled series
        # (timesfm_2p5_torch.py:442), which keeps L6 at fp32 rounding level.
        x = np.asarray(contexts, np.float64)
        if x.ndim != 2:
            raise ValueError(f"contexts must be (N, L), got {x.shape}")
        n, length = x.shape
        if n == 0:
            return np.zeros((0, H, len(taus)), np.float32)
        if length > self.max_context or H > self.max_horizon:  # never truncate silently (:181-183)
            self._compile(max(length, self.max_context), max(H, self.max_horizon))
        # ``forecast`` batches by ``global_batch_size`` and pads the last batch with dummy series
        # (timesfm_2p5_base.py:164-172, :190); shrink it for small calls to avoid wasted compute.
        self.tfm.global_batch_size = max(1, min(batch_size or self.batch_size, n))
        _, q = self.tfm.forecast(horizon=H, inputs=list(x))  # rows are copied at :180, x is untouched
        q = np.asarray(q, np.float32)
        if q.shape != (n, H, len(self.native_levels) + 1):
            raise RuntimeError(f"unexpected TimesFM output shape {q.shape}")
        return select_levels(q[..., 1:], self.native_levels, taus)  # drop index 0 (mean head)
