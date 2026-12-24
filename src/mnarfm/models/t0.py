"""t0-gamma (The Forecasting Company, arXiv 2609.24559) wrapper (plan.md §8.1, §5.5).

All upstream references are to ``third_party/t0/t0/`` = https://github.com/theforecastingcompany/tfc-t0
at commit a83ca76 (tfc-t0 0.6.1, Apache-2.0; PyPI ``tfc-t0``). Weights: HF ``theforecastingcompany/t0-gamma``
(Apache-2.0); its ``config.json`` (https://huggingface.co/theforecastingcompany/t0-gamma/raw/main/config.json,
read 2026-12-03, HF sha fef67aba) is the source of every checkpoint value quoted below. tfc-t0 >= 0.6.0 is
required: older releases ignore the conventions in gamma's config.json (CHANGELOG.md, 0.6.0).

Missing path [verified in code]: NaN is read as an absent observation and the network sees a mask.
  * ``TimeSeries.from_array`` marks NaN cells ``MaskType.MISSING`` (data.py:111-112; forecaster.py:308) and
    sets their value to 0.0 (data.py:124).
  * The scaler excludes every non-VALID cell from its statistics (scaler.py:105, :109, :41-53).
  * gamma's config has ``scaler_zero_no_value = false`` (config.py:62-64). Then a missing cell is NOT set
    to the scaled zero (that branch, scaler.py:123-127, is skipped); it enters as the scaled value of the
    raw number 0: ``asinh((0 - loc_t) / scale_t)`` with the running stats at that step (scaler.py:106-108,
    :118-120). So the fill is a raw-unit constant (0), not the mean. It is not affine-equivariant.
  * The patch encoder concatenates a per-point validity bit ``mask == VALID`` to the values
    (patch_encoder.py:73, :76), so the network is told which cells are missing (MNAR-informative).
  * Attention: a patch is dropped from attention only if all its cells are PAD (mask.py:58); missing cells
    are not PAD. ``trim_leading_missing=True`` (model card setting, forecaster.py:149-150, :229-230,
    :363-379) turns the NaN run before the first observation into PAD; those cells already scale to 0
    (running loc 0, scale clamp at 0.01), so only the attention mask of all-leading-NaN patches changes.

Normaliser [verified in code]: ``CausalScaler`` (scaler.py:75-143), NOT a single observed-moment pair.
  Every time step t is standardised with its own running mean and Bessel std over the recorded points up
  to t (Welford cumulative sums; scaler.py:32-53), ``scale = max(sqrt(var), 0.01)`` for gamma
  (``scaler_eps_mode = "std_clamp"``, ``scaler_eps = 0.01``), then ``asinh`` (``scaler_use_arcsinh``).
  The forecast is mapped back with ``sinh(.) * scale + loc`` taken at the last step of each patch
  (scaler.py:138-143); over the horizon every cell is invalid, so those stats equal the terminal ones.

``supports_loc_scale = False``: the model's statistics are a (V, T) array of running moments, so one
(loc, scale) pair per window cannot reproduce them and the identity test (``loc_scale = own_loc_scale(x)``
gives the plain forecast) is undefined. Replacing the pair at all steps by a constant would feed the
network an input distribution it was never trained on, and replacing only the terminal pair would leave
the input scaling biased. Passing ``loc_scale`` raises. ``own_loc_scale`` still returns the terminal
running statistics (loc = nanmean, scale = max(Bessel nan-std, 0.01)); the smoke test uses its scale as
the unit s_i, and they are the (loc, scale) used to rescale the forecast.

Native levels [verified]: 21 levels 0.01, 0.05, 0.10, ..., 0.90, 0.95, 0.99 (config.json
``quantile_levels``; read back from the loaded model). ``predict`` can interpolate between and
extrapolate beyond them (levels.py, quantile.py:104+), but we request exactly the trained levels and
refuse others via ``select_levels``. Output (N, H, K) float32; upstream replaces non-finite predictions
by 0.0 and only logs a warning (quantile.py:210-220, forecaster.py:275), so the ``finite`` smoke check
cannot see such a failure; ``describe()`` does not track it, grep the log for "non-finite".

Horizon / context [verified]: up to ``max_horizon = 1024`` steps in one pass, longer horizons roll out
autoregressively (forecaster.py:32, :60; rollout.py:191-196). No hard context cap in the code; L = 512 is
the README example and the context is left-padded to a multiple of the patch size 32 (patcher.py:81;
rollout.py:46). The training context length is [to verify in the paper].

Config choices (constructor arguments, all written to ``describe()``):
  trim_leading_missing=True   part of the model's own missing path (see above); equivariant.
  symmetric_averaging=False   upstream recommends True. It averages with the negated series, in which
                              missing values are linearly interpolated (forecaster.py:382-400): that is
                              an interpolation path inside the "own missing path" and it is skipped when
                              the history minimum is exactly 0 (:416-418, :240-246), so it is not affine
                              equivariant (L6) and doubles the compute.
  clip_nonnegative=False      post-hoc clip at 0 (forecaster.py:435-441): max(3 + 2f, 0) != 3 + 2 max(f, 0),
                              breaks L6 and adds a data-dependent prior.
  snap_integers=False         post-hoc rounding of integer-valued histories (same reason).
  Published t0-gamma scores use all three adjustments; our audit numbers are therefore not the leaderboard
  configuration, by design (plan.md §5.4 L6).

Precision / kernels [verified]: gamma's ``dtype`` is null, so there is no autocast and the whole forward
runs in fp32 (model.py:113, :199-202). Attention is ``F.scaled_dot_product_attention`` with an explicit
boolean mask (time_attention.py:69, group_attention.py:77): no flash-attention, no bf16/fp16-only kernel,
no ``torch.compile`` (grep over t0/ finds none outside the MLX runtime). On sm_75 fp32 SDPA with a bool
mask runs on the memory-efficient or math backend. ``predict`` runs under ``torch.inference_mode``
(model.py:156). Nothing is sampled, so the forecast is deterministic. Since 0.6.1 forecasts no longer
depend on how inputs are batched (CHANGELOG.md, 0.6.1).

Input modes (plan.md §2.3; V2 S0). Both are native [verified in code]; the checks are in the tests with a fake model,
the network itself has not been run on this path [to verify on the GPU, see the smoke check in the report].
* **MV, joint targets**: ``predict`` takes ``[B, V, T]`` ("multivariate, jointly forecast", forecaster.py:109-160) and
  returns ``[B, V, horizon, Q]``. ``TimeSeries.from_array`` gives every sample its own group id (``sample_ids`` repeated
  V times, data.py:127-128); the per-patch group mask lets only rows with the same group id attend to one another
  (mask.py:build_attention_masks), so the V channels of a window are forecast jointly and windows never interact.
  Normalisation is per row (``CausalScaler`` runs on every row, scaler.py:100-125), so every channel has its own
  running statistics. No cap on V in the code (grep over t0/ finds none); the group mask is ``(patches, V_batch,
  V_batch)`` over all rows of a call, so a call is chunked to ``batch_size`` rows.
* **MC, past-only covariates**: the variate role ``HISTORICAL`` (types.py) is a past-only covariate: it is withheld
  over the forecast region like a target and is not a returned row (rollout.py:prepare_rollout_buffer;
  ``VariateType.HISTORICAL`` has its own type embedding, patch_encoder.py:79-80, and is scaled causally like a target,
  scaler.py:112-115). The array API can only make TARGET rows (``from_array`` of ``[B, V, T]``), so MC builds a
  ``TimeSeries`` by hand: per window one TARGET row and C HISTORICAL rows, one group id, NaN -> MISSING mask and raw 0
  (as ``from_array`` does), width = L (no future columns), ``predict(ts, horizon, context_length=L)``; the output is
  ``[N, H, Q]`` in window order (README "Batched inference"). This is **not** the README's covariate recipe, which is
  ``future_covariates`` (known-future); those are never passed. ``trim_leading_missing`` trims every row of a window at
  the *target's* first observation (forecaster.py:_trim_leading_missing), so covariate values before it are dropped.
  A covariate row with no recorded point is a row of MISSING cells (scaler loc 0, scale clamp), like an all-NaN target.
  ``loc_scale`` is refused (as in the U path).
"""

from __future__ import annotations

import numpy as np

from .base import Forecaster, check_covariates, check_future_covariates, select_levels, set_deterministic

_GAMMA_LEVELS = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
                 0.8, 0.85, 0.9, 0.95, 0.99)  # config.json of t0-gamma


class T0(Forecaster):
    name = "t0"
    model_id = "theforecastingcompany/t0-gamma"
    missing_path = (
        "NaN -> MISSING mask + raw value 0 (data.py:111-124); gamma scaler_zero_no_value=false so the cell "
        "enters as asinh((0 - loc_t)/scale_t) with a per-point validity bit (scaler.py:106-120, "
        "patch_encoder.py:73); causal running-moment scaler over recorded points; leading NaN -> PAD "
        "(trim_leading_missing)"
    )
    native_levels = _GAMMA_LEVELS
    supports_loc_scale = False
    supports_covariates = True  # MC: HISTORICAL rows (past-only covariates)
    supports_future_covariates = True  # MC: FUTURE rows over context + horizon (from_array, data.py:150-200)
    supports_multivariate = True  # MV: [B, V, T] groups

    def __init__(
        self,
        device: str = "cuda",
        model_id: str | None = None,
        batch_size: int = 256,
        revision: str | None = None,
        trim_leading_missing: bool = True,
        symmetric_averaging: bool = False,
        clip_nonnegative: bool = False,
        snap_integers: bool = False,
    ):
        import torch
        from t0 import T0Forecaster  # PyPI ``tfc-t0``; absolute import, not this module

        self.torch = torch
        set_deterministic(torch)
        self.batch_size = batch_size
        self.device = device
        self.revision = revision
        self.model_id = model_id or self.model_id
        self._flags = dict(
            trim_leading_missing=trim_leading_missing,
            symmetric_averaging=symmetric_averaging,
            clip_nonnegative=clip_nonnegative,
            snap_integers=snap_integers,
        )
        # fp32 weights; dtype=None in config.json means no autocast (model.py:113).
        self.model = T0Forecaster.from_pretrained(self.model_id, revision=revision).to(device).float().eval()
        self.native_levels = tuple(round(float(q), 6) for q in self.model.config.quantile_levels)
        try:
            from importlib.metadata import version

            self.package_version = version("tfc-t0")
        except Exception:  # noqa: BLE001 - informational only
            self.package_version = None

    def describe(self) -> dict:
        d = super().describe()
        cfg = self.model.config
        d.update(
            model_id=self.model_id,
            revision=self.revision,
            tfc_t0_version=self.package_version,
            scaler=dict(eps=cfg.scaler_eps, eps_mode=cfg.scaler_eps_mode, arcsinh=cfg.scaler_use_arcsinh,
                        zero_no_value=cfg.scaler_zero_no_value),
            patch_size=cfg.patch_size,
            max_horizon_per_pass=self.model.max_horizon,
            **self._flags,
        )
        return d

    def own_loc_scale(self, contexts):
        """Terminal running statistics of the causal scaler (scaler.py:32-53), used to rescale the forecast.

        loc = mean of the recorded points; scale = Bessel std (ddof = 1), clamped below at ``scaler_eps``
        (std_clamp, gamma) or ``sqrt(var + eps)`` (variance_offset, alpha). No recorded point: loc 0.
        """
        x = np.asarray(contexts, np.float64)
        ok = np.isfinite(x)
        n = ok.sum(axis=-1)
        xz = np.where(ok, x, 0.0)
        loc = xz.sum(axis=-1) / np.maximum(n, 1)
        m2 = (np.where(ok, x - loc[:, None], 0.0) ** 2).sum(axis=-1)
        var = m2 / np.maximum(n - 1, 1)
        sc = self.model.scaler
        scale = np.sqrt(var + sc.eps) if sc.eps_mode == "variance_offset" else np.maximum(np.sqrt(var), sc.eps)
        return np.stack([loc, scale], axis=-1)

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None, covariates=None,
                          future_covariates=None):
        cov = check_covariates(self, contexts, covariates)
        fut = check_future_covariates(self, cov, future_covariates, H)
        if loc_scale is not None:
            raise NotImplementedError(
                "t0 normalises each step with causal running statistics (scaler.py:32-53); one (loc, scale) "
                "pair per window cannot reproduce them, so the H4 oracle / identity test is not available"
            )
        x = np.asarray(contexts, np.float32)
        if x.ndim != 2:
            raise ValueError(f"contexts must be (N, L), got {x.shape}")
        if H < 1:
            raise ValueError(f"H must be >= 1, got {H}")
        select_levels(np.zeros((1, len(self.native_levels))), self.native_levels, taus)  # fail before computing
        n = len(x)
        if n == 0:
            return np.zeros((0, H, len(taus)), np.float32)
        if fut is not None and cov.shape[1] > 0:
            return self._predict_future(x, cov.astype(np.float32), fut.astype(np.float32), H, taus,
                                        batch_size or self.batch_size)
        if cov is not None and cov.shape[1] > 0:
            return self._predict_mc(x, cov.astype(np.float32), H, taus, batch_size or self.batch_size)
        bs = batch_size or self.batch_size
        out = []
        for i in range(0, n, bs):
            f = self.model.predict(x[i : i + bs], horizon=H, quantile_levels=self.native_levels, **self._flags)
            q = f.quantiles.float().cpu().numpy()  # (B, H, K), K = len(native_levels)
            if q.shape != (len(x[i : i + bs]), H, len(self.native_levels)):
                raise RuntimeError(f"unexpected t0 output shape {q.shape}")
            out.append(q)
        return select_levels(np.concatenate(out).astype(np.float32, copy=False), self.native_levels, taus)

    def _timeseries_mc(self, x: np.ndarray, cov: np.ndarray):
        """(m, L) targets + (m, C, L) past-only covariates -> one ``TimeSeries``: per window a TARGET row and C
        HISTORICAL rows sharing a group id, width L (the forecast region is added by ``predict``)."""
        from t0 import MaskType, TimeSeries, VariateType  # absolute import: the PyPI package, not this module

        m, length = x.shape
        c = cov.shape[1]
        rows = np.concatenate([x[:, None, :], cov], axis=1).reshape(m * (c + 1), length)
        nan = np.isnan(rows)
        mask = np.where(nan, int(MaskType.MISSING), int(MaskType.VALID)).astype(np.int8)
        values = np.where(nan, 0.0, rows).astype(np.float32)  # from_array puts 0 on NaN cells (data.py:124)
        group = np.repeat(np.arange(m, dtype=np.int64), c + 1)
        kind = np.tile(np.array([int(VariateType.TARGET)] + [int(VariateType.HISTORICAL)] * c, np.int64), m)

        def tensor(a):
            return self.torch.as_tensor(a, device=self.device)

        return TimeSeries(variates=tensor(values), mask=tensor(mask),
                          group_ids=tensor(np.repeat(group[:, None], length, axis=1)),
                          variate_type=tensor(np.repeat(kind[:, None], length, axis=1)))

    def _predict_mc(self, x: np.ndarray, cov: np.ndarray, H: int, taus, bs: int) -> np.ndarray:
        select_levels(np.zeros((1, len(self.native_levels))), self.native_levels, taus)
        n, length = x.shape
        per = max(1, bs // (cov.shape[1] + 1))
        out = []
        for i in range(0, n, per):
            ts = self._timeseries_mc(x[i : i + per], cov[i : i + per])
            f = self.model.predict(ts, horizon=H, quantile_levels=self.native_levels, context_length=length,
                                   **self._flags)
            q = f.quantiles.float().cpu().numpy()  # (m, H, K): target rows only, in window order
            if q.shape != (len(x[i : i + per]), H, len(self.native_levels)):
                raise RuntimeError(f"unexpected t0 MC output shape {q.shape}")
            out.append(q)
        return select_levels(np.concatenate(out).astype(np.float32, copy=False), self.native_levels, taus)

    def _predict_future(self, x: np.ndarray, cov: np.ndarray, fut: np.ndarray, H: int, taus, bs: int) -> np.ndarray:
        """Known-future covariates (R023): upstream's own recipe, ``predict(targets (B, L), future_covariates (B, C,
        L + H))``. Each covariate is one FUTURE row over context and horizon, VALID where finite and MISSING on NaN
        (data.py:150-200); upstream checks ``horizon`` against the width they imply. Rows constant over the context are dropped upstream
        (forecaster.py:340-352)."""
        select_levels(np.zeros((1, len(self.native_levels))), self.native_levels, taus)
        full = np.concatenate([cov, fut], axis=2)  # (N, C, L + H)
        per = max(1, bs // (cov.shape[1] + 1))
        out = []
        for i in range(0, len(x), per):
            f = self.model.predict(x[i : i + per], horizon=H, future_covariates=full[i : i + per],
                                   quantile_levels=self.native_levels, **self._flags)
            q = f.quantiles.float().cpu().numpy()
            if q.shape != (len(x[i : i + per]), H, len(self.native_levels)):
                raise RuntimeError(f"unexpected t0 future-covariate output shape {q.shape}")
            out.append(q)
        return select_levels(np.concatenate(out).astype(np.float32, copy=False), self.native_levels, taus)

    def predict_quantiles_mv(self, panels, H, taus, batch_size=None, joint: bool = True):
        """(N, C, L) -> (N, C, H, K). ``joint=True``: ``predict`` on ``[B, V, T]``, the V channels of a window form one
        group; ``joint=False``: the channel-independent reference."""
        if not joint:
            return super().predict_quantiles_mv(panels, H, taus, batch_size=batch_size)
        x = np.asarray(panels, np.float32)
        if x.ndim != 3:
            raise ValueError(f"panels must be (N, C, L), got {x.shape}")
        if H < 1:
            raise ValueError(f"H must be >= 1, got {H}")
        select_levels(np.zeros((1, len(self.native_levels))), self.native_levels, taus)  # fail before computing
        n, c, _ = x.shape
        if n == 0:
            return np.zeros((0, c, H, len(taus)), np.float32)
        per = max(1, (batch_size or self.batch_size) // c)
        out = []
        for i in range(0, n, per):
            f = self.model.predict(x[i : i + per], horizon=H, quantile_levels=self.native_levels, **self._flags)
            q = f.quantiles.float().cpu().numpy()  # (m, C, H, K)
            if q.shape != (len(x[i : i + per]), c, H, len(self.native_levels)):
                raise RuntimeError(f"unexpected t0 MV output shape {q.shape}")
            out.append(q)
        return select_levels(np.concatenate(out).astype(np.float32, copy=False), self.native_levels, taus)
