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

Input modes (plan.md §2.3; V2 S0). Upstream = third_party/uni2ts @ cfd46d4, ``model/moirai2``. Both modes go through
``Moirai2Forecast.forward`` with ``target_dim`` / ``past_feat_dynamic_real_dim`` > 0; they exist in the code but
upstream says "have not tested on multivariate data" (forecast.py:1001, ``_format_preds``) and ``predict`` is
univariate only (forecast.py:437-446), and the training of the released checkpoint on multivariate or covariate data is
[to verify] in the paper (arXiv 2511.11698). Both are therefore implemented for ``entry="transform"`` only and for
H <= num_predict_token * patch_size (64): the recursion for longer horizons (forecast.py:316-428) is untested upstream
with several variates.
* **MC, past-only covariates** [verified in code]: ``past_feat_dynamic_real`` (B, L, C) with its observed mask
  ``past_observed_feat_dynamic_real`` (forecast.py:207-222; ``_convert`` appends them as extra variates with
  ``prediction_mask`` False and **no** future tokens, forecast.py:917-984). Nothing about the future is needed or
  passed. The covariate tokens carry the sample id of the window, a variate id of their own and the target's time
  ids (``_generate_time_id`` uses the target's observed mask only), so they enter attention at the patches they
  cover. Each covariate is scaled by its own recorded points (PackedStdScaler groups by ``(sample_id, variate_id)``,
  packed_scaler.py:84-95). NaN in a covariate follows the target's missing path: causal-mean fill by the same gluonts
  transform, observed mask taken before filling.
* **MV, joint targets** [verified in code]: ``target_dim = C``; the C channels of a window are C variates of one
  packed sequence (variate ids ``0..C-1``, one sample id), attention is causal in ``time_id`` and unrestricted across
  variates (``packed_causal_attention_mask(sample_id, time_id)``, module.py:156; variate identity enters through
  ``BinaryAttentionBias``), so the channels of a window attend to each other and windows never do (the window is the
  batch row). Output ``(B, K, H, C)`` (forecast.py:1002-1017). Per-channel normalisation: yes, the scaler is per
  ``(sample_id, variate_id)``. Max channels: no cap in the code (attention is ``(C * tokens)^2`` per window; rotary
  max_len bounds ``time_id``, not the sequence).
* The missing path of MC/MV is the U path's: each channel row goes through the one-channel default transform
  (``CausalMeanValueImputation``), because the multivariate default transform would use gluonts' default fill (not
  verified) and the audit must not change the fill rule between input modes. ``loc_scale`` is refused with
  covariates (one pair per window; the scaler is per variate).
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .base import Forecaster, check_covariates, check_future_covariates, select_levels, set_deterministic


class Moirai2(Forecaster):
    name = "moirai2"
    model_id = "Salesforce/moirai-2.0-R-small"
    missing_path = ("NaN -> causal-mean fill (gluonts CausalMeanValueImputation) + per-point observed mask; "
                    "observed-moment PackedStdScaler (Bessel, scale = sqrt(var + 1e-5))")
    native_levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    supports_loc_scale = True
    # G2 decision 7 (§19 2026-12-26): Moirai 2.0 leaves the MC/MV-capable set and is a channel-independent reference.
    # Its paper says the 2.0 model dropped multivariate forecasting and covariates (arXiv 2511.11698, §6), and R025
    # showed known-future values never reach the forecast. The past-covariate (MC) and joint (MV) paths stay for
    # reproducing R019 / R023 with ``channels=True``; no V2 table from R027 on uses them.
    supports_covariates = False  # MC with channels=True: past_feat_dynamic_real (entry="transform", H <= 64)
    # Known-future covariates do NOT reach the forecast (R025, §19 2026-12-25): the forecast (H <= 64) is read from the
    # target's last context token (forecast.py:249-253) under a time-causal mask (torch_util.py:44-54), so a horizon
    # token is never attended to; its values only enter the covariate's scaler. R025: permuting the horizon block in
    # time changes no forecast (max |dev| 0); swapping it between windows moves the median by 0.003-0.006 sd. The
    # path (feat_dynamic_real over context + horizon, forecast.py:771-800) stays for reproducing R023 / R025 with
    # known_future=True; no V2 table uses it.
    supports_future_covariates = False
    supports_multivariate = False  # MV with channels=True: target_dim = C, one packed sequence per window
    # PackedStdScaler defaults as shipped (packed_scaler.py; module.py:78). __init__ re-reads them from the loaded
    # scaler; the class values let own_loc_scale run without weights (aggregate.py's OS-out arm, on the CPU)
    _correction = 1
    _min_scale = 1e-5

    def __init__(self, device: str = "cuda", model_id: str | None = None, batch_size: int = 256,
                 entry: str = "transform", oracle_scope: str = "first", module=None, known_future: bool = False,
                 channels: bool = False):
        import torch

        if known_future:  # R023 / R025 reproduction only (see supports_future_covariates)
            self.supports_future_covariates = True
            channels = True
        if channels:  # R019 / R023 reproduction only (G2 decision 7: no MC / MV arm for Moirai 2.0 in V2 tables)
            self.supports_covariates = True
            self.supports_multivariate = True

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

    # ---- MC / MV ----------------------------------------------------------------------------------
    def _joint_forecaster(self, L: int, H: int, target_dim: int, past_dim: int, future_dim: int = 0):
        key = (L, H, target_dim, past_dim, future_dim)
        if key not in self._fc:
            from uni2ts.model.moirai2 import Moirai2Forecast

            fc = Moirai2Forecast(prediction_length=H, target_dim=target_dim, feat_dynamic_real_dim=future_dim,
                                 past_feat_dynamic_real_dim=past_dim, context_length=L, module=self.module)
            self._fc[key] = fc.to(self.device)
        return self._fc[key]

    def _fill_rows(self, fc1, rows: np.ndarray):
        """(M, L) float32 rows -> (values (M, L), observed (M, L)) through the one-channel default transform, i.e. the
        U path's fill (causal mean) and its observed mask (taken before filling)."""
        entries = list(fc1.get_default_transform()(iter([{"target": row} for row in rows.copy()]), is_train=False))
        vals = np.stack([e["target"][0] for e in entries]).astype(np.float32)
        obs = np.stack([e["observed_target"][0] for e in entries]).astype(bool)
        return vals, obs

    def _forward_joint(self, targets: np.ndarray, past: np.ndarray | None, H: int, bs: int,
                       known: np.ndarray | None = None) -> np.ndarray:
        """targets (N, Ct, L), past-only covariates (N, Cp, L) or None -> (N, K, H, Ct). One batch row per window.

        ``known`` (N, Cf, L + H): covariates known over context and horizon (R023), sent as ``feat_dynamic_real`` with
        ``observed_feat_dynamic_real``; upstream splits them at ``context_length`` into context and future tokens
        (forecast.py:771-800). NaN is filled like the other covariate rows here (causal mean, observed mask taken
        before filling); upstream's own transform would fill 0 (gluonts' default imputation) — only the MV arm,
        where the channel has gaps, can tell the two apart."""
        torch = self.torch
        if self.entry != "transform":
            raise NotImplementedError("MC / MV are implemented for entry='transform' only (predict() is univariate)")
        if H > int(self.module.num_predict_token) * self.patch_size:
            raise NotImplementedError("MC / MV with the recursive decode (H > num_predict_token * patch_size) are "
                                      "untested upstream")
        n, ct, L = targets.shape
        cp = 0 if past is None else past.shape[1]
        cf = 0 if known is None else known.shape[1]
        fc = self._joint_forecaster(L, int(H), ct, cp, cf)
        fc1 = self._forecaster(L, int(H))  # one-channel forecaster: only its transform is used
        per = max(1, bs // (ct + cp + cf))
        dev = fc.device
        out = []
        for i in range(0, n, per):
            t = targets[i : i + per]
            m = len(t)
            tv, to = self._fill_rows(fc1, np.ascontiguousarray(t.reshape(m * ct, L), dtype=np.float32))
            kw = dict(past_target=torch.as_tensor(tv.reshape(m, ct, L).transpose(0, 2, 1).copy(),
                                                  dtype=torch.float32, device=dev),
                      past_observed_target=torch.as_tensor(to.reshape(m, ct, L).transpose(0, 2, 1).copy(),
                                                           dtype=torch.bool, device=dev),
                      past_is_pad=torch.zeros((m, L), dtype=torch.bool, device=dev))
            if cp:
                c = past[i : i + per]
                cv, co = self._fill_rows(fc1, np.ascontiguousarray(c.reshape(m * cp, L), dtype=np.float32))
                kw["past_feat_dynamic_real"] = torch.as_tensor(cv.reshape(m, cp, L).transpose(0, 2, 1).copy(),
                                                               dtype=torch.float32, device=dev)
                kw["past_observed_feat_dynamic_real"] = torch.as_tensor(co.reshape(m, cp, L).transpose(0, 2, 1).copy(),
                                                                        dtype=torch.bool, device=dev)
            if cf:
                w = known.shape[2]
                kv, ko = self._fill_rows(fc1, np.ascontiguousarray(known[i : i + per].reshape(m * cf, w), dtype=np.float32))
                kw["feat_dynamic_real"] = torch.as_tensor(kv.reshape(m, cf, w).transpose(0, 2, 1).copy(),
                                                          dtype=torch.float32, device=dev)
                kw["observed_feat_dynamic_real"] = torch.as_tensor(ko.reshape(m, cf, w).transpose(0, 2, 1).copy(),
                                                                   dtype=torch.bool, device=dev)
            with torch.no_grad():
                q = fc(**kw).detach().float().cpu().numpy()
            q = np.asarray(q, np.float32)
            if q.ndim == 3:  # forward squeezes a single target variate: (B, K, H)
                q = q[..., None]
            if q.shape != (m, len(self.native_levels), H, ct):
                raise RuntimeError(f"unexpected Moirai2 joint output shape {q.shape}")
            out.append(q)
        return np.concatenate(out)

    def predict_quantiles_mv(self, panels, H, taus, batch_size=None, joint: bool = True):
        """(N, C, L) -> (N, C, H, K). ``joint=True``: the C channels of a window are variates of one packed sequence
        (they attend to each other, windows never do); ``joint=False``: the channel-independent reference."""
        if not joint:
            return super().predict_quantiles_mv(panels, H, taus, batch_size=batch_size)
        if not self.supports_multivariate:  # G2 decision 7: joint MV only for R019 / R023 reproduction
            raise ValueError("moirai2 has no joint (MV) path in V2 (channels=True reproduces R019 / R023); "
                             "it is a channel-independent reference")
        x = np.array(panels, dtype=np.float32, copy=True)
        if x.ndim != 3:
            raise ValueError(f"panels must be (N, C, L), got {x.shape}")
        q = self._forward_joint(x, None, int(H), batch_size or self.batch_size)  # (N, K, H, C)
        return select_levels(q.transpose(0, 3, 2, 1), self.native_levels, taus)

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None, covariates=None,
                          future_covariates=None):
        cov = check_covariates(self, contexts, covariates)
        fut = check_future_covariates(self, cov, future_covariates, H)
        if cov is not None and cov.shape[1] > 0:
            if loc_scale is not None:
                raise NotImplementedError("loc_scale with covariates is not defined (the scaler is per variate)")
            x = np.array(contexts, dtype=np.float32, copy=True)
            if fut is not None:  # the channels are known over context + horizon: feat_dynamic_real only
                known = np.concatenate([cov, fut], axis=2).astype(np.float32)
                q = self._forward_joint(x[:, None, :], None, int(H), batch_size or self.batch_size, known=known)
            else:
                q = self._forward_joint(x[:, None, :], np.array(cov, dtype=np.float32), int(H),
                                        batch_size or self.batch_size)  # (N, K, H, 1)
            return select_levels(q[..., 0].transpose(0, 2, 1), self.native_levels, taus)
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
