"""TS-ICL wrapper (plan.md §4.6, §8.2; tsicl 0.2.1, EDF-Lab/ts-icl, NeurIPS 2026, non-commercial licence).

Weights: Hugging Face ``taharnbl/TS-ICL``, file ``tsicl-v1.ckpt`` (219 MB, one checkpoint with two networks:
an *imputer* trained with masking and a *forecaster* trained causally). Pinned here to revision
``HF_REVISION`` and verified against ``CKPT_SHA256`` so a silent upstream re-upload cannot change a run.

Missing path [verified in code]: observed (t, y) pairs only. Each series sits on a fixed time grid; NaN
positions are dropped from the in-context set and their timestamps stay on the grid
(utils/task_utils.py:41-99 ``prepare_context_tensors``; pipeline.py:381-385 for the forecaster grid).
The context is z-normalised by its observed mean and population std (pipeline.py:1363-1364,
utils/scaler.py:56-58; a zero std becomes 1e-5), which is the observed-moment estimator of the base class,
so ``own_loc_scale`` is the base default (restricted to the last ``max_context_length`` points) and the
oracle hook replaces exactly that scaler.

Distribution: the model is natively a quantile model with 99 outputs, levels 0.01..0.99
(``start_quantile=0.01, end_quantile=0.99, nb_quantiles=99`` in the checkpoint config; pipeline.py:191-199).
Requested levels are read from that head; nothing is interpolated or extrapolated.

Two uses
- ``predict_quantiles`` (causal, T-now / T-fc). Default ``causal_mode="forecast"``: the upstream *forecaster*
  network with a partially observed look-back. This is a native, benchmarked use (README "partially observed
  look-back"; bench/fevbench/tsicl_missing_values.py calls ``forecast`` on NaN-masked targets). Context and
  query timestamps are on the forecaster grid linspace(0, 1, max_context + max_target): the L context steps end
  at the grid threshold and the H targets follow (pipeline.py:381-385), i.e. timestamps L..L+H-1 relative to
  the context start. ``causal_mode="impute"`` instead feeds the *imputer* a window of length L+H whose last H
  points are missing (a trailing block) and reads the last H points. It is the MoTM-style use, kept for the
  forecaster-vs-imputer comparison. The two networks have different weights, so the two modes differ.
- ``impute_quantiles`` (two-sided): the imputer on a window with NaN anywhere (pipeline.py:502-510 queries the
  whole window). Observed points are echoed by default.

Batch independence. Upstream pads every series of a batch to the batch's shortest NaN count by duplicating
random observed points (utils/task_utils.py:41-99, utils/utils.py:83-135, seeded), so one window's output
would depend on which windows share its batch. Here rows are grouped by their number of observed points, so no
padding or duplication ever happens and a window's forecast is the same alone or in any batch. A series with no
observed point is refused by upstream (utils/data_adapter.py:149); here its output rows are NaN.

Horizons above ``max_target_length`` (672 in the dummy checkpoint; the real value is [to verify] on first load,
see ``describe()``) use upstream's deterministic roll-out (pipeline.py:1073), which refits the scaler on the
extended context; the oracle hook is refused there.
"""

from __future__ import annotations

import hashlib
import importlib
from contextlib import contextmanager

import numpy as np

from .base import Forecaster, select_levels, set_deterministic

HF_REPO = "taharnbl/TS-ICL"
HF_REVISION = "19c94031439fb31f36ce395088ee50a6762d3774"  # repo sha seen 2026-12-05 (lastModified 2026-07-07)
CKPT_FILE = "tsicl-v1.ckpt"
CKPT_SHA256 = "a67ae9f694c2a83cfc8e7ec41745ff4f41a4a76ee2b17172ec3430d8d29da431"
NATIVE_LEVELS = tuple(round(i / 100, 2) for i in range(1, 100))


def group_rows_by_count(x: np.ndarray):
    """Rows of ``x`` (N, T) grouped by number of recorded (non-NaN) points, rows with none left out.

    Returns a list of index arrays, one per distinct count, so that a batch never mixes counts."""
    n_obs = (~np.isnan(x)).sum(axis=1)
    return [np.flatnonzero(n_obs == n) for n in np.unique(n_obs[n_obs > 0])]


def _np(t) -> np.ndarray:
    if hasattr(t, "detach"):
        t = t.detach().cpu()
    return np.asarray(t, dtype=np.float32)


def _sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


class TsIcl(Forecaster):
    name = "ts-icl"
    missing_path = ("observed (t, y) pairs only; NaN points dropped from the in-context set, timestamps stay on "
                    "the fixed grid (task_utils.py:41-99); observed-moment z-norm (pipeline.py:1363)")
    native_levels = NATIVE_LEVELS
    supports_loc_scale = True

    def __init__(self, device: str = "cuda", model_path: str | None = None, revision: str = HF_REVISION,
                 batch_size: int = 32, causal_mode: str = "forecast", expected_sha256: str | None = CKPT_SHA256):
        if causal_mode not in ("forecast", "impute"):
            raise ValueError("causal_mode must be 'forecast' or 'impute'")
        import torch

        self.torch = torch
        set_deterministic(torch)
        self.pl = importlib.import_module("tsicl.pipeline")
        self.batch_size = batch_size
        self.causal_mode = causal_mode
        self.revision = revision
        # upstream also falls back to CPU when CUDA is absent (pipeline.py:211-219); the oracle tensors must follow
        self.device = torch.device(device if (not str(device).startswith("cuda") or torch.cuda.is_available())
                                   else "cpu")
        self.ckpt_path = self._resolve_checkpoint(model_path, revision, expected_sha256)
        self.model = self.pl.TSICL(model_path=self.ckpt_path, allow_auto_download=False)
        self.max_context_length = int(self.model.max_context_length)
        self.max_target_length = int(self.model.max_target_length)
        head = self.model.forecaster.tf_icl
        grid = np.linspace(head.start_quantile * 100, head.end_quantile * 100, head.nb_quantiles)
        self.native_levels = tuple(round(float(q) / 100, 6) for q in grid)

    @staticmethod
    def _resolve_checkpoint(model_path, revision, expected_sha256) -> str:
        if model_path is None:
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(repo_id=HF_REPO, filename=CKPT_FILE, revision=revision)
        if expected_sha256 is not None and _sha256(str(model_path)) != expected_sha256:
            raise RuntimeError(f"checkpoint {model_path} does not match the pinned sha256; "
                               "pass expected_sha256=None only for a deliberately different checkpoint")
        return str(model_path)

    def describe(self) -> dict:
        try:
            version = importlib.import_module("tsicl.__about__").__version__
        except (ImportError, AttributeError):
            version = None
        return {**super().describe(), "hf_repo": HF_REPO, "revision": self.revision, "ckpt": CKPT_FILE,
                "sha256": CKPT_SHA256, "tsicl_version": version, "causal_mode": self.causal_mode,
                "max_context_length": self.max_context_length, "max_target_length": self.max_target_length,
                "point_estimator": "unused (quantiles only)", "denormalize": True, "replace_by_gt": False}

    def own_loc_scale(self, contexts) -> np.ndarray:
        # upstream keeps the last max_context_length steps of the look-back (pipeline.py:381)
        return super().own_loc_scale(np.asarray(contexts, float)[:, -self.max_context_length:])

    @contextmanager
    def _oracle(self, loc_scale):
        """Replace the (loc, std) of the context scaler. The scaler is built inside ``_predict_batch`` from the
        module global ``CustomStandardScaler`` (pipeline.py:1363), so the hook swaps that global for a subclass
        whose ``fit`` overwrites the target scaler (dim=1; the covariate scaler uses dim=-2 and is untouched)."""
        if loc_scale is None:
            yield
            return
        torch, pl = self.torch, self.pl
        base = pl.CustomStandardScaler
        ls = np.asarray(loc_scale, np.float32)
        loc = torch.as_tensor(ls[:, 0], dtype=torch.float32, device=self.device).reshape(-1, 1, 1)
        scale = torch.as_tensor(ls[:, 1], dtype=torch.float32, device=self.device).reshape(-1, 1, 1)

        class Hooked(base):
            def fit(inner, X, mask=None):
                base.fit(inner, X, mask)
                if inner.dim == 1:
                    if X.shape[0] != loc.shape[0]:
                        raise RuntimeError("oracle loc_scale is not aligned with the model batch")
                    inner.mean, inner.std = loc, scale

        pl.CustomStandardScaler = Hooked
        try:
            yield
        finally:
            pl.CustomStandardScaler = base

    def _levels(self, taus) -> list:
        levels = [round(float(t), 6) for t in taus]
        select_levels(np.zeros(len(self.native_levels)), self.native_levels, levels)  # raises outside the grid
        return levels

    def _call(self, xb: np.ndarray, kind: str, H, levels) -> np.ndarray:
        """One upstream pass on rows that all have the same number of observed points -> (B, T_out, K)."""
        if kind == "forecast":
            _, q = self.model.forecast(inputs=xb, prediction_length=H, batch_size=len(xb), quantile_levels=levels,
                                       device=self.device, denormalize=True, squeeze_output=False)
        else:
            _, q = self.model.impute(inputs=xb, batch_size=len(xb), quantile_levels=levels, device=self.device,
                                     denormalize=True, replace_by_gt=False, squeeze_output=False)
        return _np(q)[:, 0]  # (B, 1, T_out, K) -> (B, T_out, K)

    def _run(self, x: np.ndarray, kind: str, H, levels, loc_scale, bs: int) -> np.ndarray:
        if np.isinf(x).any():
            raise ValueError("contexts must be finite or NaN; +-inf is not a missing marker")
        T_out = H if kind == "forecast" else x.shape[1]
        out = np.full((len(x), T_out, len(levels)), np.nan, np.float32)
        ls_all = None if loc_scale is None else np.asarray(loc_scale, np.float32)
        if ls_all is not None and len(ls_all) != len(x):
            raise ValueError("loc_scale must have one (loc, scale) row per context")
        for rows in group_rows_by_count(x):
            for i in range(0, len(rows), bs):
                r = rows[i : i + bs]
                with self._oracle(None if ls_all is None else ls_all[r]):
                    out[r] = self._call(x[r], kind, H, levels)
        return out

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        bs = batch_size or self.batch_size
        x = np.asarray(contexts, np.float32)
        levels = self._levels(taus)
        L = x.shape[1]
        if H <= 0:
            raise ValueError("H must be positive")
        if self.causal_mode == "forecast":
            if loc_scale is not None and H > self.max_target_length:
                raise NotImplementedError("oracle loc_scale with the roll-out (H > max_target_length) is not hooked")
            return self._run(x, "forecast", H, levels, loc_scale, bs)
        if L + H > self.max_context_length:
            raise ValueError(f"causal_mode='impute' needs L + H <= {self.max_context_length}, got {L + H}")
        window = np.concatenate([x, np.full((len(x), H), np.nan, np.float32)], axis=1)  # trailing missing block
        return self._run(window, "impute", None, levels, loc_scale, bs)[:, L:]

    def impute_quantiles(self, windows, taus, batch_size=None, echo_observed: bool = True):
        """Two-sided use: (N, T) windows with NaN where missing -> (N, T, K). ``echo_observed`` writes the
        recorded value into every quantile at recorded timestamps (upstream would return its reconstruction)."""
        bs = batch_size or self.batch_size
        w = np.asarray(windows, np.float32)
        if w.shape[1] > self.max_context_length:
            raise ValueError(f"imputation supports windows of at most {self.max_context_length} points "
                             "(pipeline.py:1184)")
        q = self._run(w, "impute", None, self._levels(taus), None, bs)
        if echo_observed:
            q = np.where(np.isnan(w)[..., None], q, w[..., None]).astype(np.float32)
        return q
