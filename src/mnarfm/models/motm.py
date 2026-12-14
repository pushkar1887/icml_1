"""MoTM wrapper (plan.md §4.6, §8.2; Le Naour et al., "Mixture of TimeFlow Models", evaluated in TMLR 2026,
arXiv 2511.05980). Code: github.com/TaharNbl/TSFM_Imputation (no licence file, research use), commit
``UPSTREAM_COMMIT``. The paper's own repository (EtienneLnr/MoTM) returns 404.

WEIGHTS ARE NOT PUBLIC [verified 2026-12-05]. The clone has ``assets/`` in .gitignore, no release, and the three
pre-trained INRs the paper says it used (trained on Electricity, Solar10T, Spanish Temperatures) are not on
Hugging Face under ``taharnbl`` (the only model there is TS-ICL) or in EtienneLnr/TimeFlow (``save_models/`` holds a
26-byte readme). ``checkpoint_dirs`` must therefore point at three directories laid out as
``model_k/ckpt/weights.pt`` + ``model_k/.hydra/config.yaml`` (cli/infer_motm.py:45-60), obtained from the authors.

What MoTM is. K = 3 frozen modulated INRs (TimeFlow). For one window, each INR's latent code is adapted by
``inner_steps`` gradient steps on the observed (t, z) pairs (src/modules/motm/tokenizer.py:94-106); the last
``inr_last_layers`` hidden layers of the K INRs are concatenated into features H(t); a ridge regression
H(t_obs) -> z_obs is solved per window and applied to the query timestamps (src/modules/motm/motm.py:27-35,
src/modules/motm/ridge.py:35-48). Everything is a deterministic function of the window.

Missing path [verified in code]: observed (t, y) pairs only. Missing points never enter any tensor: the context
tensors hold only the observed timestamps and values (src/data/dataloader/imputation.py:59-85); the series is
z-normalised by its observed mean and population std, std + 1e-7 (src/data/scaler.py:49-51;
src/tools/inference/timeflow/motm.py:76-77). Time is ``linspace(0, 1, T)`` over the *window* of T points
(src/data/utils/_base.py:201), so timestamps are i / (T - 1).

Distribution: NONE. Released MoTM is a point imputer (ridge mean). The paper (arXiv 2511.05980 §3.1.2, C.3) reports
MoTM WQL on levels 0.1..0.9 and says MoTM "natively supports quantile estimation", but the released code has no
quantile head (the only quantile code is the pinball loss for training the INRs, losses.py). We do not invent a
distribution: ``predict_quantiles`` / ``impute_quantiles`` accept ``taus == [0.5]`` (the point forecast) and raise
NotImplementedError otherwise. [FLAG] pointwise-error comparisons (MAE) are possible, pinball / coverage / PIT are not.

Causal use is a stretch. Upstream only evaluates imputation inside a window (observed points on both sides). The
causal call here places the L context points at timestamps i / (L + H - 1), i < L, and queries the H timestamps
(L + i) / (L + H - 1), exactly the trailing-block case of upstream's benchmark ("blocks" settings), but the INRs
were not trained with a missing tail longer than a few days, so this is extrapolation of a time-indexed regressor
(a ridge on INR features), not a forecaster. Report it as such.

Normalisation hook. The wrapper does the z-normalisation itself, always from ``(loc, scale)``; with
``loc_scale=None`` it uses ``own_loc_scale`` (nanmean, population std + 1e-7), so the identity test holds by
construction and the oracle hook replaces exactly the statistics upstream computes (motm.py:76-77 above).

Deviations from the upstream benchmark, all so a window's output does not depend on its batch:
- upstream pads every window of a batch to the same number of context points by duplicating random observed
  points (dataloader/imputation.py:64-85); here rows are grouped by number of observed points, no duplicates;
- upstream drops windows whose std <= 1e-6 (motm.py:81); here such a window returns its constant (loc);
- windows with no observed point return NaN.
Ridge strength follows scripts/bash/infer_benchmark.sh:47-55: 1 for pointwise missingness, 2 for blocks;
``predict_quantiles`` (a trailing block) uses the block value. ``inr_last_layers=2`` as in the same script.
"""

from __future__ import annotations

import importlib
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .base import Forecaster, set_deterministic
from .tsicl import _np, group_rows_by_count

UPSTREAM_REPO = "https://github.com/TaharNbl/TSFM_Imputation"
UPSTREAM_COMMIT = "10a05562eac73524d119883668fe4ebd3c3e9bf0"
EPS = 1e-7  # data/scaler.py: std = sqrt(var) + epsilon
FLAT = 1e-6  # tools/inference/timeflow/motm.py:81: windows with std <= 1e-6 are discarded upstream
DEFAULT_REPO = Path(__file__).resolve().parents[3] / "third_party" / "TSFM_Imputation"


def _moments(x: np.ndarray) -> np.ndarray:
    """(N, T) with NaN -> (N, 2) float64 (loc, scale) as upstream's CustomStandardScaler(dim=1, eps=1e-7)."""
    x = np.asarray(x, float)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loc = np.nanmean(x, axis=-1)
        scale = np.sqrt(np.nanmean((x - loc[:, None]) ** 2, axis=-1)) + EPS
    return np.stack([np.nan_to_num(loc, nan=0.0), np.nan_to_num(scale, nan=1.0)], axis=-1)


class MoTM(Forecaster):
    name = "motm"
    missing_path = ("observed (t, y) pairs only; missing points never enter a tensor "
                    "(dataloader/imputation.py:59-85); observed-moment z-norm, std + 1e-7 (data/scaler.py:49-51)")
    native_levels = (0.5,)  # point model; no distribution in the released code
    supports_loc_scale = True
    supports_retrospective = True  # impute_quantiles: two-sided T-now track

    def __init__(self, device: str = "cuda", checkpoint_dirs=None, repo_path=None, inr_last_layers: int = 2,
                 lambda_ridge_pointwise: float = 1.0, lambda_ridge_block: float = 2.0, batch_size: int = 128):
        import torch

        self.torch = torch
        set_deterministic(torch)
        self.device = torch.device(device if (not str(device).startswith("cuda") or torch.cuda.is_available())
                                   else "cpu")
        self.batch_size = batch_size
        self.lam = {"pointwise": float(lambda_ridge_pointwise), "block": float(lambda_ridge_block)}
        dirs = checkpoint_dirs or [d for d in os.environ.get("MNARFM_MOTM_DIRS", "").split(os.pathsep) if d]
        if not dirs:
            raise FileNotFoundError(
                "MoTM needs checkpoint_dirs (or env MNARFM_MOTM_DIRS): three directories model_k/ckpt/weights.pt "
                "+ model_k/.hydra/config.yaml. The pre-trained INRs are not public (see module docstring).")
        self.checkpoint_dirs = [str(d) for d in dirs]
        up = self._import_upstream(repo_path or os.environ.get("MNARFM_MOTM_REPO") or DEFAULT_REPO)
        loaded = [self._load_one(up, Path(d)) for d in self.checkpoint_dirs]
        # cli/infer_motm.py:154-156 caps the number of feature layers at the INR depth
        self.inr_last_layers = min(int(inr_last_layers), min(m["depth"] for m in loaded))
        params = {"inner_steps": [m["inner_steps"] for m in loaded], "inner_lr": [m["inner_lr"] for m in loaded],
                  "loss_type": [m["loss_type"] for m in loaded], "apply_asinh": [False] * len(loaded)}
        self.model = up.MoTM(list_inr=[m["inr"] for m in loaded], dict_params=params, inner_loop_fn=up.inner_loop,
                             inr_last_layers=self.inr_last_layers, agg_func="ridge",
                             lambda_ridge=self.lam["block"], lambda_ridge_cov=self.lam["block"],
                             share_ridge_weights=False, device=self.device)
        self._grids: dict[int, np.ndarray] = {}

    @staticmethod
    def _import_upstream(repo_path) -> SimpleNamespace:
        """Upstream is not a package: it imports itself as ``src.*`` (cli/infer_motm.py:21 puts the repo on
        sys.path). Needs torch, einops, omegaconf, hydra-core."""
        repo = Path(repo_path).resolve()
        if not (repo / "src" / "modules" / "motm" / "motm.py").is_file():
            raise FileNotFoundError(f"{repo} is not a TSFM_Imputation clone (scripts/clone_third_party.sh)")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        motm = importlib.import_module("src.modules.motm")
        if repo not in Path(motm.__file__).resolve().parents:
            raise ImportError(f"top-level package 'src' is shadowed: {motm.__file__} is not under {repo}")
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        return SimpleNamespace(MoTM=motm.MoTM, inner_loop=importlib.import_module("src.metalearning.metalearning").inner_loop,
                               instantiate=instantiate, OmegaConf=OmegaConf)

    def _load_one(self, up, d: Path) -> dict:
        """One TimeFlow INR as in cli/infer_motm.py:63-110. weights.pt is a pickle by the authors: only load files
        you trust."""
        pt, cfg = d / "ckpt" / "weights.pt", d / ".hydra" / "config.yaml"
        if not pt.is_file() or not cfg.is_file():
            raise FileNotFoundError(f"{d}: need ckpt/weights.pt and .hydra/config.yaml")
        ckpt = self.torch.load(pt, map_location=self.device, weights_only=False)
        cfg_inr, saved = up.OmegaConf.create(ckpt["cfg_inr"]), up.OmegaConf.load(cfg)
        inr = up.instantiate(cfg_inr).to(self.device)
        inr.load_state_dict(ckpt["inr"])
        inr.eval()
        return {"inr": inr, "inner_steps": saved.optim.inner_steps, "inner_lr": saved.optim.lr_code,
                "loss_type": saved.optim.loss_type, "depth": int(cfg_inr.depth)}

    def describe(self) -> dict:
        return {**super().describe(), "upstream": UPSTREAM_REPO, "upstream_commit": UPSTREAM_COMMIT,
                "checkpoint_dirs": self.checkpoint_dirs, "inr_last_layers": self.inr_last_layers,
                "lambda_ridge": self.lam, "agg_func": "ridge", "distribution": "none (point model)"}

    def own_loc_scale(self, contexts) -> np.ndarray:
        return _moments(contexts)

    @staticmethod
    def _check_taus(taus) -> None:
        if [round(float(t), 6) for t in taus] != [0.5]:
            raise NotImplementedError("MoTM's released code is a point model: only taus == [0.5] is available "
                                      "(no quantile head; see module docstring)")

    def _grid(self, T: int) -> np.ndarray:
        if T not in self._grids:  # torch.linspace as upstream (data/utils/_base.py:201), float32
            self._grids[T] = _np(self.torch.linspace(0.0, 1.0, T))
        return self._grids[T]

    def _t(self, a: np.ndarray):
        return self.torch.as_tensor(np.ascontiguousarray(a, np.float32), dtype=self.torch.float32, device=self.device)

    def _run(self, x: np.ndarray, query: np.ndarray, loc_scale, lam: float, bs: int) -> np.ndarray:
        """x: (N, T) window, NaN where the value is not observed (query timestamps included); the model sees the
        observed points only. Returns the point prediction at columns ``query`` -> (N, len(query)), data space."""
        if np.isinf(x).any():
            raise ValueError("windows must be finite or NaN; +-inf is not a missing marker")
        N, T = x.shape
        ls = _moments(x) if loc_scale is None else np.asarray(loc_scale, float)
        if ls.shape != (N, 2):
            raise ValueError("loc_scale must have one (loc, scale) row per window")
        loc, scale = ls[:, 0], ls[:, 1]
        has_obs = ~np.isnan(x).all(axis=1)
        flat = has_obs & (scale <= FLAT)
        out = np.full((N, len(query)), np.nan, np.float32)
        out[flat] = loc[flat, None]
        xg = np.where((has_obs & ~flat)[:, None], x, np.nan)  # rows still to fit; others are all-NaN and skipped
        grid = self._grid(T).astype(np.float32)
        self.model.set_regressor(lam, False, lam)
        for rows in group_rows_by_count(xg):
            for i in range(0, len(rows), bs):
                r = rows[i : i + bs]
                obs = ~np.isnan(x[r])
                idx = np.nonzero(obs)[1].reshape(len(r), -1)  # same count in every row: no padding, no duplicates
                z = (np.take_along_axis(x[r], idx, 1) - loc[r, None]) / scale[r, None]
                inputs = {"coords_c": self._t(grid[idx][..., None]), "series_c": self._t(z[..., None]),
                          "coords_t": self._t(np.broadcast_to(grid[query][None, :, None], (len(r), len(query), 1)))}
                y = _np(self.model(inputs, predict_on_context=False)["yhat_t"])[..., 0]  # (B, Q), z-space
                out[r] = (y * scale[r, None] + loc[r, None]).astype(np.float32)
        return out

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        """Causal use: L context points, query timestamps L..L+H-1 of the (L + H)-point window. Point forecast only."""
        self._check_taus(taus)
        if H <= 0:
            raise ValueError("H must be positive")
        x = np.asarray(contexts, np.float32)
        L = x.shape[1]
        window = np.concatenate([x, np.full((len(x), H), np.nan, np.float32)], axis=1)  # trailing missing block
        ls = self.own_loc_scale(x) if loc_scale is None else loc_scale  # same code path with or without the oracle
        q = self._run(window, np.arange(L, L + H), ls, self.lam["block"], batch_size or self.batch_size)
        return q[..., None]

    def impute_quantiles(self, windows, taus, batch_size=None, pattern: str = "pointwise", echo_observed: bool = True):
        """Two-sided use: (N, T) windows with NaN where missing -> (N, T, 1) point imputation. ``pattern`` picks the
        ridge strength of upstream's benchmark ("pointwise" 1, "block" 2)."""
        self._check_taus(taus)
        if pattern not in self.lam:
            raise ValueError("pattern must be 'pointwise' or 'block'")
        w = np.asarray(windows, np.float32)
        q = self._run(w, np.arange(w.shape[1]), None, self.lam[pattern], batch_size or self.batch_size)
        if echo_observed:
            q = np.where(np.isnan(w), q, w).astype(np.float32)
        return q[..., None]
