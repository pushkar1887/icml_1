"""Trained controls (plan.md §7.4): models trained per dataset on the MNAR-masked calibration windows.

They answer "is the damage TSFM-specific?": the same masks, the same windows and the same scores as the zero-shot
TSFMs, but the model has *seen* the mechanism during training.

Interface (``fit`` / ``save`` / ``load`` / ``search`` / the ``Forecaster`` predict methods)
---------------------------------------------------------------------------------------
* ``fit(train, val, seed, L, H)``: ``train`` and ``val`` are float arrays (N, W) or (N, W, C) with NaN where a value is
  not recorded (the MNAR mask is already applied by the caller). **There is no truth argument**: hidden values never
  enter the model, as an input or as a target (law L-leak, tests/test_controls.py). Channel 0 is the target; channels
  1.. are past-only covariates (MC mode).
* Width W. Forecasters (GRU-D, ChannelTokenFormer): W = L + H, the context is ``[:, :L]`` and the target ``[:, L:, 0]``.
  Imputers (SAITS, BRITS, CSDI, DMM): the model has a fixed number of steps W. With ``H`` given W must be L + H, so
  that the **causal** track can feed a window of length L + H whose last H steps are NaN and read those H steps
  (no information after the forecast origin enters). Without ``H`` only the retrospective track exists.
* Two T-now tracks (plan.md §7.1). Causal = ``predict_quantiles`` (imputers) or the native forecast (forecasters);
  retrospective = ``impute_quantiles`` (two-sided, imputers only). Rank only within a track.
* Normalisation. Every control normalises each window by its **observed** mean and population std
  (``Forecaster.own_loc_scale``; std 0 -> 1e-5), and denormalises the output. With ``loc_scale`` given, the pair
  replaces the target channel's own statistics (the H4 oracle intervention), through the same code path, so the
  identity test holds. DMM does not support the hook (its CNN backbone renormalises inside, DMM.py:380-387).
* Distributions. SAITS and BRITS are deterministic imputers: ``taus == [0.5]`` only. CSDI and DMM return quantiles of
  ``n_samples`` samples (deterministic given the sampling seed and the batch size). GRU-D and ChannelTokenFormer
  have their head and loss replaced by a multi-quantile pinball head on 0.1..0.9 (our modification).
* ``search`` = the authors' defaults + ``n_trials`` random trials, scored by the validation loss of ``fit``
  (self-supervised, recorded values only; plan.md §7.4 fairness rules).
"""

from __future__ import annotations

import json
import random
import time
import warnings
from pathlib import Path

import numpy as np

from ..models.base import Forecaster, check_covariates, select_levels, set_deterministic

EPS_SCALE = 1e-5  # Forecaster.own_loc_scale: a constant window gets scale 1e-5
GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as3d(a, name: str = "array") -> np.ndarray:
    """(N, W) or (N, W, C) -> float64 (N, W, C); +-inf is not a missing marker."""
    x = np.asarray(a, float)
    if x.ndim == 2:
        x = x[..., None]
    if x.ndim != 3:
        raise ValueError(f"{name} must be (N, W) or (N, W, C), got {x.shape}")
    if np.isinf(x).any():
        raise ValueError(f"{name}: +-inf is not a missing marker (use NaN)")
    return x


def observed_moments(x: np.ndarray) -> np.ndarray:
    """(N, W, C) with NaN -> (N, C, 2) (loc, scale): Forecaster.own_loc_scale applied per channel."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loc = np.nan_to_num(np.nanmean(x, axis=1), nan=0.0)
        scale = np.nan_to_num(np.sqrt(np.nanmean((x - loc[:, None, :]) ** 2, axis=1)), nan=1.0)
    scale = np.where(scale == 0, EPS_SCALE, scale)
    return np.stack([loc, scale], axis=-1)


def normalise(x: np.ndarray, stats: np.ndarray) -> np.ndarray:
    return ((x - stats[:, None, :, 0]) / stats[:, None, :, 1]).astype(np.float32)


def pinball(q, y, mask, taus):
    """Multi-quantile pinball loss, mean over recorded targets and levels. q (B, H, K), y (B, H), mask (B, H) in {0, 1}."""
    err = y.unsqueeze(-1) - q
    loss = (taus * err).clamp(min=0) + ((taus - 1.0) * err).clamp(min=0)
    return (loss * mask.unsqueeze(-1)).sum() / (mask.sum() * q.shape[-1]).clamp(min=1.0)


def fit_loop(module, train_epoch, val_epoch, epochs: int, patience: int, after_epoch=None) -> dict:
    """Early-stopping loop shared by the controls that do not use PyPOTS' trainer (GRU-D, DMM, ChannelTokenFormer).
    ``train_epoch(ep) -> mean train loss`` and ``val_epoch() -> validation loss``; the best state (lowest finite
    validation loss) is restored at the end. ``patience`` <= 0 disables early stopping."""
    import copy

    import torch

    best, best_state, best_ep, bad, hist = float("inf"), None, 0, 0, []
    for ep in range(1, int(epochs) + 1):
        t0 = time.time()
        module.train()
        tl = float(train_epoch(ep))
        module.eval()
        with torch.no_grad():
            vl = float(val_epoch())
        hist.append({"epoch": ep, "train_loss": tl, "val_loss": vl, "seconds": round(time.time() - t0, 3)})
        if np.isfinite(vl) and vl < best:
            best, best_ep, bad = vl, ep, 0
            best_state = copy.deepcopy(module.state_dict())
        else:
            bad += 1
        if after_epoch is not None:
            after_epoch(ep)
        if patience > 0 and bad >= patience:
            break
    if best_state is None:
        raise ValueError("no finite validation loss in any epoch (NaN/inf): check the data and the learning rate")
    module.load_state_dict(best_state)
    return {"best_val_loss": best, "best_epoch": best_ep, "epochs_run": len(hist), "history": hist,
            "epoch_seconds_mean": float(np.mean([h["seconds"] for h in hist]))}


class TrainedControl(Forecaster):
    name = "control"
    kind = "imputer"  # or "forecaster"
    point_only = False
    upstream: dict = {}
    defaults: dict = {}
    search_space: dict = {}
    supports_loc_scale = True
    supports_covariates = True
    supports_multivariate = False

    def __init__(self, device: str = "cuda", checkpoint=None, repo_path=None, **hp):
        bad = sorted(set(hp) - set(self.defaults))
        if bad:
            raise TypeError(f"{self.name}: unknown hyper-parameters {bad}; known: {sorted(self.defaults)}")
        import torch

        self.torch = torch
        set_deterministic(torch)
        self.hp = {**self.defaults, **hp}
        self.device = torch.device(device if (not str(device).startswith("cuda") or torch.cuda.is_available()) else "cpu")
        self.repo_path = repo_path
        self.seed = None
        self.L = None
        self.H = None
        self.C = None
        self.width = None
        self.train_log = None
        self.fitted = False
        if checkpoint is not None:
            self.load(checkpoint)

    # ---- hooks for subclasses -------------------------------------------------------------------------------
    def _build(self) -> None:
        """Create the network from ``self.hp`` and ``self.width / self.C / self.L / self.H``."""
        raise NotImplementedError

    def _module(self):
        """The torch module whose ``state_dict`` is saved."""
        raise NotImplementedError

    def _fit(self, tr: np.ndarray, va: np.ndarray) -> dict:
        """Train on (N, W, C) windows with NaN at not-recorded points; must return ``best_val_loss`` and
        ``val_metric``; per-epoch history in ``history``."""
        raise NotImplementedError

    def _extra_config(self) -> dict:
        return {}

    # ---- fit ----------------------------------------------------------------------------------------------------
    def _check_data(self, train, val, L: int, H):
        tr, va = as3d(train, "train"), as3d(val, "val")
        if tr.shape[1:] != va.shape[1:]:
            raise ValueError(f"train {tr.shape} and val {va.shape} must share (W, C)")
        W = tr.shape[1]
        if H is None and self.kind == "forecaster":
            raise ValueError(f"{self.name} is a forecaster: H is required")
        if H is not None and W != L + H:
            raise ValueError(f"window width W={W} must equal L + H = {L + H}"
                             + (" (the causal track feeds a window of length L + H)" if self.kind == "imputer" else ""))
        if len(tr) < 2 or len(va) < 1:
            raise ValueError("need at least 2 train and 1 val windows")
        return tr, va

    def fit(self, train, val, seed: int, L: int, H: int | None = None) -> dict:
        tr, va = self._check_data(train, val, int(L), H)
        self.seed, self.L, self.H = int(seed), int(L), None if H is None else int(H)
        self.width, self.C = int(tr.shape[1]), int(tr.shape[2])
        seed_all(self.seed)
        self._build()
        t0 = time.time()
        log = self._fit(tr, va)
        log["seconds"] = round(time.time() - t0, 3)
        log["seconds_per_epoch"] = round(log["seconds"] / max(int(log.get("epochs_run", 1)), 1), 4)
        log["n_train"], log["n_val"] = int(len(tr)), int(len(va))
        log["observed_fraction_train"] = float(np.isfinite(tr).mean())
        self.train_log = log
        self.fitted = True
        self._module().eval()
        return log

    # ---- search -------------------------------------------------------------------------------------------------
    def _sample_trial(self, rng: np.random.Generator) -> dict:
        out = {}
        for k, spec in self.search_space.items():
            if spec[0] == "choice":
                out[k] = spec[1][int(rng.integers(len(spec[1])))]
            elif spec[0] == "loguniform":
                out[k] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
            else:
                raise ValueError(spec)
        return self._fix_trial({**self.hp, **out})

    def _fix_trial(self, hp: dict) -> dict:
        return hp

    def search(self, train, val, n_trials: int = 10, seed: int = 0, L: int | None = None, H: int | None = None) -> dict:
        """The authors' defaults (trial 0, plus any hyper-parameter the caller fixed in the constructor) and
        ``n_trials`` random trials from ``search_space``, each fitted with ``seed`` and scored by the validation
        loss. Returns the best hyper-parameters and every trial's score; ``self.hp`` is set to the best."""
        L = self.L if L is None else L
        H = self.H if H is None else H
        if L is None:
            raise ValueError("search needs L (and H) when the control has not been fitted yet")
        rng = np.random.default_rng([seed, 7])
        trials_hp = [("default", dict(self.hp))] + [("random", self._sample_trial(rng)) for _ in range(n_trials)]
        trials, best = [], None
        for i, (kind, hp) in enumerate(trials_hp):
            rec = {"trial": i, "kind": kind, "hp": {k: v for k, v in hp.items() if k in self.search_space or i == 0}}
            t0 = time.time()
            ctrl = type(self)(device=self.device.type, repo_path=self.repo_path, **hp)
            try:
                log = ctrl.fit(train, val, seed=seed, L=L, H=H)
                rec.update(val_loss=float(log["best_val_loss"]), val_metric=log["val_metric"], status="ok",
                           epochs_run=int(log.get("epochs_run", -1)))
                if np.isfinite(rec["val_loss"]) and (best is None or rec["val_loss"] < trials[best]["val_loss"]):
                    best = i
                    best_full = hp
            except Exception as e:  # a failed trial (OOM, NaN) is recorded, not fatal
                rec.update(val_loss=float("nan"), status=f"error: {type(e).__name__}: {str(e)[:200]}")
            rec["seconds"] = round(time.time() - t0, 3)
            trials.append(rec)
            del ctrl
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
        if best is None:
            raise RuntimeError(f"{self.name}: every search trial failed: {[t['status'] for t in trials]}")
        self.hp = dict(best_full)
        return {"model": self.name, "n_random_trials": n_trials, "seed": seed, "search_space": self.search_space,
                "best_trial": best, "best_hp": dict(best_full), "default_val_loss": trials[0]["val_loss"],
                "val_metric": trials[best]["val_metric"], "trials": trials}

    # ---- save / load --------------------------------------------------------------------------------------------
    def config(self) -> dict:
        import torch

        return {"control": self.name, "kind": self.kind, "hp": self.hp, "seed": self.seed, "L": self.L, "H": self.H,
                "C": self.C, "width": self.width, "upstream": self.upstream, "train_log": self.train_log,
                "torch": torch.__version__, "native_levels": list(self.native_levels), **self._extra_config()}

    def save(self, directory) -> Path:
        """``weights.pt`` (a plain state_dict: load with weights_only=True) + ``config.json``. Weights belong under
        ``data/tmp/`` (git-ignored) or Kaggle outputs, never in git."""
        if not self.fitted:
            raise RuntimeError("fit (or load) before save")
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.torch.save({k: v.detach().cpu() for k, v in self._module().state_dict().items()}, d / "weights.pt")
        (d / "config.json").write_text(json.dumps(self.config(), indent=1, default=str), encoding="utf-8")
        return d

    def load(self, directory) -> None:
        d = Path(directory)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        if cfg["control"] != self.name:
            raise ValueError(f"{d} holds a {cfg['control']} checkpoint, not {self.name}")
        self.hp = {**self.defaults, **cfg["hp"]}
        self.seed, self.L, self.H, self.C, self.width = cfg["seed"], cfg["L"], cfg["H"], cfg["C"], cfg["width"]
        self.train_log = cfg.get("train_log")
        self._load_extra(cfg)
        self._build()
        sd = self.torch.load(d / "weights.pt", map_location=self.device, weights_only=True)
        self._module().load_state_dict(sd)
        self._module().eval()
        self.fitted = True

    def _load_extra(self, cfg: dict) -> None:
        pass

    def describe(self) -> dict:
        return {**super().describe(), "kind": self.kind, "upstream": self.upstream, "hp": self.hp,
                "width": self.width, "L": self.L, "H": self.H, "C": self.C, "point_only": self.point_only}

    # ---- shared predict plumbing ----------------------------------------------------------------------------
    def _require_fit(self) -> None:
        if not self.fitted:
            raise RuntimeError(f"{self.name} is not trained: fit() or checkpoint=... first")

    def _panel(self, contexts, covariates) -> np.ndarray:
        """contexts (N, L) [+ covariates (N, Cc, L)] -> (N, L, C) with the target in channel 0."""
        x = np.asarray(contexts, float)
        if x.ndim != 2:
            raise ValueError(f"contexts must be (N, L), got {x.shape}")
        if np.isinf(x).any():
            raise ValueError("contexts must be finite or NaN; +-inf is not a missing marker")
        cov = check_covariates(self, x, covariates)
        n_cov = 0 if cov is None else cov.shape[1]
        if 1 + n_cov != self.C:
            raise ValueError(f"{self.name} was trained with C={self.C} channels (1 target + {self.C - 1} covariates) "
                             f"but the call has {1 + n_cov}")
        if cov is None:
            return x[..., None]
        return np.concatenate([x[..., None], np.transpose(cov, (0, 2, 1))], axis=-1)

    def _stats(self, panel: np.ndarray, loc_scale) -> np.ndarray:
        """(N, C, 2): own statistics of every channel; the target channel's pair is replaced by ``loc_scale``. The
        own statistics go through ``own_loc_scale`` in both cases (same code path, identity test)."""
        st = observed_moments(panel)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tgt = self.own_loc_scale(panel[:, :, 0]) if loc_scale is None else np.asarray(loc_scale, float)
        if tgt.shape != (len(panel), 2):
            raise ValueError("loc_scale must have one (loc, scale) row per window")
        st[:, 0, :] = tgt
        return st

    def _bs(self, batch_size) -> int:
        return int(batch_size or self.hp.get("predict_batch_size", 64))

    def _hp_check_width(self, length: int, H: int) -> None:
        if self.H is not None and H != self.H:
            raise ValueError(f"{self.name} was trained for H={self.H}, got H={H}")
        if length != self.L:
            raise ValueError(f"{self.name} was trained with L={self.L} context steps, got {length}")


def quantiles_from_samples(samples: np.ndarray, taus) -> np.ndarray:
    """(n, S, T) -> (n, T, K); linear-interpolated sample quantiles. S bounds the resolvable tail: 1/(S+1)."""
    t = [float(x) for x in taus]
    if not all(0.0 < x < 1.0 for x in t):
        raise ValueError(f"taus must lie in (0, 1), got {t}")
    q = np.quantile(samples, t, axis=1)  # (K, n, T)
    return np.moveaxis(q, 0, -1).astype(np.float32)


class ImputerControl(TrainedControl):
    """Two-sided imputer used on two tracks: ``predict_quantiles`` (causal: last H steps NaN) and
    ``impute_quantiles`` (retrospective)."""

    kind = "imputer"
    supports_retrospective = True
    sample_based = False  # True: quantiles from ``n_samples`` samples

    def _sample_z(self, z: np.ndarray) -> np.ndarray:
        """z (n, W, C) float32, NaN = not recorded (normalised window) -> samples (n, S, W, C) float32 in z-space.
        S = 1 for deterministic imputers. Must give recorded points back unchanged."""
        raise NotImplementedError

    def _check_taus(self, taus) -> None:
        if self.point_only and [round(float(t), 6) for t in taus] != [0.5]:
            raise NotImplementedError(f"{self.name} is a deterministic imputer: only taus == [0.5] is available")

    def _run(self, panel: np.ndarray, stats: np.ndarray, steps: slice, bs: int) -> np.ndarray:
        """panel (n, W, C) raw with NaN -> samples of the target channel at ``steps`` (n, S, T), data space."""
        self._require_fit()
        if panel.shape[1:] != (self.width, self.C):
            raise ValueError(f"{self.name} expects windows of shape (N, {self.width}, {self.C}), got {panel.shape}")
        z = normalise(panel, stats)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(z), bs):
                self._chunk = i  # sample-based models derive their sampling seed from it (windows get different noise)
                s = self._sample_z(z[i : i + bs])[:, :, steps, 0]  # target channel only
                out.append(s * stats[i : i + bs, None, None, 0, 1] + stats[i : i + bs, None, None, 0, 0])
        return np.concatenate(out, 0)

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None, covariates=None):
        """CAUSAL track: window of L + H steps whose last H are NaN; the H imputed steps are the forecast. Statistics
        come from the context only (the tail is NaN), covariates are past-only (their tail is NaN as well)."""
        self._require_fit()
        self._check_taus(taus)
        if self.H is None:
            raise ValueError(f"{self.name} was fitted without H: it has only the retrospective track")
        panel = self._panel(contexts, covariates)
        self._hp_check_width(panel.shape[1], H)
        stats = self._stats(panel, loc_scale)
        window = np.concatenate([panel, np.full((len(panel), H, panel.shape[2]), np.nan)], axis=1)
        samples = self._run(window, stats, slice(self.L, self.L + H), self._bs(batch_size))
        return self._finish(samples, taus)

    def impute_quantiles(self, windows, taus, batch_size=None) -> np.ndarray:
        """RETROSPECTIVE track: (N, W) or (N, W, C) windows with NaN anywhere -> (N, W, K) for the target channel.
        Recorded points are returned unchanged (all quantiles equal)."""
        self._require_fit()
        self._check_taus(taus)
        w = as3d(windows, "windows")
        stats = observed_moments(w)
        samples = self._run(w, stats, slice(None), self._bs(batch_size))
        return self._finish(samples, taus)

    def _finish(self, samples: np.ndarray, taus) -> np.ndarray:
        if self.point_only:
            return samples[:, 0, :, None].astype(np.float32)
        return quantiles_from_samples(samples, taus)


class QuantileForecasterControl(TrainedControl):
    """Trained forecaster that takes a context with NaN and has a multi-quantile head on ``GRID``."""

    kind = "forecaster"
    supports_retrospective = False

    def _forecast_z(self, z: np.ndarray) -> np.ndarray:
        """z (n, L, C) float32 normalised context with NaN -> (n, H, K) float32 normalised quantiles (any order)."""
        raise NotImplementedError

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None, covariates=None):
        self._require_fit()
        panel = self._panel(contexts, covariates)
        self._hp_check_width(panel.shape[1], H)
        select_levels(np.zeros((1, 1, len(self.native_levels))), self.native_levels, taus)  # refuse levels off the grid
        stats = self._stats(panel, loc_scale)
        z = normalise(panel, stats)
        bs, out = self._bs(batch_size), []
        with self.torch.no_grad():
            for i in range(0, len(z), bs):
                out.append(self._forecast_z(z[i : i + bs]))
        q = np.concatenate(out, 0)
        q = np.sort(q, axis=-1)  # no quantile crossing (monotone rearrangement)
        q = q * stats[:, None, None, 0, 1] + stats[:, None, None, 0, 0]
        return select_levels(q, self.native_levels, taus).astype(np.float32)
