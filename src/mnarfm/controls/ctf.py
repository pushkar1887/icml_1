"""ChannelTokenFormer (Kim et al., "Towards Robust Real-World Multivariate Time Series Forecasting: A Unified Framework
for Dependency, Asynchrony, and Missingness", ICLR 2026 [verified: iclr.cc/virtual/2026/poster/10007178; arXiv 2506.08660; the clone's README title line]). Code: jinkwan1115/ChannelTokenFormer (third_party/ChannelTokenFormer), commit ``b1c100e``;
no LICENSE file, GitHub API ``license: null``: research use only, not redistributed, not vendored here.

Upstream model wrapped: ``models/ChannelTokenFormer_missing.py`` (the variant with ``missing_flag``). Each channel is cut
into patches (``patch_lens``), embedded linearly with a positional and a channel embedding, one global token per channel
is appended, a channel-wise attention mask lets patches attend to their own channel's patches only and global tokens
attend to the other channels' global tokens (``EncoderLayer.build_attention_mask``), and a per-channel linear head reads
the global token (``PerPeriodProjectionHead``).

Missing path [verified in code]: ``layers/CTF_Embed.py:PatchlenWiseEmbedding_missing.forward`` (lines 183-251)
**drops a patch whose every step is flagged missing** (``missing_flag[0, idx, v] == 0`` for all steps, then
``continue``); partially observed patches keep their values with the missing steps equal to 0 (the upstream test
code zero-fills, ``utils/create_missing.py``). Two upstream limits, both handled here: (1) ``missing_flag[0, ...]``
reads the FIRST sample of the batch only, so a batch must share one patch-drop pattern: the wrapper batches windows
by their pattern ("signature"); (2) the model is not trained with missing data in the upstream scripts (it trains on
complete windows, with random patch dropping ``keep_prob``, and is evaluated with ``create_interval_missing_sw``). We
train it on the masked windows: ``z`` = window / (observed mean, std), NaN -> 0 (= the observed mean), the
all-NaN patches dropped by the upstream code, then the upstream instance norm (``use_norm 1``, over all steps incl. the
filled ones) runs as in the authors' scripts.

OUR MODIFICATION (head and loss only): the head ``PerPeriodProjectionHead`` is the upstream module with output width
``pred_len = H * K`` (K = 9 levels 0.1..0.9), set through ``pred_len`` in the config; the upstream de-normalisation
(``dec_out * stdev + mean``, DMM.py-style repeat over ``pred_len``) is a per-channel affine map applied to every output,
valid for quantiles. The loss is the multi-quantile pinball loss on the recorded target steps of channel 0 only
(upstream: MSE over all steps, ``exp_long_term_forecasting_practical.py:_calculate_CMSE``). Outputs are sorted across
levels at inference. The context is cut to the last ``floor(L / patch_len) * patch_len`` steps (the patch embedding
ignores a remainder, lines 118-120). The ``loc_scale`` hook acts through ``loc`` only (the zero fill sits at ``loc``): a pure rescale of ``scale`` is undone by
the upstream instance norm (equivariance of ``use_norm 1``). Channels 1.. are covariates (the model is channel-dependent through the global
tokens). Defaults = the authors' ETT script (``scripts_practical/ChannelTokenFormer/CTF_ETT1_practical.sh``,
``run.py``): d_model 256, d_ff 256, 2 layers, 8 heads, factor 3, 2 global tokens, dropout 0.1, Adam 1e-4 with the
halving schedule ``lradj type1``, 10 epochs, patience 3, keep_prob 1; patch length 16 (``run.py`` default).
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np

from ._upstream import git_commit, isolated_repo, repo_dir
from .base import GRID, QuantileForecasterControl, fit_loop, normalise, observed_moments, pinball

_MODULES: dict = {}


def load_ctf_module(repo_path=None):
    repo = repo_dir("ChannelTokenFormer", repo_path, "MNARFM_CTF_REPO")
    if str(repo) not in _MODULES:
        with isolated_repo(repo):
            _MODULES[str(repo)] = importlib.import_module("models.ChannelTokenFormer_missing")
    return _MODULES[str(repo)], repo


class ChannelTokenFormer(QuantileForecasterControl):
    name = "ctf"
    missing_path = ("patches whose steps are all missing are dropped; other missing steps are 0 "
                    "(layers/CTF_Embed.py:PatchlenWiseEmbedding_missing); instance norm over the zero-filled window")
    upstream = {"name": "ChannelTokenFormer", "url": "https://github.com/jinkwan1115/ChannelTokenFormer",
                "clone_commit": "b1c100effb9c27cd25de07e91de7f9005d18d5e7",
                "licence": "none in repo (GitHub license: null): research use, not redistributed",
                "venue": "ICLR 2026 (README title line)"}
    defaults = {"patch_len": 16, "d_model": 256, "d_ff": 256, "e_layers": 2, "n_heads": 8, "factor": 3,
                "num_global_tokens": 2, "dropout": 0.1, "keep_prob": 1.0, "use_norm": 1, "lr": 1e-4, "lr_halving": True,
                "weight_decay": 0.0, "batch_size": 32, "epochs": 10, "patience": 3, "clip": 0.0,
                "predict_batch_size": 64}
    search_space = {"patch_len": ("choice", [8, 16, 32]), "d_model": ("choice", [64, 128, 256]),
                    "e_layers": ("choice", [1, 2, 3]), "dropout": ("choice", [0.0, 0.1, 0.2]),
                    "lr": ("loguniform", 1e-4, 2e-3), "num_global_tokens": ("choice", [1, 2]),
                    "keep_prob": ("choice", [1.0, 0.9])}

    def _fix_trial(self, hp):
        hp = dict(hp)
        hp["d_ff"] = hp["d_model"]
        return hp

    def _build(self):
        mod, repo = load_ctf_module(self.repo_path)
        hp, C, K = self.hp, self.C, len(GRID)
        self.Lc = (self.L // hp["patch_len"]) * hp["patch_len"]
        if self.Lc == 0:
            raise ValueError(f"patch_len {hp['patch_len']} > L {self.L}")
        cfg = SimpleNamespace(task_name="long_term_forecast", features="M", seq_len=self.Lc, pred_len=self.H * K,
                              use_norm=hp["use_norm"], patch_lens=[hp["patch_len"]] * C, enc_in=C,
                              num_global_tokens=hp["num_global_tokens"], sampling_periods=[1] * C,
                              d_model=hp["d_model"], d_ff=hp["d_ff"], e_layers=hp["e_layers"], n_heads=hp["n_heads"],
                              factor=hp["factor"], dropout=hp["dropout"], activation="gelu",
                              keep_prob=hp["keep_prob"], batch_size=hp["batch_size"])
        self.upstream = {**self.upstream, "commit_in_clone": git_commit(repo)}
        self.net = mod.Model(cfg).float().to(self.device)
        self.taus = self.torch.tensor(GRID, dtype=self.torch.float32, device=self.device)

    def _module(self):
        return self.net

    def _extra_config(self):
        return {"context_used": getattr(self, "Lc", None)}

    def _t(self, a):
        return self.torch.as_tensor(np.ascontiguousarray(a), dtype=self.torch.float32, device=self.device)

    def _signature(self, rec: np.ndarray) -> list:
        """rec (n, Lc, C) bool recorded -> per window the bytes of its kept-patch pattern (patch kept = any recorded)."""
        pl = self.hp["patch_len"]
        n, Lc, C = rec.shape
        kept = rec.reshape(n, Lc // pl, pl, C).any(axis=2)
        return [k.tobytes() for k in kept]

    def _groups(self, rec: np.ndarray) -> list:
        g: dict = {}
        for i, key in enumerate(self._signature(rec)):
            g.setdefault(key, []).append(i)
        return [np.asarray(v) for v in g.values()]

    def _apply(self, x: np.ndarray, rec: np.ndarray, idx: np.ndarray):
        """One batch with a common patch-drop pattern -> (B, H, K)."""
        flag = self.torch.as_tensor(rec[idx[:1]].astype(np.float32))  # CPU: read element-wise by the upstream code
        out = self.net(self._t(x[idx]), None, None, None, flag)  # (B, H*K, C)
        return out[..., 0].reshape(len(idx), len(GRID), self.H).transpose(1, 2)

    def _split(self, z: np.ndarray):
        z = z[:, -self.Lc :] if z.shape[1] != self.Lc else z
        rec = np.isfinite(z)
        return np.nan_to_num(z).astype(np.float32), rec

    def _forecast_z(self, z):
        x, rec = self._split(z[:, : self.L][:, -self.Lc :])
        out = np.zeros((len(z), self.H, len(GRID)), np.float32)
        for idx in self._groups(rec):
            out[idx] = self._apply(x, rec, idx).cpu().numpy()
        return out

    def _fit(self, tr, va):
        torch, hp, L = self.torch, self.hp, self.L

        def prep(w):
            z = normalise(w, observed_moments(w[:, :L, :]))  # statistics of the context only
            x, rec = self._split(z[:, :L])
            y = z[:, L:, 0]
            return x, rec, self._t(np.nan_to_num(y)), self._t(np.isfinite(y))

        (xtr, rtr, ytr, mtr), (xva, rva, yva, mva) = prep(tr), prep(va)
        gtr, gva = self._groups(rtr), self._groups(rva)
        opt = torch.optim.Adam(self.net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])

        def batches(groups, rng):
            out = []
            for g in groups:
                g = rng.permutation(g) if rng is not None else g
                out += [g[i : i + hp["batch_size"]] for i in range(0, len(g), hp["batch_size"])]
            if rng is not None:
                out = [out[i] for i in rng.permutation(len(out))]
            return out

        def train_epoch(ep):
            rng = np.random.default_rng([self.seed, ep])
            losses = []
            for idx in batches(gtr, rng):
                opt.zero_grad()
                ix = torch.as_tensor(idx, device=self.device)
                loss = pinball(self._apply(xtr, rtr, idx), ytr[ix], mtr[ix], self.taus)
                loss.backward()
                if hp["clip"]:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), hp["clip"])
                opt.step()
                losses.append(loss.item())
            return np.mean(losses)

        def val_epoch():
            tot = cnt = 0.0
            for idx in batches(gva, None):
                ix = torch.as_tensor(idx, device=self.device)
                c = mva[ix].sum().item()
                tot += pinball(self._apply(xva, rva, idx), yva[ix], mva[ix], self.taus).item() * c
                cnt += c
            return tot / max(cnt, 1.0)

        def halve(ep):  # utils/tools.py adjust_learning_rate, lradj type1: lr = base * 0.5 ** (n_finished - 1)
            if hp["lr_halving"]:
                for g in opt.param_groups:
                    g["lr"] = hp["lr"] * 0.5 ** (ep - 1)

        # the batch order is a function of (seed, epoch) and the halving schedule lives in the optimiser's lr
        log = fit_loop(self.net, train_epoch, val_epoch, hp["epochs"], hp["patience"], after_epoch=halve,
                       stateful={"optimizer": opt}, ckpt=self._epoch_ckpt)
        log["val_metric"] = "pinball loss, levels 0.1..0.9, recorded target steps of the validation windows, z-space"
        log["n_params"] = int(sum(p.numel() for p in self.net.parameters()))
        log["n_patch_patterns_train"] = len(gtr)
        return log
