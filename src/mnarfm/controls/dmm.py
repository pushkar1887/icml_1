"""DMM (Cai et al., "Causal View of Time Series Imputation: Some Identification Results on Missing Mechanism",
IJCAI 2025 main track, pp. 4779-4787, doi 10.24963/ijcai.2025/532 [verified: ijcai.org/proceedings/2025/532]). Code: DMIRLAB-Group/DMM
(third_party/DMM), commit ``a7ba2f1``; README badge CC BY-NC-SA, no LICENSE file in the repo and none on GitHub (API
``license: null``): research use only, not redistributed, not vendored here.

What DMM is (``models/DMM.py``). A variational model over time: an attention encoder (``DMM_attn``: SAITS-style
diagonally masked self-attention blocks, DMM.py:560-700) outputs a posterior (z_mean, z_std) over a latent
``Z_dim`` = ``z_dim`` state dims + (``Z_dim`` - ``z_dim``) "missing-cause" dims; the decoder is deterministic. The
ELBO's KL terms use learned transition priors (``ZTransitionPrior``: lag-1 nonlinear-ICA-style flow with a
Jacobian by ``torch.func.jacfwd``; ``EpsilonTransitionPrior`` for the missing-cause dims given the observed data).
Two variants, ``DMM_type``: "MAR" (one pass over the window) and "MNAR" (the window is cut into ``tau_num`` chunks,
each conditioned on the previous chunk's imputation: lagged dependence, DMM.py:790-815). The README says "MNAR" is the
lagged-cause case, not self-masking: it is mismatched to our M2a by design (plan.md §8.3).

Missing path [verified in code]: ``Model.forward(inp, mask, training)`` with ``inp`` zero-filled and ``mask`` 1 =
observed (DMM.py:345; ``DMM_attn.impute`` DMM.py:678-736 feeds ``[X, mask]`` to the encoder and keeps observed
values in the output). Training (``exp/exp_imputation.py:98-117``, ``train_mode 0``): ``artificial_missing_rate``
(0.1) of the RECORDED points are hidden as extra targets (fixed positions per window), loss = L1 on those points +
``kld_weight`` x (KL terms), recorded values only. ``train_mode 1`` and the upstream ``vali`` (exp_imputation.py:36-41)
score at ``mask == 0`` against ``batch_x`` = the TRUTH under the control's own mask: we never do that; validation is
L1 on recorded points hidden by the wrapper.

What we wrap, not change. We rewrite the training loop (own loop, upstream formula, no truth), per-window observed-moment
normalisation (the data are z-scored by the wrapper; DMM's CNN backbone renormalises inside, so ``supports_loc_scale``
is False), and sampling: at inference upstream returns ``z = z_mean`` (a point imputation, ``impute_point``). For
quantiles we draw ``n_samples`` (default 50) posterior samples ``z = mu + std * eps`` by calling the upstream forward
with ``training=True`` while the two KL methods are replaced by no-ops (instance attributes, removed after), so no
Jacobian is computed. Note that upstream feeds z_std as a log-variance through a sigmoid, so the sampling std lies in
[1, 1.65] latent units: the sample spread is the model's posterior spread, not a calibrated predictive distribution.
Samples are drawn several per forward by replicating the batch, at most ``sample_forward_rows`` rows per forward; by
default the cap keeps one attention-score tensor (rows x n_heads x W^2 floats) at <= 256 MiB, and 512 rows when W is
small (R026: 512 rows at W = 524 asked for 4.19 GiB and ran out of memory on a T4; on the laptop GPU 32 windows took
4.3 s at 32 rows per forward and 112 s at 96).

Only the ``attn`` backbone is wrapped: the ``cnn`` backbone needs ``enc_in`` >= 2 (``z_dim = feature_dim // 2``,
DMM.py:383), and our main case is a single target channel. Defaults follow the authors' configs for ETTh1 MNAR 0.2
(``DMM_config.py``): backbone attn, d_model 256, d_inner 128, d_k = d_v 128, n_group_inner_layers 2, dropout 0,
kld_weight 1e-3 (the configs use 1e-2 .. 1e-5), lr 1e-3, 8 heads (the config uses 10), batch 64 (the config uses 128).
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np

from ._upstream import git_commit, isolated_repo, repo_dir
from .base import ImputerControl, fit_loop, normalise, observed_moments
from ._pypots import validation_pair

_MODULES: dict = {}


def load_dmm_module(repo_path=None):
    repo = repo_dir("DMM", repo_path, "MNARFM_DMM_REPO")
    if str(repo) not in _MODULES:
        with isolated_repo(repo):
            _MODULES[str(repo)] = importlib.import_module("models.DMM")
    return _MODULES[str(repo)], repo


class DMM(ImputerControl):
    name = "dmm"
    sample_based = True
    supports_loc_scale = False  # the upstream CNN backbone renormalises inside; we keep one policy for both
    missing_path = ("zero-filled input + mask 1=observed; ELBO + L1 on recorded points hidden by the wrapper "
                    "(DMM.py:345, exp/exp_imputation.py:98-117 train_mode 0)")
    upstream = {"name": "DMM", "url": "https://github.com/DMIRLAB-Group/DMM",
                "clone_commit": "a7ba2f1ecd9ae46eab305224b851966a4439ed19",
                "licence": "none in repo (README badge CC BY-NC-SA): research use, not redistributed",
                "venue": "IJCAI 2025, doi 10.24963/ijcai.2025/532"}
    defaults = {"dmm_type": "MAR", "d_model": 256, "d_inner": 128, "n_heads": 8, "d_k": 128, "n_group_inner_layers": 2,
                "dropout": 0.0, "kld_weight": 1e-3, "tau_num": 3, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 64,
                "epochs": 100, "patience": 6, "artificial_missing_rate": 0.1, "resample_artificial": False,
                "val_mask_rate": 0.2, "n_samples": 50, "sample_seed": 0, "predict_batch_size": 32,
                "sample_forward_rows": None}
    search_space = {"d_model": ("choice", [128, 256, 512]), "n_group_inner_layers": ("choice", [1, 2]),
                    "kld_weight": ("choice", [1e-5, 1e-4, 1e-3, 1e-2]), "lr": ("loguniform", 1e-4, 1e-2),
                    "batch_size": ("choice", [32, 64, 128])}

    def _build(self):
        mod, repo = load_dmm_module(self.repo_path)
        hp, C, W = self.hp, self.C, self.width
        if hp["dmm_type"] not in ("MAR", "MNAR"):
            raise ValueError("dmm_type must be 'MAR' or 'MNAR'")
        tau_num = int(hp["tau_num"])
        if hp["dmm_type"] == "MNAR":  # DMM.py:480: seq_len % tau_num == 0
            while W % tau_num:
                tau_num -= 1
        Z = max(2, C)
        cfg = SimpleNamespace(backbone="attn", seq_len=W, tau_num=tau_num, DMM_type=hp["dmm_type"], n_groups=1,
                              n_group_inner_layers=hp["n_group_inner_layers"], input_with_mask=1,
                              param_sharing_strategy="inner_group", MIT=1, gpu=self.device, d_model=hp["d_model"],
                              d_inner=hp["d_inner"], n_heads=hp["n_heads"], d_k=hp["d_k"], d_v=hp["d_k"],
                              dropout=hp["dropout"], enc_in=C, c_out=C, Z_dim=Z, z_dim=(Z + 1) // 2,
                              diagonal_attention_mask=1, kld_weight=hp["kld_weight"])
        self.tau_num_used = tau_num
        self.upstream = {**self.upstream, "commit_in_clone": git_commit(repo)}
        self.net = mod.Model(cfg).float().to(self.device)

    def _module(self):
        return self.net

    def _extra_config(self):
        return {"tau_num_used": getattr(self, "tau_num_used", None)}

    def _t(self, a):
        return self.torch.as_tensor(np.ascontiguousarray(a), dtype=self.torch.float32, device=self.device)

    def _fit(self, tr, va):
        torch, hp = self.torch, self.hp
        rng = np.random.default_rng([self.seed, 13])
        z_tr = normalise(tr, observed_moments(tr))
        z_va = normalise(va, observed_moments(va))
        x_va_in, x_va_ori = validation_pair(z_va, hp["val_mask_rate"], self.seed)
        obs_tr = np.isfinite(z_tr)

        def draw_hide():
            return obs_tr & (rng.random(obs_tr.shape) < hp["artificial_missing_rate"])

        x_tr = self._t(np.nan_to_num(z_tr))
        m_tr = self._t(obs_tr)
        hide_tr = self._t(draw_hide())
        va_x, va_m = self._t(np.nan_to_num(x_va_ori)), self._t(np.isfinite(x_va_in))
        va_h = self._t(np.isfinite(x_va_ori) & ~np.isfinite(x_va_in))
        opt = torch.optim.Adam(self.net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        gen = torch.Generator().manual_seed(self.seed)
        N, state = len(tr), {"hide": hide_tr, "skipped": 0}
        rows = self._train_rows(tr.shape[1])

        def train_epoch(ep):
            if hp["resample_artificial"] and ep > 1:
                state["hide"] = self._t(draw_hide())
            perm = torch.randperm(N, generator=gen).to(self.device)
            losses = []
            for i in range(0, N, hp["batch_size"]):
                idx = perm[i : i + hp["batch_size"]]
                x, m, h = x_tr[idx], m_tr[idx], state["hide"][idx]
                m_in = m - h  # exp_imputation.py:98-99 (train_mode 0)
                if not h.any():
                    continue
                opt.zero_grad()
                total = self._backward(x, m_in, h, rows)
                if total is None:
                    opt.zero_grad()
                    state["skipped"] += 1
                    continue
                opt.step()
                losses.append(total)
            return np.mean(losses) if losses else float("nan")

        def val_epoch():
            tot = cnt = 0.0
            step = min(128, rows)
            for i in range(0, len(va), step):
                sl = slice(i, i + step)
                out = self.net(va_x[sl] * va_m[sl], va_m[sl], False)
                h = va_h[sl] > 0
                tot += (out - va_x[sl]).abs()[h].sum().item()
                cnt += h.sum().item()
            return tot / max(cnt, 1.0)

        # resumable state: the optimiser, the batch order, the artificial-missing draws (rng, current mask, skip count)
        log = fit_loop(self.net, train_epoch, val_epoch, hp["epochs"], hp["patience"],
                       stateful={"optimizer": opt, "batch_order": gen, "hide_rng": rng, "hide_state": state},
                       ckpt=self._epoch_ckpt)
        log["val_metric"] = (f"L1 on recorded points hidden by the wrapper (rate {hp['val_mask_rate']}), z-space, "
                             "point imputation z = z_mean (no KL term)")
        log["skipped_non_finite_steps"] = state["skipped"]
        log["n_params"] = int(sum(p.numel() for p in self.net.parameters()))
        return log

    def _inner(self):
        return self.net.model  # DMM_attn

    def _backward(self, x, m_in, h, rows: int):
        """Backward pass of one training batch (upstream's train_mode-0 loss: L1 on the hidden recorded points + the KL
        terms); returns the batch loss, or None if it is not finite. With ``rows`` < batch the batch runs in micro-batches
        that accumulate the same gradient (R027, D12 at W = 720: one forward of 64 windows needs ~1 GiB per attention-
        score tensor and ran out of memory on a T4): the L1 term is a sum over the batch's hidden points divided by
        their batch total, and upstream's KL terms are element means (DMM.py:431-475), weighted by the micro-batch's
        share of the batch. Only the order of the posterior noise draws differs from one forward of the whole batch."""
        torch = self.torch
        if rows >= len(x):
            out, other = self.net(x * m_in, m_in, True)
            loss = (out - x).abs()[h > 0].mean() + other
            if not torch.isfinite(loss):
                return None
            loss.backward()
            return loss.item()
        n_h, total = (h > 0).sum(), 0.0
        for j in range(0, len(x), rows):
            sl = slice(j, j + rows)
            out, other = self.net(x[sl] * m_in[sl], m_in[sl], True)
            part = (out - x[sl]).abs()[h[sl] > 0].sum() / n_h + other * (len(x[sl]) / len(x))
            if not torch.isfinite(part):
                return None
            part.backward()
            total += part.item()
        return total

    def _train_rows(self, width: int) -> int:
        """Rows per training forward: ``train_forward_rows`` if set, else 2^27 / (n_heads * W^2), i.e. one float32
        attention-score tensor of at most 512 MiB (32 rows at W = 720, 58 at W = 536, >= 64 for W <= 512)."""
        if self.hp.get("train_forward_rows"):
            return int(self.hp["train_forward_rows"])
        return int(max(1, 2 ** 27 // (int(self.hp["n_heads"]) * int(width) ** 2)))

    def _forward_rows(self) -> int:
        """Rows per sampling forward: ``sample_forward_rows`` if set, else min(512, 2^26 / (n_heads * W^2)), i.e. one
        float32 attention-score tensor of at most 256 MiB (512 rows for W <= 128 at 8 heads, 30 rows at W = 524)."""
        if self.hp.get("sample_forward_rows"):
            return int(self.hp["sample_forward_rows"])
        return int(min(512, max(1, 2 ** 26 // (int(self.hp["n_heads"]) * int(self.width) ** 2))))

    def _sample_z(self, z):
        torch, S, B = self.torch, int(self.hp["n_samples"]), len(z)
        x, m = self._t(np.nan_to_num(z)), self._t(np.isfinite(z))
        inner = self._inner()
        devs = [self.device.index or 0] if self.device.type == "cuda" else []
        inner.z_kl_loss = lambda *a, **k: 0.0  # sampling only: skip the ELBO's KL terms (no Jacobians)
        inner.kl_loss = lambda *a, **k: 0.0
        outs = []
        try:
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(int(self.hp["sample_seed"]) + 1000 * int(getattr(self, "_chunk", 0)))
                per = max(1, self._forward_rows() // max(B, 1))  # samples per forward: replicate the batch
                for s0 in range(0, S, per):
                    k = min(per, S - s0)
                    out, _ = self.net((x * m).repeat(k, 1, 1), m.repeat(k, 1, 1), True)
                    outs.append(out.view(k, B, *out.shape[1:]).transpose(0, 1))
        finally:
            del inner.z_kl_loss, inner.kl_loss
        return torch.cat(outs, 1).cpu().numpy().astype(np.float32)  # (B, S, W, C)

    def impute_point(self, windows, batch_size=None) -> np.ndarray:
        """Upstream's own imputation (z = z_mean, deterministic for MAR; MNAR draws the first chunk's seed input
        from the RNG): (N, W) or (N, W, C) -> (N, W) of the target channel. For paper-protocol comparisons."""
        from .base import as3d

        self._require_fit()
        w = as3d(windows, "windows")
        st = observed_moments(w)
        z = normalise(w, st)
        bs, out = self._bs(batch_size), []
        torch = self.torch
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.hp["sample_seed"]))
            for i in range(0, len(z), bs):
                x, m = self._t(np.nan_to_num(z[i : i + bs])), self._t(np.isfinite(z[i : i + bs]))
                out.append(self.net(x * m, m, False)[..., 0].cpu().numpy())
        y = np.concatenate(out, 0)
        return y * st[:, None, 0, 1] + st[:, None, 0, 0]
