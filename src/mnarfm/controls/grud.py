"""GRU-D (Che et al., Scientific Reports 8:6085, 2018) as a forecaster with a missing context.

Backbone = ``pypots.nn.modules.grud.BackboneGRUD`` (PyPOTS 2.1, BSD-3-Clause; the same GRU-D cell PyPOTS uses for
its imputation and classification models). Missing path [verified in code]: ``backbone.py`` forward, per step:
``gamma_h = exp(-relu(W_h delta + b_h))`` decays the hidden state, ``gamma_x`` (diagonal) decays the last observation
toward the empirical mean (``x_h = gamma_x x_locf + (1 - gamma_x) mean``), a missing input is replaced by ``x_h``,
and the GRU cell reads ``[x_replaced, h, mask]``. ``delta`` = time since the last recorded value
(``pypots/data/utils.py:_parse_delta_torch``: ``delta_t = 1 + (1 - m_{t-1}) delta_{t-1}``), last observation carried
forward (0 before the first record). The empirical mean is 0: windows are z-normalised with their observed moments.

OUR MODIFICATION (forecasting head and loss): the upstream model has a classification head (PyPOTS: reconstruction).
We read the final hidden state with a linear layer to H x K quantiles (K = 9 levels 0.1..0.9) and train with the
multi-quantile pinball loss, **over the recorded target steps only** (a hidden target step contributes nothing). The
target steps' recorded subset is selected by the mask, so a selection mechanism acts on the training targets as on
any estimator trained on recorded data: that is the point of the control. Outputs are sorted across levels at inference.
Gradient-norm clipping 1.0 (a 512-step recurrence). Channels 1.. are past-only covariates (MC mode).
"""

from __future__ import annotations

import numpy as np

from .base import GRID, QuantileForecasterControl, fit_loop, normalise, observed_moments, pinball


def gru_tensors(z: np.ndarray):
    """z (n, L, C) float32 with NaN -> x (0-filled), m, delta, locf as float32 arrays (n, L, C)."""
    m = np.isfinite(z).astype(np.float32)
    x = np.nan_to_num(z, nan=0.0).astype(np.float32)
    n, L, C = z.shape
    delta = np.zeros((n, L, C), np.float32)
    locf = np.zeros((n, L, C), np.float32)
    last = np.zeros((n, C), np.float32)
    for t in range(L):
        if t:
            delta[:, t] = 1.0 + (1.0 - m[:, t - 1]) * delta[:, t - 1]
        last = np.where(m[:, t] > 0, x[:, t], last)
        locf[:, t] = last
    return x, m, delta, locf


class GRUD(QuantileForecasterControl):
    name = "grud"
    missing_path = ("GRU-D cell: input decay toward the empirical mean, hidden-state decay by time since last record, "
                    "mask as input (pypots/nn/modules/grud/backbone.py); multi-quantile pinball head (ours)")
    upstream = {"name": "PyPOTS (GRU-D backbone)", "url": "https://github.com/WenjieDu/PyPOTS", "version": "2.1",
                "clone_commit": "4d09d6c2990b2fe2a846dfd033daa095ce9a62ca", "licence": "BSD-3-Clause",
                "venue": "Scientific Reports 8, 6085 (2018) (GRU-D); library: PyPOTS 2.1"}
    defaults = {"rnn_hidden_size": 64, "dropout": 0.0, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 32,
                "epochs": 100, "patience": 10, "clip": 1.0, "predict_batch_size": 128}
    search_space = {"rnn_hidden_size": ("choice", [32, 64, 128, 256]), "lr": ("loguniform", 1e-4, 3e-3),
                    "dropout": ("choice", [0.0, 0.1, 0.2]), "weight_decay": ("choice", [0.0, 1e-5, 1e-4]),
                    "batch_size": ("choice", [16, 32, 64])}

    def _build(self):
        from pypots.nn.modules.grud import BackboneGRUD

        torch, nn = self.torch, self.torch.nn
        H, K, hid, C, L = self.H, len(GRID), self.hp["rnn_hidden_size"], self.C, self.L

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.backbone = BackboneGRUD(L, C, hid)
                s.drop = nn.Dropout(self.hp["dropout"])
                s.head = nn.Linear(hid, H * K)  # our head: H x K quantiles

            def forward(s, x, m, d, locf):
                emp = torch.zeros(x.shape[2], device=x.device)
                _, h = s.backbone(x, m, d, emp, locf)
                return s.head(s.drop(h)).view(-1, K, H).transpose(1, 2)  # (B, H, K)

        self.net = Net().to(self.device)
        self.taus = torch.tensor(GRID, dtype=torch.float32, device=self.device)

    def _module(self):
        return self.net

    def _t(self, a):
        return self.torch.as_tensor(np.ascontiguousarray(a), dtype=self.torch.float32, device=self.device)

    def _forecast_z(self, z):
        x, m, d, locf = (self._t(a) for a in gru_tensors(z))
        return self.net(x, m, d, locf).cpu().numpy()

    def _fit(self, tr, va):
        torch, hp, L = self.torch, self.hp, self.L

        def prep(w):
            z = normalise(w, observed_moments(w[:, :L, :]))  # statistics of the context only
            ctx = gru_tensors(z[:, :L])
            y = z[:, L:, 0]
            return [self._t(a) for a in ctx] + [self._t(np.nan_to_num(y)), self._t(np.isfinite(y))]

        dtr, dva = prep(tr), prep(va)
        opt = torch.optim.Adam(self.net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        gen = torch.Generator().manual_seed(self.seed)
        N = len(tr)

        def run(data, idx):
            x, m, d, locf, y, ym = (t[idx] for t in data)
            return pinball(self.net(x, m, d, locf), y, ym, self.taus)

        def train_epoch(ep):
            perm = torch.randperm(N, generator=gen).to(self.device)
            losses = []
            for i in range(0, N, hp["batch_size"]):
                opt.zero_grad()
                loss = run(dtr, perm[i : i + hp["batch_size"]])
                loss.backward()
                if hp["clip"]:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), hp["clip"])
                opt.step()
                losses.append(loss.item())
            return np.mean(losses)

        def val_epoch():
            nv, tot, cnt = len(va), 0.0, 0.0
            for i in range(0, nv, 128):
                idx = torch.arange(i, min(i + 128, nv), device=self.device)
                c = dva[5][idx].sum().item()
                tot += run(dva, idx).item() * c
                cnt += c
            return tot / max(cnt, 1.0)

        log = fit_loop(self.net, train_epoch, val_epoch, hp["epochs"], hp["patience"],
                       stateful={"optimizer": opt, "batch_order": gen}, ckpt=self._epoch_ckpt)
        log["val_metric"] = "pinball loss, levels 0.1..0.9, recorded target steps of the validation windows, z-space"
        log["n_params"] = int(sum(p.numel() for p in self.net.parameters()))
        return log
