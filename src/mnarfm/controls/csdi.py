"""CSDI (Tashiro et al., NeurIPS 2021, arXiv 2107.03502) via PyPOTS 2.1 (BSD-3-Clause).

Missing path [verified in code]: ``pypots/imputation/csdi/data.py:DatasetForCSDI`` fills NaN with 0, takes the observed
mask as ``observed_mask`` and, for training, hides a random fraction (``np.random.rand()``) of the **recorded**
points as diffusion targets (``get_rand_mask``, target_strategy "random"); ``indicating_mask`` = recorded and hidden.
``core.py:_CSDI.forward`` conditions the denoiser on ``cond_mask`` (the recorded points that stay visible) and the loss
is the noise-prediction MSE on the targets only (``backbone.py:calc_loss``). Sampling (``backbone.py:forward``) runs
the reverse diffusion ``n_diffusion_steps`` times per sample. Nothing is changed.

Distribution: ``n_samples`` samples per window (default 100, the CSDI paper's nsample), quantiles by linear
interpolation. Sampling is deterministic given ``sample_seed`` (the torch RNG is reset at each predict call) and the
batch size. The resolvable tails are 1 / (n_samples + 1).

Hyper-parameters (authors' defaults [to verify: from memory, CSDI config/base.yaml]): 4 residual layers, 64 channels,
8 heads, time embedding 128, feature embedding 16, diffusion embedding 128, 50 diffusion steps, quad schedule
beta 1e-4..0.5, lr 1e-3, batch 16; epochs and patience are our budget. The training window is L + H wide (attention
over time costs O(W^2)).
"""

from __future__ import annotations

import numpy as np

from ._pypots import PyPOTSImputer


class CSDI(PyPOTSImputer):
    name = "csdi"
    sample_based = True
    pypots_class = "CSDI"
    _val_metric_name = "diffusion noise-prediction loss (calc_loss_valid)"
    missing_path = ("NaN -> 0 + observed mask; random 'target' subset of the recorded points hidden for training, "
                    "noise-prediction loss on the targets (pypots/imputation/csdi/data.py, nn/modules/csdi/backbone.py)")
    upstream = {"name": "PyPOTS", "url": "https://github.com/WenjieDu/PyPOTS", "version": "2.1",
                "clone_commit": "4d09d6c2990b2fe2a846dfd033daa095ce9a62ca", "licence": "BSD-3-Clause",
                "venue": "NeurIPS 2021 (CSDI); library: PyPOTS 2.1"}
    defaults = {"n_layers": 4, "n_heads": 8, "n_channels": 64, "d_time_embedding": 128, "d_feature_embedding": 16,
                "d_diffusion_embedding": 128, "n_diffusion_steps": 50, "schedule": "quad", "beta_start": 1e-4,
                "beta_end": 0.5, "target_strategy": "random", "lr": 1e-3, "weight_decay": 0.0, "batch_size": 16,
                "epochs": 50, "patience": 8, "val_mask_rate": 0.2, "n_samples": 100, "sample_seed": 0,
                "predict_batch_size": 16}
    search_space = {"n_layers": ("choice", [2, 3, 4, 5]), "n_channels": ("choice", [32, 64, 128]),
                    "n_heads": ("choice", [4, 8]), "d_feature_embedding": ("choice", [8, 16, 32]),
                    "n_diffusion_steps": ("choice", [25, 50, 100]), "lr": ("loguniform", 3e-4, 3e-3)}

    def _new_model(self):
        from pypots.imputation import CSDI as _CSDI

        hp = self.hp
        return _CSDI(n_steps=self.width, n_features=self.C, n_layers=hp["n_layers"], n_heads=hp["n_heads"],
                     n_channels=hp["n_channels"], d_time_embedding=hp["d_time_embedding"],
                     d_feature_embedding=hp["d_feature_embedding"], d_diffusion_embedding=hp["d_diffusion_embedding"],
                     n_diffusion_steps=hp["n_diffusion_steps"], target_strategy=hp["target_strategy"],
                     schedule=hp["schedule"], beta_start=hp["beta_start"], beta_end=hp["beta_end"],
                     optimizer=self._adam(), **{k: v for k, v in self._pypots_common().items()})

    def _sample_z(self, z):
        devs = [self.device.index or 0] if self.device.type == "cuda" else []
        with self.torch.random.fork_rng(devices=devs):
            self.torch.manual_seed(int(self.hp["sample_seed"]) + 1000 * int(getattr(self, "_chunk", 0)))
            bs = self.pm.batch_size
            self.pm.batch_size = len(z)
            try:
                out = self.pm.predict({"X": z}, n_sampling_times=int(self.hp["n_samples"]))["imputation"]
            finally:
                self.pm.batch_size = bs
        return np.asarray(out, np.float32)  # (n, S, W, C)
