"""BRITS (Cao et al., NeurIPS 2018, arXiv 1805.10572) via PyPOTS 2.1 (BSD-3-Clause).

Missing path [verified in code]: ``pypots/imputation/brits/data.py`` builds, from ``X`` with NaN, the forward and the
backward (flipped) copies, the missing mask and the time-gap matrix ``delta`` (``_parse_delta_torch``);
``pypots/nn/modules/brits/backbone.py:BackboneRITS`` decays the hidden state and the input by ``delta``
(``TemporalDecay``), regresses the next value from the history (``hist_reg``) and from the other features
(``feat_reg``), combines both, and trains on the reconstruction of the **observed** values (3 terms, MAE) plus the
forward/backward consistency loss (``backbone.py`` lines 105-135, ``core.py`` loss = consistency + reconstruction).
No truth is needed. Nothing is changed. Deterministic: point imputations only (taus == [0.5]).

Hyper-parameters. ``rnn_hidden_size`` 64 is the value in the original BRITS repository [to verify: from memory,
caiyongjiang/BRITS ``RNN_HID_SIZE = 64``]; Adam 1e-3; epochs and patience are our budget. The window length is
unrolled in Python (one LSTMCell step per time step): L + H = 536 steps makes this the slowest PyPOTS model per epoch.
"""

from __future__ import annotations

from ._pypots import PyPOTSImputer


class BRITS(PyPOTSImputer):
    name = "brits"
    point_only = True
    pypots_class = "BRITS"
    missing_path = ("NaN -> 0 + mask + time-gap delta; trained on reconstruction of observed values + forward/backward "
                    "consistency (pypots/nn/modules/brits/backbone.py)")
    upstream = {"name": "PyPOTS", "url": "https://github.com/WenjieDu/PyPOTS", "version": "2.1",
                "clone_commit": "4d09d6c2990b2fe2a846dfd033daa095ce9a62ca", "licence": "BSD-3-Clause",
                "venue": "NeurIPS 2018 (BRITS); library: PyPOTS 2.1"}
    defaults = {"rnn_hidden_size": 64, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 32, "epochs": 100,
                "patience": 10, "val_mask_rate": 0.2, "predict_batch_size": 64}
    search_space = {"rnn_hidden_size": ("choice", [32, 64, 128, 256]), "lr": ("loguniform", 1e-4, 3e-3),
                    "batch_size": ("choice", [16, 32, 64])}

    def _new_model(self):
        from pypots.imputation import BRITS as _BRITS

        return _BRITS(n_steps=self.width, n_features=self.C, rnn_hidden_size=self.hp["rnn_hidden_size"],
                      optimizer=self._adam(), **self._pypots_common())

    def _sample_z(self, z):
        out = self.pm.predict({"X": z})["imputation"]
        return out[:, None].astype("float32")
