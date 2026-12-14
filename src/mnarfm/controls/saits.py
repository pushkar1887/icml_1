"""SAITS (Du, Cote, Liu; Expert Systems with Applications 2023, arXiv 2202.08516) via PyPOTS 2.1 (BSD-3-Clause).

Missing path [verified in code]: ``pypots/imputation/saits/data.py:DatasetForSAITS._fetch_data_from_array`` takes ``X``
(NaN = not recorded), draws the MIT mask with ``pygrinder.mcar(X, p=0.2)`` (global RNG), fills NaN with 0 and passes
``(X, missing_mask, X_ori, indicating_mask)``; ``core.py:_SAITS.forward`` trains with ORT (reconstruction of the
observed input, 3 blocks averaged) + MIT (reconstruction of the points hidden by MIT, ``indicating_mask`` = recorded
and hidden by MIT); both losses use recorded values only. Diagonally-masked self-attention (DMSA), two blocks, a
learned combination. Nothing is changed. Deterministic: point imputations only (taus == [0.5]).

Hyper-parameters. Defaults = the PyPOTS README configuration of the SAITS paper (n_layers 2, d_model 256, n_heads 4,
d_k = d_v 64, d_ffn 128, dropout 0.1, Adam 1e-3, MAE training loss, MIT rate 0.2); epochs and patience are our budget.
"""

from __future__ import annotations

from ._pypots import PyPOTSImputer


class SAITS(PyPOTSImputer):
    name = "saits"
    point_only = True
    pypots_class = "SAITS"
    missing_path = ("NaN -> 0 + missing mask; ORT (reconstruct observed) + MIT (mcar 20% of recorded) on recorded values "
                    "only (pypots/imputation/saits/data.py, core.py)")
    upstream = {"name": "PyPOTS", "url": "https://github.com/WenjieDu/PyPOTS", "version": "2.1",
                "clone_commit": "4d09d6c2990b2fe2a846dfd033daa095ce9a62ca", "licence": "BSD-3-Clause",
                "venue": "Expert Systems with Applications 2023 (SAITS); library: PyPOTS 2.1"}
    defaults = {"n_layers": 2, "d_model": 256, "n_heads": 4, "d_ffn": 128, "dropout": 0.1, "attn_dropout": 0.0,
                "lr": 1e-3, "weight_decay": 0.0, "batch_size": 32, "epochs": 100, "patience": 10,
                "val_mask_rate": 0.2, "predict_batch_size": 64}
    search_space = {"n_layers": ("choice", [1, 2, 3, 4]), "d_model": ("choice", [64, 128, 256, 512]),
                    "n_heads": ("choice", [2, 4, 8]), "d_ffn": ("choice", [64, 128, 256, 512]),
                    "dropout": ("choice", [0.0, 0.1, 0.2, 0.3]), "lr": ("loguniform", 1e-4, 3e-3)}

    def _new_model(self):
        from pypots.imputation import SAITS as _SAITS

        hp = self.hp
        d_k = hp["d_model"] // hp["n_heads"]
        return _SAITS(n_steps=self.width, n_features=self.C, n_layers=hp["n_layers"], d_model=d_k * hp["n_heads"],
                      n_heads=hp["n_heads"], d_k=d_k, d_v=d_k, d_ffn=hp["d_ffn"], dropout=hp["dropout"],
                      attn_dropout=hp["attn_dropout"], optimizer=self._adam(), **self._pypots_common())

    def _sample_z(self, z):
        out = self.pm.predict({"X": z})["imputation"]  # recorded points returned unchanged (core.py)
        return out[:, None].astype("float32")
