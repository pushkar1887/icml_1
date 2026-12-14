"""Trained controls (plan.md §7.4): SAITS, BRITS, CSDI, GRU-D (PyPOTS), DMM and ChannelTokenFormer (upstream clones).
Imports are lazy: PyPOTS is needed only for saits / brits / csdi / grud, the clones only for dmm / ctf.

Environment (does not touch torch): ``pip install --no-deps pypots==2.1 pygrinder==0.7 tsdb==0.8 benchpots==1
nonlinear_benchmarks==1.0.1 progressbar==2.5 einops`` (PyPOTS' other requirements: numpy, scipy, pandas, h5py,
scikit-learn, matplotlib, tensorboard, transformers are on Kaggle / in the laptop's site-packages; optuna, seaborn
and ai4ts are not imported). DMM and ChannelTokenFormer need ``einops`` and their clones (``scripts/clone_third_party.sh``;
env ``MNARFM_DMM_REPO`` / ``MNARFM_CTF_REPO``)."""

from __future__ import annotations

import importlib

CONTROLS = {
    "saits": ("mnarfm.controls.saits", "SAITS"),  # imputer, point-only
    "brits": ("mnarfm.controls.brits", "BRITS"),  # imputer, point-only
    "csdi": ("mnarfm.controls.csdi", "CSDI"),  # imputer, samples
    "grud": ("mnarfm.controls.grud", "GRUD"),  # forecaster with missing context, quantile head (ours)
    "dmm": ("mnarfm.controls.dmm", "DMM"),  # imputer, samples; kwarg dmm_type "MAR" | "MNAR"
    "ctf": ("mnarfm.controls.ctf", "ChannelTokenFormer"),  # forecaster with missing context, quantile head (ours)
}
IMPUTERS = ("saits", "brits", "csdi", "dmm")
FORECASTERS = ("grud", "ctf")


def get_control(name: str, device: str = "cuda", **kw):
    module, cls = CONTROLS[name]
    return getattr(importlib.import_module(module), cls)(device=device, **kw)


__all__ = ["CONTROLS", "IMPUTERS", "FORECASTERS", "get_control"]
