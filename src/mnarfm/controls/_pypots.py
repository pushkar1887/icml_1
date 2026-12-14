"""Shared code for the three PyPOTS imputers (SAITS, BRITS, CSDI). PyPOTS 2.1 (BSD-3-Clause), imported as a library.

The wrapper never touches PyPOTS' training loop: ``fit`` hands it ``{"X": windows}`` (NaN = not recorded) and, for
validation, ``{"X": windows with extra hidden points, "X_ori": windows}`` where the extra points are **recorded**
points hidden by us (``val_mask_rate``), so the validation metric is also computed on recorded values only. The
training masks (SAITS ORT+MIT, CSDI random target, BRITS observed reconstruction) are drawn by PyPOTS from the
global torch/numpy RNG, which ``fit`` seeds.
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager

import numpy as np

from .base import ImputerControl, normalise, observed_moments

_EPOCH = re.compile(r"Epoch (\d+) - training loss \([^)]*\): ([-+0-9.eEna]+), validation ([A-Za-z_ ]+): ([-+0-9.eEna]+)")


@contextmanager
def capture_pypots_log():
    """Collect PyPOTS' per-epoch INFO lines and keep the console quiet."""
    from pypots.utils.logging import logger, logger_creator

    records: list[str] = []

    class _H(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    h = _H(level=logging.INFO)
    old_level, old_stream = logger.level, logger_creator.stream_handler.level
    logger.addHandler(h)
    logger.setLevel(logging.INFO)
    logger_creator.stream_handler.setLevel(logging.WARNING)
    try:
        yield records
    finally:
        logger.removeHandler(h)
        logger.setLevel(old_level)
        logger_creator.stream_handler.setLevel(old_stream)


def parse_epochs(records: list[str]) -> list[dict]:
    out = []
    for r in records:
        m = _EPOCH.search(r)
        if m:
            out.append({"epoch": int(m.group(1)), "train_loss": float(m.group(2)), "val_loss": float(m.group(4))})
    return out


def validation_pair(z: np.ndarray, rate: float, seed: int):
    """Hide ``rate`` of the RECORDED points of normalised windows ``z`` (N, W, C): (X with the extra hidden points,
    X_ori = z). The hidden points are a seeded draw, identical in every trial of a search."""
    rng = np.random.default_rng([int(seed), 11])
    obs = np.isfinite(z)
    hide = obs & (rng.random(z.shape) < rate)
    if not hide.any():
        raise ValueError("validation set has no recorded point to hide: use more or longer windows")
    return np.where(hide, np.nan, z).astype(np.float32), z


class PyPOTSImputer(ImputerControl):
    pypots_class = ""

    def _new_model(self):
        raise NotImplementedError

    def _build(self):
        self.pm = self._new_model()

    def _module(self):
        return self.pm.model

    def _fit_kwargs(self) -> dict:
        return {}

    def _fit(self, tr, va):
        z_tr = normalise(tr, observed_moments(tr))
        z_va = normalise(va, observed_moments(va))
        x_va, x_va_ori = validation_pair(z_va, self.hp["val_mask_rate"], self.seed)
        with capture_pypots_log() as rec:
            self.pm.fit({"X": z_tr}, {"X": x_va, "X_ori": x_va_ori}, **self._fit_kwargs())
        hist = parse_epochs(rec)
        return {"best_val_loss": float(self.pm.best_loss), "best_epoch": int(self.pm.best_epoch),
                "epochs_run": len(hist), "history": hist, "n_params": int(self.pm.num_params),
                "val_metric": f"{self._val_metric_name} on recorded points hidden by the wrapper "
                              f"(rate {self.hp['val_mask_rate']}), z-space"}

    _val_metric_name = "MSE"

    def _pypots_common(self) -> dict:
        return {"batch_size": self.hp["batch_size"], "epochs": self.hp["epochs"], "patience": min(self.hp["patience"], self.hp["epochs"]) or None,
                "device": str(self.device), "saving_path": None, "model_saving_strategy": None, "verbose": True}

    def _adam(self):
        from pypots.optim import Adam

        return Adam(lr=self.hp["lr"], weight_decay=self.hp.get("weight_decay", 0.0))

    def describe(self):
        import pypots

        return {**super().describe(), "pypots": pypots.__version__}

    def _extra_config(self):
        import pypots

        return {"pypots_version": pypots.__version__}
