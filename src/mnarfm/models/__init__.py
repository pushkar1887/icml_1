"""TSFM wrappers with one interface (plan.md §8, §5.5). Imports are lazy: each Kaggle environment
installs only its own model family."""

from __future__ import annotations

from .base import Forecaster

REGISTRY = {
    "chronos2": ("mnarfm.models.chronos2", "Chronos2"),
    "chronos-bolt": ("mnarfm.models.chronos2", "ChronosBolt"),
    "chronos3": ("mnarfm.models.chronos3", "Chronos3"),
    "tirex": ("mnarfm.models.tirex", "TiRex"),
    "timesfm2.5": ("mnarfm.models.timesfm", "TimesFM25"),
    "t0": ("mnarfm.models.t0", "T0"),
    "moirai2": ("mnarfm.models.moirai", "Moirai2"),
    "sundial": ("mnarfm.models.sundial", "Sundial"),
    "naive-gaussian": ("mnarfm.models.naive", "NaiveGaussian"),
}


def get_model(name: str, device: str = "cuda", **kwargs) -> Forecaster:
    import importlib

    module, cls = REGISTRY[name]
    return getattr(importlib.import_module(module), cls)(device=device, **kwargs)


__all__ = ["Forecaster", "REGISTRY", "get_model"]
