"""M2a masks on D0 and their recording probabilities, exactly as ``mnarfm.masks`` makes them (plan.md §5.2).

Every D0 series is standardised with the process's known mean 0 and sd 1 (``frozen={"stats": ...}``), so ỹ = y and
π(y) = P(recorded | y) is one known function for every series. The intercept is still calibrated on the pooled sample,
as in production. (With each series' own statistics, φ = 0.98 would give every series a different π: such a series
has only about 40 effectively independent points, so its sample sd varies a lot.)

A ``Cell`` is one mask variant: direction (up / down / polar / balanced), strength b (``inf`` = the endpoint), missing
rate m and link (logistic or probit).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import masks

B_SWEEP = (0.0, 0.5, 1.0, 1.5, 3.0, float("inf"))
PROBIT_SCALE = 1.702  # logistic(x) ≈ Φ(x / 1.702): probit slopes b / 1.702 match the logistic ones


@dataclass(frozen=True)
class Cell:
    direction: str  # up, down, polar, balanced
    b: float
    m: float
    link: str = "logistic"

    @property
    def tag(self) -> str:
        b = "inf" if np.isinf(self.b) else f"{self.b:g}"
        return f"M2a-{self.direction}_{self.link}_b{b}_m{int(round(100 * self.m))}"


def _score(y, direction):
    return masks._score(np.asarray(y, float), direction)


def make_mask(ys: np.ndarray, cell: Cell, seed) -> tuple[np.ndarray, dict]:
    """Recorded flags (S, T) and the mask parameters, from the production generator with known statistics."""
    out = masks.m2a_self_masking(list(ys), cell.m, seed, cell.direction, cell.b, cell.link,
                                 frozen={"stats": [(0.0, 1.0)] * len(ys)})
    return np.stack([mk.recorded for mk in out]), dict(out[0].params)


def p_missing(y, cell: Cell, params: dict) -> np.ndarray:
    """P(r = 0 | y) for the cell, with the mask's own calibrated intercept(s) or threshold(s)."""
    y = np.asarray(y, float)
    if np.isinf(cell.b):  # the endpoint: hide what lies beyond the calibrated threshold (ties at the tie prob)
        if cell.direction == "balanced":
            parts = [(y, 0), (-y, 1)]
        else:
            parts = [(_score(y, cell.direction), 0)]
        p = np.zeros_like(y)
        for s, k in parts:
            t, pt = params[f"threshold_{k}"], params[f"p_tie_{k}"]
            p = np.maximum(p, np.where(s > t, 1.0, np.where(s == t, pt, 0.0)))
        return p
    f = masks.LINKS[cell.link]
    if cell.direction == "balanced":
        return np.minimum(1.0, f(params["a1"] + cell.b * y) + f(params["a2"] - cell.b * y))
    return f(params["a"] + cell.b * _score(y, cell.direction))


def thresholds(cell: Cell, params: dict) -> list[float] | None:
    """The values of y where a b = ∞ mask switches (to anchor them on grid cell edges); None for finite b."""
    if not np.isinf(cell.b):
        return None
    t0 = params["threshold_0"]
    if cell.direction == "up":
        return [t0]
    if cell.direction == "down":
        return [-t0]
    if cell.direction == "polar":  # y² − 1 > t0  ⇔  |y| > c
        c = float(np.sqrt(max(t0 + 1.0, 0.0)))
        return [-c, c]
    return [-params["threshold_1"], t0]  # balanced: y > t0 or −y > t1


def p_missing_cells(grid, cell: Cell, params: dict) -> np.ndarray:
    """P(r = 0 | y) averaged over each grid cell (what the grid predictors and the exact values use)."""
    return grid.cell_average(lambda yy: p_missing(yy, cell, params))


def l21_mismatches(ys: np.ndarray, recorded: np.ndarray, cell: Cell, params: dict, seed) -> int:
    """L21: regenerate each series' uniforms and count points where (missing) ≠ (u < P(missing | y))."""
    bad = 0
    stream = f"M2a-{cell.direction}"
    for i, (y, r) in enumerate(zip(ys, recorded)):
        u = masks.rng_for(seed, stream, i).random(y.size)
        bad += int(np.sum((~r) != (u < p_missing(y, cell, params))))
    return bad
