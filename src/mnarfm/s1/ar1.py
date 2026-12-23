"""The D0 process of S1: a stationary AR(1) with a known innovation law (plan.md §2.4 H4c).

    y_t = φ·y_{t−1} + ε_t,   ε_t independent with mean 0 and variance s² = 1 − φ²,

so every series has mean 0 and variance 1 whatever φ is. Three innovation laws:

    gauss   ε = s·Z,                    Z standard normal          primary; T1 and L4 have closed forms
    t3      ε = s·T/√3,                 T Student-t, 3 d.o.f.      heavy tails (variance still s²)
    gpd     ε = s·(G − E G)/sd(G),      G generalised Pareto ξ=0.2  skewed to the right

The reference predictors work on one fixed grid of y values (``Grid``):

    K[i, k] = P(y_t in cell k | y_{t−1} = y_i)      the transition matrix (rows sum to 1)
    g[k]    = P(y_t in cell k)                      the stationary law (sums to 1)

Cells are centred on the grid points and have width ``dy``, chosen as 1/8 of the width of the innovation density's
core, so even the narrowest kernel (φ = 0.98) spans many cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter
from scipy.stats import genpareto, norm
from scipy.stats import t as student_t

LAWS = ("gauss", "t3", "gpd")
GPD_XI = 0.2
_G_MEAN = 1.0 / (1.0 - GPD_XI)  # mean of a generalised Pareto with scale 1
_G_SD = 1.0 / ((1.0 - GPD_XI) * np.sqrt(1.0 - 2.0 * GPD_XI))  # its standard deviation
GRID_RANGE = {"gauss": (-8.0, 8.0), "t3": (-20.0, 20.0), "gpd": (-8.0, 25.0)}


@dataclass(frozen=True)
class Innovation:
    """The innovation law ε with standard deviation ``s``. Densities are written out (fast for big arrays)."""

    law: str
    s: float

    @property
    def scale(self) -> float:
        """Scale of the standard variable: ε = scale · (standard variable − shift)."""
        return {"gauss": self.s, "t3": self.s / np.sqrt(3.0), "gpd": self.s / _G_SD}[self.law]

    @property
    def core(self) -> float:
        """Width of the density's core; sets the grid step."""
        return self.scale

    def _std(self, x):
        """x → the standard variable (Z, T or G)."""
        x = np.asarray(x, float)
        return x / self.scale + (_G_MEAN if self.law == "gpd" else 0.0)

    def pdf(self, x):
        z = self._std(x)
        if self.law == "gauss":
            f = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        elif self.law == "t3":
            f = 6.0 * np.sqrt(3.0) / (np.pi * (3.0 + z * z) ** 2)
        else:  # GPD(ξ, 1) on g ≥ 0
            zz = np.maximum(z, 0.0)
            f = np.where(z >= 0, (1.0 + GPD_XI * zz) ** (-1.0 / GPD_XI - 1.0), 0.0)
        return f / self.scale

    def cdf(self, x):
        z = self._std(x)
        if self.law == "gauss":
            return norm.cdf(z)
        if self.law == "t3":
            return student_t.cdf(z, 3)
        return genpareto.cdf(z, GPD_XI)

    def ppf(self, u):
        u = np.asarray(u, float)
        if self.law == "gauss":
            return self.scale * norm.ppf(u)
        if self.law == "t3":
            return self.scale * student_t.ppf(u, 3)
        return self.scale * (genpareto.ppf(u, GPD_XI) - _G_MEAN)

    def integrated_cdf(self, x):
        """I(x) = ∫_{−∞}^{x} F(u) du = x·F(x) − ∫_{−∞}^{x} u dF(u), in closed form (used for GPD's hat kernel)."""
        z = self._std(x)
        sc = self.scale
        if self.law == "gauss":
            return np.asarray(x, float) * norm.cdf(z) + sc * norm.pdf(z)
        if self.law == "t3":
            partial_mean = -3.0 * np.sqrt(3.0) / (np.pi * (3.0 + z * z))  # ∫_{−∞}^{z} u f_T(u) du
            return np.asarray(x, float) * student_t.cdf(z, 3) - sc * partial_mean
        g = np.maximum(z, 0.0)
        Fg = np.where(z >= 0, 1.0 - (1.0 + GPD_XI * g) ** (-1.0 / GPD_XI), 0.0)
        Mg = np.where(z >= 0, -g * (1.0 + GPD_XI * g) ** (-1.0 / GPD_XI)
                      + (1.0 - (1.0 + GPD_XI * g) ** (1.0 - 1.0 / GPD_XI)) / (1.0 - GPD_XI), 0.0)
        return np.asarray(x, float) * Fg - sc * (Mg - _G_MEAN * Fg)

    def draw(self, rng: np.random.Generator, shape) -> np.ndarray:
        if self.law == "gauss":
            return self.scale * rng.standard_normal(shape)
        if self.law == "t3":
            return self.scale * rng.standard_t(3, shape)
        u = rng.random(shape)
        g = ((1.0 - u) ** (-GPD_XI) - 1.0) / GPD_XI  # inverse-CDF draw of GPD(ξ, 1)
        return self.scale * (g - _G_MEAN)


class AR1:
    """y_t = φ y_{t−1} + ε_t with unit stationary variance."""

    def __init__(self, phi: float, law: str):
        if law not in LAWS:
            raise ValueError(f"innovation law {law!r} not in {LAWS}")
        self.phi, self.law = float(phi), law
        self.s = float(np.sqrt(1.0 - self.phi**2))
        self.innov = Innovation(law, self.s)

    def simulate(self, n_series: int, length: int, rng: np.random.Generator) -> np.ndarray:
        """(n_series, length) stationary paths. A burn-in of 20/(1 − φ) + 200 steps forgets the zero start."""
        burn = int(20.0 / (1.0 - self.phi)) + 200
        e = self.innov.draw(rng, (n_series, burn + length))
        return lfilter([1.0], [1.0, -self.phi], e, axis=1)[:, burn:]

    def __repr__(self):
        return f"AR1(phi={self.phi:g}, law={self.law})"


class Grid:
    """The process on a fixed grid: points ``y``, step ``dy``, transition matrix ``K``, stationary law ``g``.

    Kernel rows: for the smooth laws (gauss, t3) the density at each grid point times dy (very accurate for smooth
    densities). The GPD density jumps at its lower bound, where that rule misplaces mass and makes the grid drift; for
    it each row uses "hat" masses ∫ Λ_k dF (Λ_k the triangle of half-width dy on point k), the second difference of
    the integrated CDF, which keeps every row's mean exactly at φ·y_i."""

    def __init__(self, proc: AR1, max_step: float = 0.05, cells_per_core: int = 8, anchors=None):
        """``anchors``: one or two values (a b = ∞ mask's thresholds) placed exactly on cell edges, so every cell is
        wholly hidden or wholly recorded and no mass is spread across a threshold."""
        lo, hi = GRID_RANGE[proc.law]
        step = min(max_step, proc.innov.core / cells_per_core)
        self.proc = proc
        if not anchors:
            n = int(np.ceil((hi - lo) / step)) + 1
            self.y = np.linspace(lo, hi, n)
        else:
            c = sorted(float(v) for v in anchors)
            if len(c) == 2 and c[1] - c[0] > 1e-12:  # both on edges: dy divides their distance
                step = (c[1] - c[0]) / max(1, int(np.ceil((c[1] - c[0]) / step)))
            k_lo = int(np.ceil((c[0] - lo) / step))
            k_hi = int(np.ceil((hi - c[0]) / step))
            edges = c[0] + step * np.arange(-k_lo, k_hi + 1)
            self.y = 0.5 * (edges[:-1] + edges[1:])
        self.dy = float(self.y[1] - self.y[0])
        self.edges = np.concatenate([self.y - self.dy / 2, [self.y[-1] + self.dy / 2]])
        self.K = self.rows_at(proc.phi * self.y)
        self.g = self._stationary()

    @property
    def n(self) -> int:
        return self.y.size

    def rows_at(self, mu: np.ndarray) -> np.ndarray:
        """Rows P(y_t in cell k | E[y_t | past] = mu): the innovation law shifted to each mu, on the grid."""
        mu = np.asarray(mu, float)
        if self.proc.law == "gpd":
            ext = np.concatenate([[self.y[0] - self.dy], self.y, [self.y[-1] + self.dy]])
            I = self.proc.innov.integrated_cdf(ext[None, :] - mu[:, None])
            P = np.maximum((I[:, 2:] - 2.0 * I[:, 1:-1] + I[:, :-2]) / self.dy, 0.0)
        else:
            P = self.proc.innov.pdf(self.y[None, :] - mu[:, None]) * self.dy
        return P / np.maximum(P.sum(axis=1, keepdims=True), 1e-300)  # mass past the grid ends is put back

    def row_from(self, a: np.ndarray) -> np.ndarray:
        """Rows P(y_t in cell k | y_{t−1} = a) for continuous values a (not only grid points): (len(a), n)."""
        return self.rows_at(self.proc.phi * np.asarray(a, float))

    def cell_average(self, fn, sub: int = 16) -> np.ndarray:
        """Average of fn over each cell (``sub`` midpoints per cell): a step function such as a b = ∞ mask is then
        cut at its true threshold, not at the nearest cell edge."""
        off = ((np.arange(sub) + 0.5) / sub - 0.5) * self.dy
        return fn((self.y[:, None] + off[None, :]).ravel()).reshape(self.n, sub).mean(axis=1)

    def _stationary(self, tol: float = 1e-13, max_iter: int = 20000) -> np.ndarray:
        """Left eigenvector of K (power iteration from the standard normal)."""
        g = norm.pdf(self.y)
        g /= g.sum()
        for _ in range(max_iter):
            new = g @ self.K
            new /= new.sum()
            if np.abs(new - g).max() < tol:
                return new
            g = new
        return g
