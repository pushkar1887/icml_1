"""Resampling units for every bootstrap CI (plan.md §7.3; G2b 2026-12-13, §11.2 R17).

The resampling unit is the independent data-generating unit, chosen per dataset:

* ``entity``   patients do not share time: resample entities (D6, D7).
* ``group``    channels of one recording share time, recordings do not: resample recordings (D12: valve1/<k>).
* ``twoway``   sites share calendar time (one storm hits every station): pigeonhole bootstrap (Owen 2007) over
               entities and non-overlapping time blocks of width L + H, weight = n_e x n_t (D1-D4, D11).
* ``mbb``      channels or turbines of one system: moving-block bootstrap (Künsch 1989) over shared time bins of
               width H with blocks of ceil((L + H) / H) bins, all channels of a bin together; stratified by source
               where a dataset mixes time axes (D8: ETTh1 / ETTm1; D10: exchange / stock) (D5, D8, D9, D10).

Before G2b, ``aggregate.py`` resampled entities whenever there were >= 20 of them, so the 21 channels of D9's one
weather station and D12's 136 channels were treated as independent, and D11's sensors and D5's turbines lost
their shared time (CIs too narrow).

Usage: ``cells = Cells(ds, entity, time, names, L, H)``; ``draw = cells.draw(B, rng)``; then
``cells.apply(draw, values)`` returns the B bootstrap sums of ``values`` (one per row). Statistics built from
several sums of the same draw (a ratio, a difference of two arms' means) are paired by construction.
"""

from __future__ import annotations

import numpy as np

ENTITY = {"d06_sepsis", "d07_cgm"}
GROUP = {"d12_skab": lambda name: "/".join(name.split("/")[:2])}
TWOWAY = {"d01_camelsh", "d02_aqs", "d03_coops", "d04_wind", "d11_pemsbay"}
MBB_STRATA = {"d08_ett": lambda name: name.split("/")[0], "d10_finance": lambda name: name.split("/")[0]}
MBB = {"d05_penmanshiel", "d08_ett", "d09_weather", "d10_finance"}
SMALL_UNITS = 50  # below this many independent units the percentile interval under-covers (S1, R020; plan.md §7.3)


# V2 copies of a set keep its resampling rule: Tier R temporal holdouts and the H13 fresh-period replicates (§9.2)
ALIASES = {"d01_camelsh_post": "d01_camelsh", "d02_aqs_holdout": "d02_aqs", "d03_coops_holdout": "d03_coops", "d04_wind_holdout": "d04_wind",
           "d09_weather_2025": "d09_weather", "d10_fx_fresh": "d10_finance", "d11_fresh": "d11_pemsbay"}


def kind_of(ds: str) -> str:
    # subgroup labels ("d08_ett:ETTh1") and dataset views ("d08_ett@ETTm1") keep their dataset's rule
    base = ds.split(":")[0].split("@")[0]
    base = ALIASES.get(base, base)
    if base in ENTITY:
        return "entity"
    if base in GROUP:
        return "group"
    if base in TWOWAY:
        return "twoway"
    if base in MBB:
        return "mbb"
    return "entity"  # D0 and unknown sets: independent series


class Cells:
    """Rows -> resampling cells for one dataset (or subgroup)."""

    def __init__(self, ds: str, entity, time, names=None, L: int = 512, H: int = 24):
        entity = np.asarray(entity).astype(np.int64)
        time = np.asarray(time, dtype=float)
        self.kind = kind_of(ds)
        base = ds.split(":")[0].split("@")[0]
        base = ALIASES.get(base, base)
        name = (lambda e: names[e]) if names is not None else (lambda e: str(e))
        self.k = int(np.ceil((L + H) / max(H, 1)))
        if self.kind == "entity":
            keys = entity
        elif self.kind == "group":
            g = GROUP[base]
            keys = np.array([g(name(e)) for e in entity])
        elif self.kind == "twoway":
            blk = np.floor(time / (L + H)).astype(np.int64)
            ue, ie = np.unique(entity, return_inverse=True)
            ub, ib = np.unique(blk, return_inverse=True)
            self.n_e, self.n_t = ue.size, ub.size
            self.idx = ie * self.n_t + ib
            self.n = self.n_e * self.n_t
            return
        else:  # mbb: bins of width H, stratified by source; bins of a stratum ordered in time
            strat_fn = MBB_STRATA.get(base, lambda s: "")
            strata = np.array([strat_fn(name(e)) for e in entity])
            bins = np.floor(time / max(H, 1)).astype(np.int64)
            keys = np.array([f"{s}\x00{b:012d}" for s, b in zip(strata, bins)])
            uk, self.idx = np.unique(keys, return_inverse=True)  # sorted: stratum, then time
            self.n = uk.size
            st = np.array([k.split("\x00")[0] for k in uk])
            self.strata = [np.flatnonzero(st == s) for s in np.unique(st)]
            return
        uk, self.idx = np.unique(keys, return_inverse=True)
        self.n = uk.size

    @property
    def units(self) -> int:
        """Independent units the rule resamples: clusters (entity, group), moving blocks (mbb: ⌈n_s / k⌉ per stratum),
        or the smaller margin of the pigeonhole design (two-way)."""
        if self.kind == "twoway":
            return int(min(self.n_e, self.n_t))
        if self.kind == "mbb":
            return int(sum(int(np.ceil(p.size / max(min(self.k, p.size), 1))) for p in self.strata))
        return int(self.n)

    @property
    def small_sample_units(self) -> int | None:
        """``units`` when the percentile interval is known to under-cover — fewer than ``SMALL_UNITS`` independent units,
        any rule but the conservative two-way one (S1 R020: 82% coverage with 5 clusters, 91.5% with 15) — else None.
        Pass it to ``ci_p`` (and to TOST) to get the t-corrected interval."""
        return self.units if (self.kind != "twoway" and self.units < SMALL_UNITS) else None

    @property
    def label(self) -> str:
        return {"entity": "entity-cluster", "group": "recording-cluster", "twoway": "entity x time-block",
                "mbb": "moving-block (shared time)"}[self.kind]

    def draw(self, B: int, rng):
        """Multiplicities of the cells for B replicates (shape (B, n), or a pair for two-way)."""
        if self.kind == "twoway":
            ce = np.stack([np.bincount(rng.integers(0, self.n_e, self.n_e), minlength=self.n_e) for _ in range(B)])
            ct = np.stack([np.bincount(rng.integers(0, self.n_t, self.n_t), minlength=self.n_t) for _ in range(B)])
            return ce.astype(float), ct.astype(float)
        if self.kind == "mbb":
            w = np.zeros((B, self.n))
            for pos in self.strata:  # each stratum resampled on its own, then concatenated
                n, k = pos.size, min(self.k, pos.size)
                nb = int(np.ceil(n / k))
                starts = rng.integers(0, n - k + 1, size=(B, nb))
                take = (starts[..., None] + np.arange(k)).reshape(B, -1)[:, :n]
                flat = (np.arange(B)[:, None] * self.n + pos[take]).ravel()
                w += np.bincount(flat, minlength=B * self.n).reshape(B, self.n)
            return w
        return np.stack([np.bincount(rng.integers(0, self.n, self.n), minlength=self.n) for _ in range(B)]).astype(float)

    def replicate(self, draw, b: int) -> np.ndarray:
        """Cell multiplicities of replicate b (length n), for statistics that are not sums."""
        if self.kind == "twoway":
            ce, ct = draw
            return (ce[b][:, None] * ct[b][None, :]).ravel()
        return draw[b]

    def apply(self, draw, values) -> np.ndarray:
        """Bootstrap sums of per-row ``values`` under ``draw``."""
        s = np.bincount(self.idx, weights=np.asarray(values, float), minlength=self.n)
        if self.kind == "twoway":
            ce, ct = draw
            return ((ce @ s.reshape(self.n_e, self.n_t)) * ct).sum(1)
        return draw @ s


def ci_p(est: float, boots, level: float = 0.95, units: int | None = None) -> tuple[float, float, float]:
    """Percentile CI and a two-sided bootstrap p-value for H0: the statistic is 0 (percentile test,
    p = 2 min(P*(T <= 0), P*(T >= 0)) with the +1 correction). NaN replicates are dropped.

    With ``units`` (``Cells.small_sample_units``: few independent units), the t-corrected interval instead:
    est ± t_{G−1} · se · √(G/(G−1)), se = the bootstrap sd, and the matching two-sided t-test p-value. S1 (R020)
    measured it on D0 with a known truth: 94–96% coverage at 5–37 units, where the percentile interval gave 82–94%."""
    boots = np.asarray(boots, float)
    boots = boots[np.isfinite(boots)]
    if boots.size == 0 or not np.isfinite(est):
        return float("nan"), float("nan"), float("nan")
    a = (1 - level) / 2
    if units is not None and units >= 2:
        from scipy.stats import t as student_t

        se = float(np.std(boots)) * np.sqrt(units / (units - 1))
        half = float(student_t.ppf(1 - a, units - 1)) * se
        p = float(2 * student_t.sf(abs(est) / se, units - 1)) if se > 0 else (0.0 if est != 0 else 1.0)
        return float(est - half), float(est + half), p
    lo, hi = np.quantile(boots, [a, 1 - a])
    n = boots.size
    p = 2 * min((1 + np.sum(boots <= 0)) / (n + 1), (1 + np.sum(boots >= 0)) / (n + 1))
    return float(lo), float(hi), float(min(p, 1.0))
