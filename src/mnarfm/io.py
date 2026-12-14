"""File formats (plan.md §12.4).

Series: ``data/processed/<version>/<dataset>.parquet`` (version = v1, v2, ...; plan.md §0 rule 9), long format (entity:int32, t:int32, value:float32), plus
``<dataset>.json`` metadata. Masks: ``data/masks/<version>/<dataset>/<mask_id>.parquet``, run-length encoded
missing runs (entity, start, length) introduced by the mechanism (raw NaN are not stored; they are
re-derived from the series), plus ``<mask_id>.json`` with mechanism parameters, per-entity oracle mean
and std, and the realised rate. Masks are generated once (scripts/make_masks.py) and only read here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def values_sha256(ys) -> str:
    """Hash of the float32 values in entity order: proves an in-session rebuild equals the committed data.

    Every NaN is hashed as the canonical quiet NaN: parquet stores NaN as null and reads it back canonical, so
    a raw bit-pattern hash of an in-memory build (x86 invalid operations give *negative* NaN) disagreed with its
    own file. Found 2026-12-06 when D1's release copy failed its committed hash (R014 prepare); D9/D11 had only
    canonical NaN, D8/D10/D12 none, so their hashes are unchanged."""
    import hashlib

    h = hashlib.sha256()
    for y in ys:
        a = np.array(y, np.float32)
        a[np.isnan(a)] = np.float32(np.nan)
        h.update(a.tobytes())
    return h.hexdigest()


# The structural part of a dataset's json: what must match for two builds to be the same experiment, beyond the
# values (plan.md §17 Q23). Descriptive keys (licence text, sources, counts of codes) are left out on purpose.
SPEC_KEYS = ("name", "entities", "entity_names", "n_entities", "lengths", "freq", "start", "end", "time_zone", "stamp",
             "units", "split_index", "split", "entity_split", "L", "H", "censoring")


def spec_sha256(meta: dict) -> str:
    """Hash of the SPEC_KEYS present in ``meta`` (canonical JSON): timestamps (start, end, freq, stamp), entities and
    their lengths, splits, units, declared L/H and censoring bounds. The run's horizon itself lives in its config."""
    import hashlib

    spec = {k: meta[k] for k in SPEC_KEYS if k in meta}
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def compare_meta(new: dict, ref: dict) -> dict:
    """V1-vs-V2 comparison of two dataset jsons (the reference may predate ``spec_sha256``)."""
    diff = sorted(k for k in SPEC_KEYS if (k in new or k in ref) and new.get(k) != ref.get(k))
    return {"values_equal": new.get("values_sha256") == ref.get("values_sha256"),
            "spec_equal": spec_sha256(new) == spec_sha256(ref), "spec_keys_differing": diff,
            "reference_values_sha256": ref.get("values_sha256"), "reference_spec_sha256": spec_sha256(ref)}


def save_series(ys: list[np.ndarray], path: str | Path, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [pd.DataFrame({"entity": np.int32(e), "t": np.arange(len(y), dtype=np.int32),
                            "value": np.asarray(y, np.float32)}) for e, y in enumerate(ys)]
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False, compression="zstd")
    meta = {**meta, "n_entities": len(ys), "lengths": [int(len(y)) for y in ys], "values_sha256": values_sha256(ys)}
    meta["spec_sha256"] = spec_sha256(meta)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))


def load_series(path: str | Path) -> list[np.ndarray]:
    df = pd.read_parquet(path)
    return [g.sort_values("t")["value"].to_numpy(np.float64, copy=True) for _, g in df.groupby("entity", sort=True)]


def _runs(missing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(np.concatenate([[0], missing.astype(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    return starts, np.flatnonzero(d == -1) - starts


def file_sha256(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_mask(masks, ys, path: str | Path, meta: dict, offset: int = 0) -> None:
    """``masks``/``ys`` may be the slices ``[offset, offset + len)`` of the full series (a mask span, Tier R):
    run starts are stored on the full grid, so ``load_mask`` needs no span; the oracle statistics and realised
    rates in the json are those of the span the mechanism was calibrated on."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for e, (mk, y) in enumerate(zip(masks, ys)):
        induced = mk.eligible & ~mk.recorded
        s, ln = _runs(induced)
        rows.append(pd.DataFrame({"entity": np.int32(e), "start": (s + offset).astype(np.int32),
                                  "length": ln.astype(np.int32)}))
    pd.concat(rows, ignore_index=True).to_parquet(path, index=False, compression="zstd")
    ok = [np.isfinite(y) for y in ys]
    meta = {
        **meta,
        "params": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in masks[0].params.items()},
        "entity_mean": [float(np.mean(y[o])) for y, o in zip(ys, ok)],
        "entity_std": [float(np.std(y[o])) for y, o in zip(ys, ok)],
        "realised_m": [mk.realised_m for mk in masks],
        "file_sha256": file_sha256(path),  # checks a copy fetched from the masks release
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))


def load_mask(path: str | Path, ys: list[np.ndarray]) -> list[np.ndarray]:
    """Returns ``recorded`` arrays: False at mechanism-induced gaps and at raw NaN."""
    df = pd.read_parquet(path)
    out = [np.isfinite(y) for y in ys]
    for e, s, ln in df[["entity", "start", "length"]].itertuples(index=False):
        out[e][s : s + ln] = False
    return out


def load_mask_meta(path: str | Path) -> dict:
    return json.loads(Path(path).with_suffix(".json").read_text())
