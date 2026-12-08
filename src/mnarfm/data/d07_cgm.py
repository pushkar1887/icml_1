"""D7: AZT1D continuous glucose monitoring, 5 min, T1D on automated insulin delivery (Khamesian et al. 2025;
plan.md §9.1 row D7).

Source [verified 2026-12-08]: Mendeley Data, DOI 10.17632/gk9m674wcx.1 (version 1, published 2025-05-27),
https://data.mendeley.com/datasets/gk9m674wcx/1. One file, ``AZT1D 2025.zip`` (776,131,685 bytes, ~0.8 GB, of which
the 25 patient CSVs are ~4.2 MB compressed; the rest is PDF/PNG), downloadable without login through the public API.
Licence **CC BY 4.0** [verified: ``data_licence.short_name`` of the public API record]. The zip sits on a public S3
object that honours HTTP Range [verified], so the builder reads the zip's central directory and the 25 CSVs with
range requests (about 5 MB) and never fetches the 0.8 GB; if a server ignores Range it falls back to the full file.
Layout: ``AZT1D 2025/CGM Records/Subject <n>/Subject <n>.csv`` for n = 1..25, columns ``EventDateTime`` (local
Arizona time, to the second), ``DeviceMode``, ``BolusType``, ``Basal``, ``CorrectionDelivered``,
``TotalBolusInsulinDelivered``, ``FoodDelivered``, ``CarbSize``, ``CGM`` (mg/dL, integers). 25 patients, Dexcom G6 Pro
[per the paper], Tandem t:slim X2 pump, 5 to 7 weeks each.

What the CSVs look like (checked on 6 of 25 patients, 2026-12-08), and what the builder does about it:
* **LO/HI are numeric sentinels.** The CGM column never holds a flag; the sensor's range ends show as heaps at the
  bounds: 94 readings at 40 against 8 at 41 and 5 at 42, and 14 at 400 against at most 4 at any other value above 385.
  Dexcom reports "LOW" below 40 and "HIGH" above 400 mg/dL, so a reading of exactly 40 or 400 is a censored
  observation (the true value is <= 40 or >= 400). These become NaN in the target and are kept as ``censor_runs``.
  Text flags ("LO", "LOW", "HI", "HIGH"), which other exports use, are parsed the same way.
* **Event rows duplicate readings.** Pump events (boluses, basal changes) are rows of the same file that carry the
  CGM value too, often at the same timestamp as a sensor row (up to 9 copies, forward-filled); in a few stretches
  the file holds two interleaved reading series a minute apart with different values (patient 3, 2023-12-11
  16:45-17:19). The README says the column is "CGM/BGM"; a fingerstick cannot be told apart from the sensor.
* **Header variants** (all 25 headers read 2026-12-08). Patient 14's glucose column is ``Readings (CGM / BGM)``
  (columns also in another order); the other 24 say ``CGM``. Patient 8's values are decimals (163.4, 162.4, ...; 6526 of
  8139 rows non-integer, 40 still the floor), which looks like upstream smoothing or conversion, so its readings are
  not the sensor's own integers (kept as given, flagged in meta). The glucose column is found by normalised header
  matching (``GLUCOSE_ALIASES``), and a file with no such column raises an error naming the patient and its header.
* **Timestamps drift.** Patient 1 is exactly :04:00 every 5 min; others carry seconds that wander by +-0.1 min per
  step, and the phase moves after a sensor change.

Grid rule (never averages or interpolates): each patient's grid starts at their first reading, one slot per 5 min.
Readings are visited in time order (stable sort); a reading less than 150 s after the last kept reading is the same
slot (dropped; the first one in the file wins), otherwise it opens slot ``prev + floor((dt + 150 s) / 300 s)``, so a
gap of k missed readings leaves k NaN slots. Steps are counted from the previous kept reading, so a phase change or
clock wander never accumulates. meta records, per patient, how many rows were dropped as the same slot and in how
many of those the dropped value differed from the kept one.

Selection: recording >= 4 days and >= 70% of grid slots with a reading (LO/HI count as readings: the sensor reported).
Entities split by patient, seeded, 70/10/20 (halves round up): ``calibration/S<nn>``, ``val/S<nn>``, ``test/S<nn>``.
**[FLAG] 25 patients gives ~5 test patients**; the entity-cluster bootstrap has 5 clusters there (plan.md §7.3).
"""

from __future__ import annotations

import http.client
import io
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

UA = "mnarfm-d07-builder/0.1 (research data builder)"
RECORD_URL = "https://data.mendeley.com/datasets/gk9m674wcx/1"
FILES_API = "https://data.mendeley.com/public-api/datasets/gk9m674wcx/files?folder_id=root&version=1"
FALLBACK_URL = ("https://data.mendeley.com/public-files/datasets/gk9m674wcx/files/"
                "b02a20be-27c4-4dd0-8bb5-9171c66262fb/file_downloaded")
ZIP_NAME = "AZT1D 2025.zip"
ZIP_SIZE = 776131685
MEMBER = re.compile(r"^AZT1D 2025/CGM Records/Subject (\d+)/Subject \1\.csv$")

STEP_S = 300                 # 5 min
MIN_DAYS = 4
MIN_REPORTED = 0.70
LO_BOUND, HI_BOUND = 40, 400  # Dexcom G6 range, mg/dL
SPLIT_FRACTIONS = (0.7, 0.1, 0.2)
SPLIT_SEED = 2007
BACKOFF_S = 2.0
TRIES = 5
LO_TEXT, HI_TEXT = {"LO", "LOW"}, {"HI", "HIGH"}
# Headers are compared after lower-casing and dropping everything but letters and digits ("Readings (CGM / BGM)" ->
# "readingscgmbgm"); the first alias present in the file wins. Seen in the real files: "CGM" (24 patients) and
# "Readings (CGM / BGM)" (patient 14).
GLUCOSE_ALIASES = ("cgm", "readingscgmbgm", "readingscgm", "cgmmgdl", "sensorglucose", "glucose", "glucosemgdl")
TIME_ALIASES = ("eventdatetime", "datetime", "timestamp", "time")
DEVICE = "Dexcom G6 Pro [to verify: arXiv 2506.14789, Sec. dataset description]"


# ---------------------------------------------------------------- network
def _retry(fn, what):
    """Run ``fn`` with exponential back-off on transient network errors (5xx, 429, resets, timeouts)."""
    for k in range(TRIES):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == TRIES - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            if k == TRIES - 1:
                raise
        time.sleep(BACKOFF_S * 2 ** k)
    raise RuntimeError(f"unreachable: {what}")


def _get(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    return _retry(lambda: urllib.request.urlopen(req, timeout=60), url)


class NoRange(Exception):
    """The server does not answer HTTP Range requests."""


class RangeFile(io.RawIOBase):
    """Read-only seekable view of a remote file through HTTP Range requests (zipfile needs only this)."""

    def __init__(self, url):
        super().__init__()
        self._origin = url
        self._pos = 0
        self._url, self.size = self._resolve()

    def _resolve(self):
        with _get(self._origin, {"Range": "bytes=0-0"}) as r:
            cr = r.headers.get("Content-Range")
            if r.status != 206 or not cr or "/" not in cr:
                raise NoRange(self._origin)
            return r.geturl(), int(cr.rsplit("/", 1)[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=0):
        self._pos = offset if whence == 0 else self._pos + offset if whence == 1 else self.size + offset
        return self._pos

    def _range(self, a, b):
        def one(url):
            with _get(url, {"Range": f"bytes={a}-{b}"}) as r:
                if r.status != 206:
                    raise NoRange(url)
                return r.read()

        try:
            return one(self._url)
        except urllib.error.HTTPError as e:      # a signed redirect target may expire: resolve again once
            if e.code != 403:
                raise
            self._url, _ = self._resolve()
            return one(self._url)

    def readinto(self, buf):
        n = min(len(buf), self.size - self._pos)
        if n <= 0:
            return 0
        data = self._range(self._pos, self._pos + n - 1)
        buf[: len(data)] = data
        self._pos += len(data)
        return len(data)


def _zip_url():
    """Download URL of the zip from the public API record; the verified URL if the API is unreachable."""
    try:
        with _get(FILES_API, {"Accept": "application/vnd.mendeley-public-dataset.1+json"}) as r:
            for f in json.load(r):
                if f.get("filename") == ZIP_NAME:
                    return f["content_details"]["download_url"]
    except Exception:
        pass
    return FALLBACK_URL


def _download(url, dest):
    """Whole-file fallback, streamed to disk through a .part file."""
    tmp = dest.with_name(dest.name + ".part")
    with _get(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def fetch_csvs(raw_dir) -> dict[int, Path]:
    """The patient CSVs as ``{subject number: path}`` in ``raw_dir`` (cached; ``_complete.json`` marks a full set)."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    done = raw_dir / "_complete.json"
    if done.exists():
        return {int(k): raw_dir / v for k, v in json.loads(done.read_text()).items()}
    url = _zip_url()
    try:
        fh = io.BufferedReader(RangeFile(url), buffer_size=1 << 18)
        size = fh.raw.size
    except NoRange:
        local = raw_dir / ZIP_NAME.replace(" ", "_")
        if not local.exists():
            _download(url, local)
        fh, size = open(local, "rb"), local.stat().st_size
    if size != ZIP_SIZE:
        raise ValueError(f"{ZIP_NAME}: {size} bytes, expected {ZIP_SIZE}: wrong file or a new version")
    out = {}
    with fh, zipfile.ZipFile(fh) as z:
        for info in z.infolist():
            m = MEMBER.match(info.filename)
            if m:
                n = int(m.group(1))
                dest = raw_dir / f"Subject_{n}.csv"
                if not dest.exists():
                    dest.write_bytes(z.read(info))
                out[n] = dest
    if not out:
        raise ValueError(f"{ZIP_NAME}: no 'CGM Records/Subject n/Subject n.csv' member found")
    done.write_text(json.dumps({str(n): p.name for n, p in sorted(out.items())}))
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- parsing and grid
def _norm(h) -> str:
    return re.sub(r"[^a-z0-9]", "", str(h).lower())


def find_columns(columns, label="file") -> tuple[str, str]:
    """(time column, glucose column) of a header, by normalised matching against the alias lists."""
    by_norm = {}
    for c in columns:
        by_norm.setdefault(_norm(c), c)
    pick = []
    for kind, aliases in (("time", TIME_ALIASES), ("glucose", GLUCOSE_ALIASES)):
        hit = next((by_norm[a] for a in aliases if a in by_norm), None)
        if hit is None:
            raise ValueError(f"{label}: no {kind} column among the header {list(columns)} "
                             f"(accepted after normalising: {list(aliases)})")
        pick.append(hit)
    return pick[0], pick[1]


def parse_csv(source, label="file") -> dict:
    """One patient file -> time-ordered readings.

    Returns ``t`` (seconds since the first reading), ``value`` (mg/dL, NaN where censored), ``tag`` (0 reading,
    -1 LO, +1 HI), ``start`` (Timestamp of the first reading), ``column`` (the glucose header used) and ``n_rows`` /
    ``n_blank`` (rows in the file / rows without a CGM value, which are not readings). ``label`` names the patient
    in errors."""
    header = pd.read_csv(source, nrows=0, encoding="utf-8-sig" if isinstance(source, (str, Path)) else None).columns
    if hasattr(source, "seek"):
        source.seek(0)
    tcol, gcol = find_columns(header, label)
    df = pd.read_csv(source, usecols=[tcol, gcol], dtype={gcol: str},
                     encoding="utf-8-sig" if isinstance(source, (str, Path)) else None)
    df = df.rename(columns={tcol: "EventDateTime", gcol: "CGM"})
    ts = pd.to_datetime(df["EventDateTime"], format="ISO8601", errors="coerce")
    raw = df["CGM"].str.strip()
    num = pd.to_numeric(raw, errors="coerce")
    up = raw.str.upper()
    lo = up.isin(LO_TEXT) | (num <= LO_BOUND)
    hi = up.isin(HI_TEXT) | (num >= HI_BOUND)
    keep = ts.notna() & (num.notna() | lo | hi)
    tag = np.where(lo, -1, np.where(hi, 1, 0)).astype(np.int8)
    order = np.argsort(ts[keep].to_numpy(), kind="stable")
    t_all = ts[keep].iloc[order]
    if t_all.empty:
        raise ValueError(f"{label}: no CGM readings in the file")
    value = num[keep].to_numpy(np.float64)[order]
    tg = tag[keep.to_numpy()][order]
    value = np.where(tg != 0, np.nan, value)
    n_decimal = int((np.nan_to_num(value) % 1 != 0).sum())
    t = (t_all - t_all.iloc[0]).dt.total_seconds().to_numpy()
    return {"t": t, "value": value, "tag": tg, "start": t_all.iloc[0], "column": gcol, "n_decimal": n_decimal,
            "n_rows": len(df), "n_blank": int((~keep).sum())}


def snap(t, value, tag):
    """Place readings on the 5-min grid (see the module docstring); returns the grid arrays and counts."""
    slot = np.zeros(len(t), np.int64)
    kept = [0]
    dropped = conflicts = 0
    last = t[0]
    for i in range(1, len(t)):
        step = int(np.floor((t[i] - last + STEP_S / 2) / STEP_S))
        if step <= 0:
            dropped += 1
            k = kept[-1]
            same = tag[i] == tag[k] and (tag[i] != 0 or value[i] == value[k])
            conflicts += 0 if same else 1
            continue
        slot[i] = slot[kept[-1]] + step
        kept.append(i)
        last = t[i]
    kept = np.asarray(kept)
    n = int(slot[kept[-1]]) + 1
    y = np.full(n, np.nan)
    tags = np.zeros(n, np.int8)
    reported = np.zeros(n, bool)
    y[slot[kept]] = value[kept]
    tags[slot[kept]] = tag[kept]
    reported[slot[kept]] = True
    return y, tags, reported, dropped, conflicts


def censor_runs(tags) -> list[list]:
    """Maximal runs of consecutive LO (or HI) slots as ``[start, length, "LO"|"HI", bound]``."""
    runs = []
    for code, name, bound in ((-1, "LO", LO_BOUND), (1, "HI", HI_BOUND)):
        d = np.diff(np.concatenate([[0], (tags == code).astype(np.int8), [0]]))
        starts = np.flatnonzero(d == 1)
        for s, e in zip(starts, np.flatnonzero(d == -1)):
            runs.append([int(s), int(e - s), name, bound])
    return sorted(runs)


def _half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def split_ids(ids, fractions=SPLIT_FRACTIONS, seed=SPLIT_SEED) -> dict[str, list]:
    """Seeded patient split; test and val sizes round half up, at least one each when there are >= 3 patients."""
    ids = sorted(ids)
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_test = max(1, _half_up(fractions[2] * len(ids)))
    n_val = max(1, _half_up(fractions[1] * len(ids)))
    pick = lambda a, b: sorted(ids[j] for j in perm[a:b])  # noqa: E731
    return {"calibration": pick(n_test + n_val, len(ids)), "val": pick(n_test, n_test + n_val), "test": pick(0, n_test)}


# ---------------------------------------------------------------- build
def build_from_csvs(csvs: dict[int, object], source: str = RECORD_URL):
    """The whole pipeline on ``{subject number: path or file object}``; ``build`` adds the download."""
    cand, excluded = {}, {}
    for n, src in sorted(csvs.items()):
        pid = f"S{n:02d}"
        p = parse_csv(src, f"Subject {n}")
        y, tags, reported, dropped, conflicts = snap(p["t"], p["value"], p["tag"])
        share, days = float(reported.mean()), len(y) * STEP_S / 86400
        if days < MIN_DAYS:
            excluded[pid] = f"span {days:.2f} d < {MIN_DAYS} d"
        elif share < MIN_REPORTED:
            excluded[pid] = f"reported share {share:.3f} < {MIN_REPORTED}"
        else:
            runs = censor_runs(tags)
            cand[pid] = {"y": y, "runs": runs, "info": {
                "subject": n, "device": DEVICE, "diabetes_type": "T1D (automated insulin delivery, Tandem t:slim X2)",
                "glucose_column": p["column"], "n_decimal_readings": p["n_decimal"],
                "start": str(p["start"]), "end": str(p["start"] + pd.Timedelta(seconds=(len(y) - 1) * STEP_S)),
                "span_days": round(days, 3), "n_slots": int(len(y)), "reported_share": round(share, 5),
                "observed_share": round(float(np.isfinite(y).mean()), 5), "n_rows": p["n_rows"],
                "n_blank_rows": p["n_blank"], "n_same_slot_dropped": dropped, "n_same_slot_conflicts": conflicts,
                "n_lo": int((tags == -1).sum()), "n_hi": int((tags == 1).sum())}}
    if not cand:
        raise ValueError("no patient meets the selection rule")
    split = split_ids(list(cand))
    names, series, patients, runs_by = [], [], {}, {}
    entity_split = {}
    for role in ("calibration", "val", "test"):
        entity_split[role] = []
        for pid in split[role]:
            name = f"{role}/{pid}"
            names.append(name)
            series.append(cand[pid]["y"])
            patients[name] = cand[pid]["info"]
            runs_by[name] = cand[pid]["runs"]
            entity_split[role].append(name)
    total = sum(len(y) for y in series)
    nan = sum(int(np.isnan(y).sum()) for y in series)
    lohi = sum(i["n_lo"] + i["n_hi"] for i in patients.values())
    meta = {
        "name": "d07_cgm", "entities": names, "freq": "5min", "units": "mg/dL", "split_index": {},
        "entity_split": entity_split,
        "split": f"by patient, seed {SPLIT_SEED}, {SPLIT_FRACTIONS[0]:.0%}/{SPLIT_FRACTIONS[1]:.0%}/"
                 f"{SPLIT_FRACTIONS[2]:.0%}, val and test sizes rounded half up",
        "grid": {"interval_min": 5, "anchor": "first reading of each patient (patients[...]['start'])",
                 "rule": "readings in time order; < 150 s after the last kept reading = same slot (first in file "
                         "wins, the rest dropped); else slot = previous + floor((dt + 150 s) / 300 s); "
                         "no averaging, no interpolation; empty slots are NaN"},
        "raw_nan_share": nan / total, "lohi_nan_share": lohi / total,
        "selection": {"rule": f"span >= {MIN_DAYS} days and >= {MIN_REPORTED:.0%} of grid slots with a reading "
                              "(LO/HI count as readings)",
                      "n_candidates": len(csvs), "n_selected": len(names), "excluded": excluded},
        "censoring": {"LO": LO_BOUND, "HI": HI_BOUND, "units": "mg/dL",
                      "coding": "numeric sentinels 40 / 400 in the CGM column (heaps at the bounds); text flags "
                                "LO/LOW/HI/HIGH parsed the same way; set to NaN in the target",
                      "bounds_source": "Dexcom G6 reports 40-400 mg/dL [to verify: Dexcom G6 user guide]; heaps "
                                       "at 40 and 400 [verified on 6 of 25 patients, 2026-12-08]"},
        "censor_runs": runs_by, "censor_runs_format": "[start slot, length in slots, 'LO'|'HI', bound mg/dL]",
        "patients": patients, "single_source": False,
        "source": source + " (AZT1D 2025.zip, DOI 10.17632/gk9m674wcx.1)",
        "licence": "CC BY 4.0 [verified: Mendeley public API record, data_licence.short_name, 2026-12-08]",
    }
    return series, meta


def build(raw_dir):
    return build_from_csvs(fetch_csvs(raw_dir))
