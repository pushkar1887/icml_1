"""D5: Penmanshiel wind farm (UK), 10-minute nacelle wind speed of the 14 Senvion MM82 turbines (plan.md §9.1, Tier R).

Source [verified 2026-12-08, Zenodo API]: record 5946808 (doi:10.5281/zenodo.5946808, version 0.0.2, published
2022-02-07), CC BY 4.0, released by Cubico Sustainable Investments. Greenbyte (secondary SCADA) exports, one
CSV per turbine and period, inside 12 zips (2016-2021, WT01-10 and WT11-15 each; 3.57 GB in all) plus
``Penmanshiel_WT_static.csv`` (coordinates). A newer record (16807304) extends the data to 2024 and re-issues the
2021 files; this builder uses the record of the plan (to 2021-06-30).

File format [verified on one file per year, 2016-2021, by HTTP Range reads of the first KB]:
  * ``Turbine_Data_Penmanshiel_<NN>_<first day>_-_<end>_<id>.csv``: comment lines ``# ...`` (``# Time zone: UTC``,
    ``# Time interval: ...``), one header line ``# Date and time,Wind speed (m/s),...`` (300 columns, UTF-8, the
    column is index 1 in every year checked), then rows ``YYYY-MM-DD HH:MM:SS,...``. ``NaN`` marks missing or
    erroneous values (Greenbyte header comment). The first row of every yearly file is its interval start
    (00:00:00), so the stamp is read as the START of the 10-minute period [to verify: the provider does not say, a
    third-party loader (scada-schema) labels the period end].
  * ``Status_Penmanshiel_<NN>_...csv``: ``# ...`` comments, then ``Timestamp start,Timestamp end,Duration,Status,
    Code,Message,Comment,Service contract category,IEC category``; ``Status`` is Informational (the operating state
    machine, ~97% of rows), Stop, Warning or Communication.
  * Turbines WT01-WT15 without WT03 (the record: "there is no turbine WT03"; the static file lists 14).
  * ``Wind speed (m/s)`` is the nacelle anemometer (signal 'Wind speed', m/s, range -10..80 in
    ``Penmanshiel_WT_dataSignalMapping.xlsx``). There is no met mast in the record.

Grid: UTC, 10-min, from 00:00 of the day of the first row of any turbine to the last row of any turbine (derived
from the data: 2016-06-02 .. 2021-06-30 23:50 expected [to verify on the runner]). A turbine's NaN include its
pre-commissioning stretch (its first file row comes days to weeks after the grid start); ``first_row_index``
marks it, and ``raw_nan_share`` counts only from each turbine's first row.

Missing = NaN, never filled: a timestamp without a row, an explicit ``NaN`` and a value outside the signal range
of the mapping file (counted in ``value_filter``) are all NaN. Exact zeros are kept (Greenbyte writes an all-zero
row before a turbine's first real reading; the share of zeros is in ``exact_zero_share``).

``status_runs`` (for a later real-MNAR stage): per turbine, the Stop and Communication events of the status files as
[start grid index, length in steps, label] with label ``"<Status>:<Code>"`` (e.g. ``Stop:64`` = "Max. wind speed");
cell k covers [start + 10 min*k, +10 min) and an event covers every cell it touches (an event of seconds covers one
cell). Runs of different codes may overlap. Informational and Warning rows are not stored.
Status timestamps can be ``-`` (seen on the runner, R-D5 build): an end that is ``-``/empty/invalid becomes start +
``Duration`` if that parses, else the event is open and runs to the turbine's last data row; a bad start skips the
row; an end before the start is set to the start. Each case is counted in ``meta["status"]["timestamp_rules"]``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "d05_penmanshiel"
RECORD = 5946808
USER_AGENT = "mnarfm-d05-builder/0.1 (research data builder)"
FILE_URL = "https://zenodo.org/api/records/%d/files/{name}/content" % RECORD
STEP = pd.Timedelta(minutes=10)
WIND_COLUMN = "Wind speed (m/s)"
VALID_RANGE = (-10.0, 80.0)  # MinValue / MaxValue of 'Wind speed' in Penmanshiel_WT_dataSignalMapping.xlsx
STATUS_KEEP = ("Stop", "Communication")
STATUS_HEADER = "Timestamp start"
TS_FORMAT = "%Y-%m-%d %H:%M:%S"
EXPECT_TURBINES = 14
SPLIT_FRACTIONS = (0.7, 0.8)  # calibration | val | test boundaries

# [verified 2026-12-08: Zenodo API files list, size and md5]; chronological, WT01-10 before WT11-15
_SCADA = [
    ("Penmanshiel_SCADA_2016_WT01-10_3107.zip", 128926241, "3819e1b2168b84da195b64e1e9d78b03"),
    ("Penmanshiel_SCADA_2016_WT11-15_3107.zip", 55917173, "92c30453d43a38e985af3e2e305eedd4"),
    ("Penmanshiel_SCADA_2017_WT01-10_3114.zip", 273531678, "c8279e34a5e33d688e2219aa9abab74e"),
    ("Penmanshiel_SCADA_2017_WT11-15_3115.zip", 152896438, "d41874e3d195e88506949492b5758cf6"),
    ("Penmanshiel_SCADA_2018_WT01-10_3113.zip", 365016408, "6389e5c4ea59d6565f6712db43a504ce"),
    ("Penmanshiel_SCADA_2018_WT11-15_3116.zip", 204798983, "7c40dc00df6d6301427213e15170b927"),
    ("Penmanshiel_SCADA_2019_WT01-10_3112.zip", 473518587, "78389603cb4ae20a6a9b878f5a84bc7b"),
    ("Penmanshiel_SCADA_2019_WT11-15_3117.zip", 265354191, "92747a976716c5f35d9ee6462958fd7a"),
    ("Penmanshiel_SCADA_2020_WT01-10_3109.zip", 694483651, "46f679f2e4ab3d69c04b31c8dc625106"),
    ("Penmanshiel_SCADA_2020_WT11-15_3118.zip", 389300869, "c73323f21451c08247dbdb5d1a1434a9"),
    ("Penmanshiel_SCADA_2021_WT01-10_3108.zip", 365788511, "7df6be6e80b967769618f90acdd940d7"),
    ("Penmanshiel_SCADA_2021_WT11-15_3108.zip", 204598508, "7a09fbd5e2344e5f90ad10950dd0382d"),
]
STATIC = ("Penmanshiel_WT_static.csv", 2029, "c4cd4191234c1a67a391fe5d2978256b")
SOURCES = [{"name": n, "size": s, "md5": m, "url": FILE_URL.format(name=n)} for n, s, m in _SCADA]
STATIC_SOURCE = {"name": STATIC[0], "size": STATIC[1], "md5": STATIC[2], "url": FILE_URL.format(name=STATIC[0])}

_MEMBER = re.compile(r"^(Turbine_Data|Status)_Penmanshiel_(\d{2})_")
_DATA_ROW = re.compile(rb"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,")


# ---------------------------------------------------------------- download

def _retry(fn, tries=6, what="request"):
    """Exponential back-off; honours Retry-After on 429/503."""
    for k in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            wait = e.headers.get("Retry-After") if e.headers else None
            time.sleep(float(wait) if wait and wait.isdigit() else min(30 * 2 ** k, 600))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
            time.sleep(min(10 * 2 ** k, 300))
    raise RuntimeError(what)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def _download(src: dict, raw_dir: Path) -> Path:
    """Resumable download of ``src`` to ``raw_dir/<name>`` (through ``.part``); the final name only ever holds a
    file whose size and md5 matched, so an existing file is trusted."""
    dest = raw_dir / src["name"]
    if dest.exists():
        return dest
    part = dest.with_name(dest.name + ".part")
    size, md5 = src.get("size"), src.get("md5")
    for _ in range(50):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have >= size:
            break

        def go(have=have):
            headers = {"User-Agent": USER_AGENT}
            if have:
                headers["Range"] = f"bytes={have}-"
            with urllib.request.urlopen(urllib.request.Request(src["url"], headers=headers), timeout=120) as f:
                resume = bool(have) and getattr(f, "status", None) == 206  # a server that ignores Range sends 200
                with open(part, "ab" if resume else "wb") as o:
                    while chunk := f.read(1 << 20):
                        o.write(chunk)
        _retry(go, what=src["url"])
        if size is None:
            break
    else:
        raise RuntimeError(f"{src['url']}: download did not complete")
    if size is not None and part.stat().st_size != size:
        got = part.stat().st_size
        part.unlink()
        raise RuntimeError(f"{src['name']}: {got} bytes, expected {size}")
    if md5 and _md5(part) != md5:
        part.unlink()
        raise RuntimeError(f"{src['name']}: md5 differs from {md5}")
    part.replace(dest)
    return dest


# ---------------------------------------------------------------- parsing

def _check_utc(zone: str | None, name: str) -> None:
    if zone != "UTC":
        raise ValueError(f"{name}: time zone {zone!r}, the builder assumes UTC (stated in every file checked)")


def _parse_stamps(raw: list[bytes], name: str) -> pd.DatetimeIndex:
    idx = pd.to_datetime([s.decode("ascii") for s in raw], format=TS_FORMAT)
    off = (idx.minute % 10 != 0) | (idx.second != 0)
    if off.any():
        raise ValueError(f"{name}: timestamp {idx[off.argmax()]} is not on the 10-minute grid")
    return idx


def read_scada(f, name: str = "scada") -> tuple[pd.DatetimeIndex, np.ndarray, dict]:
    """Wind speed of one Greenbyte turbine CSV (binary file object): (row timestamps, values, info).

    The header is the ``# Date and time,...`` comment line; the column is looked up by name. Values: ``NaN`` and
    empty cells are NaN, anything that is not a number raises, values outside ``VALID_RANGE`` become NaN."""
    col, zone, stamps, vals = None, None, [], []
    for raw in f:
        if col is None:
            if not raw.startswith(b"#"):
                if raw.strip():
                    raise ValueError(f"{name}: data before the '# Date and time' header line")
                continue
            line = raw[1:].strip().decode("utf-8", "replace")
            if line.startswith("Time zone:"):
                zone = line.split(":", 1)[1].strip()
            elif line.startswith("Date and time"):
                names = next(csv.reader([line]))
                if WIND_COLUMN not in names:
                    raise ValueError(f"{name}: no column {WIND_COLUMN!r}")
                col = names.index(WIND_COLUMN)
            continue
        raw = raw.strip()
        if not raw:
            continue
        if not _DATA_ROW.match(raw):
            raise ValueError(f"{name}: unexpected line {raw[:60]!r}")
        parts = raw.split(b",", col + 1)
        if len(parts) <= col:
            raise ValueError(f"{name}: row with {len(parts)} cells, wind speed is column {col}")
        v = parts[col].strip()
        stamps.append(parts[0])
        vals.append(float(v) if v else np.nan)
    if col is None:
        raise ValueError(f"{name}: no '# Date and time' header line")
    _check_utc(zone, name)
    if not vals:
        raise ValueError(f"{name}: no data rows")
    y = np.array(vals, np.float64)
    bad = np.isfinite(y) & ((y < VALID_RANGE[0]) | (y > VALID_RANGE[1]))
    y[bad] = np.nan
    return _parse_stamps(stamps, name), y, {"rows": len(y), "out_of_range": int(bad.sum())}


STATUS_COUNTERS = ("skipped_bad_start", "end_from_duration", "open_end", "end_before_start")


def _stamp(token) -> pd.Timestamp | None:
    """A status timestamp, or None for '-', empty, NaN/NaT and anything that is not ``YYYY-MM-DD HH:MM:SS``."""
    try:
        t = pd.to_datetime((token or "").strip(), format=TS_FORMAT)
    except (ValueError, TypeError, OverflowError):
        return None
    return None if pd.isna(t) else t  # the literal 'NaT' parses to NaT without an error


def _duration(token) -> pd.Timedelta | None:
    """Greenbyte ``Duration`` as ``H:MM:SS`` (hours may exceed 24, e.g. 725:26:33); None if absent or malformed."""
    m = re.fullmatch(r"\s*(\d+):(\d{2}):(\d{2})\s*", token or "")
    if not m:
        return None
    h, mi, se = (int(x) for x in m.groups())
    return pd.Timedelta(hours=h, minutes=mi, seconds=se)


def read_status(f, name: str = "status") -> tuple[list[tuple], dict]:
    """Events of one Greenbyte status CSV: [(start, end, status, code, message, iec, service)], counts per Status.

    Real files contain ``-`` as a timestamp (first seen in the R-D5 build, 2026-12). Rule for ``Timestamp end``
    that is ``-``, empty or not a timestamp: the end is start + ``Duration`` when Duration parses (``end_from_duration``),
    else the event is OPEN (end None, ``open_end``) and ``build`` runs it to the turbine's last data row. A bad
    ``Timestamp start`` skips the row (``skipped_bad_start``); an end before the start is set to the start
    (``end_before_start``). No status row can crash the parse; all cases are counted in the returned info."""
    zone, lines, header_seen = None, [], False
    for raw in f:
        text = raw.decode("utf-8", "replace")
        if not header_seen:
            if text.startswith("#"):
                s = text[1:].strip()
                if s.startswith("Time zone:"):
                    zone = s.split(":", 1)[1].strip()
                continue
            if not text.strip():
                continue
            if not text.startswith(STATUS_HEADER):
                raise ValueError(f"{name}: expected a '{STATUS_HEADER}' header, found {text[:60]!r}")
            header_seen = True
        lines.append(text)
    if not header_seen:
        raise ValueError(f"{name}: no status header")
    _check_utc(zone, name)
    events, counts = [], {}
    bad = dict.fromkeys(STATUS_COUNTERS, 0)
    for r in csv.DictReader(io.StringIO("".join(lines))):
        st = (r.get("Status") or "").strip()
        counts[st] = counts.get(st, 0) + 1
        if st not in STATUS_KEEP:
            continue
        a = _stamp(r.get("Timestamp start"))
        if a is None:  # no usable start: the event cannot be placed
            bad["skipped_bad_start"] += 1
            continue
        b = _stamp(r.get("Timestamp end"))
        if b is None:
            d = _duration(r.get("Duration"))
            if d is not None:
                b = a + d
                bad["end_from_duration"] += 1
            else:  # still open: build() runs it to the turbine's last data row
                bad["open_end"] += 1
        elif b < a:
            b = a
            bad["end_before_start"] += 1
        events.append((a, b, st, (r.get("Code") or "").strip(), (r.get("Message") or "").strip(),
                       (r.get("IEC category") or "").strip(), (r.get("Service contract category") or "").strip()))
    return events, {"counts": counts, **bad}


def read_static(path) -> dict[int, dict]:
    """Penmanshiel_WT_static.csv (UTF-8 with BOM, trailing empty rows): turbine number -> position and rating."""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            m = re.search(r"(\d+)\s*$", (r.get("Title") or "").strip())
            if not m:
                continue

            def num(key):
                v = (r.get(key) or "").strip()
                return float(v) if v else None
            out[int(m.group(1))] = {"lat": num("Latitude"), "lon": num("Longitude"), "elevation_m": num("Elevation (m)"),
                                    "rated_power_kw": num("Rated power (kW)"), "hub_height_m": num("Hub Height (m)"),
                                    "rotor_diameter_m": num("Rotor Diameter (m)")}
    return out


# ---------------------------------------------------------------- grid placement

def _step_index(ts: pd.DatetimeIndex, start: pd.Timestamp) -> np.ndarray:
    return ((ts.values - np.datetime64(start)) // np.timedelta64(10, "m")).astype(np.int64)


def place(rows: list[tuple[np.ndarray, np.ndarray]], n: int) -> tuple[np.ndarray, dict]:
    """Join the (grid index, value) rows of one turbine's files, in file order, onto a length-``n`` grid.

    Rows that share an index (files that overlap or repeat a stamp): a finite value beats NaN; two different finite
    values keep the earlier file's (counted as a conflict). Indices without a row stay NaN."""
    idx = np.concatenate([r[0] for r in rows])
    val = np.concatenate([r[1] for r in rows])
    y = np.full(n, np.nan)
    present = np.zeros(n, bool)
    present[idx] = True
    fin = np.isfinite(val)
    fi, fv = idx[fin], val[fin]
    conflicts = 0
    if len(fi):
        o = np.argsort(fi, kind="stable")  # stable: ties keep file order
        fi, fv = fi[o], fv[o]
        u, first = np.unique(fi, return_index=True)
        y[u] = fv[first]
        conflicts = int((np.maximum.reduceat(fv, first) != np.minimum.reduceat(fv, first)).sum())
    return y, {"rows": int(len(idx)), "duplicate_rows": int(len(idx) - present.sum()), "conflicts": conflicts,
               "first_row_index": int(idx.min()), "last_row_index": int(idx.max())}


def _runs(events: list[tuple], start: pd.Timestamp, n: int) -> list[list]:
    out = set()
    for a, b, st, code, *_ in events:
        s = (a - start) // STEP
        e = -((start - b) // STEP)  # ceil((b - start) / STEP)
        e = max(e, s + 1)
        s, e = max(s, 0), min(e, n)
        if e > s:
            out.add((int(s), int(e - s), f"{st}:{code}"))
    return [list(r) for r in sorted(out)]


# ---------------------------------------------------------------- build

def build(raw_dir, sources=None, static=None, expect_turbines: int | None = EXPECT_TURBINES, keep_zips: bool = True):
    """(14 float64 series on one 10-min UTC grid, meta). ``sources``/``static`` default to the Zenodo record; they
    are dicts {name, url, size, md5} (the tests pass local files)."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    sources = SOURCES if sources is None else sources
    static_src = STATIC_SOURCE if static is None else static
    static_info = read_static(_download(static_src, raw_dir)) if static_src else {}

    rows: dict[int, list] = {}  # turbine -> [(timestamps, values)] in file order
    events: dict[int, list] = {}
    n_files = {"scada": 0, "status": 0}
    n_out, status_counts, zips = 0, {}, []
    status_bad = dict.fromkeys(STATUS_COUNTERS, 0)
    for src in sources:
        path = _download(src, raw_dir)
        zips.append({"name": src["name"], "size": src.get("size"), "md5": src.get("md5")})
        with zipfile.ZipFile(path) as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                m = _MEMBER.match(Path(info.filename).name)
                if not m:
                    continue
                kind, tno = m.group(1), int(m.group(2))
                label = f"{src['name']}:{info.filename}"
                with zf.open(info) as raw, io.BufferedReader(raw, 1 << 20) as f:
                    if kind == "Turbine_Data":
                        ts, y, inf = read_scada(f, label)
                        rows.setdefault(tno, []).append((ts, y))
                        n_out += inf["out_of_range"]
                        n_files["scada"] += 1
                    else:
                        ev, inf = read_status(f, label)
                        events.setdefault(tno, []).extend(ev)
                        for k, v in inf["counts"].items():
                            status_counts[k] = status_counts.get(k, 0) + v
                        for k in STATUS_COUNTERS:
                            status_bad[k] += inf[k]
                        n_files["status"] += 1
        print(f"[d05] {src['name']}: {len(rows)} turbines, {n_files['scada']} data and {n_files['status']} status files so far", flush=True)
        if not keep_zips:
            path.unlink()
    turbines = sorted(rows)
    if not turbines:
        raise ValueError("no Turbine_Data files found")
    if expect_turbines is not None and len(turbines) != expect_turbines:
        raise ValueError(f"{len(turbines)} turbines with SCADA data {turbines}, expected {expect_turbines}")

    first = min(ts.min() for r in rows.values() for ts, _ in r)
    last = max(ts.max() for r in rows.values() for ts, _ in r)
    start = first.normalize()
    n = int((last - start) // STEP) + 1
    series, per, runs, vocab = [], {}, {}, {}
    for t in turbines:
        y, info = place([(_step_index(ts, start), v) for ts, v in rows[t]], n)
        series.append(y)
        per[t] = info
        stop = start + (per[t]["last_row_index"] + 1) * STEP  # end of the turbine's last data row
        evs = [(a, stop if b is None else b, *rest) for a, b, *rest in events.get(t, [])]
        events[t] = evs
        r = _runs(evs, start, n)
        runs[f"WT{t:02d}"] = r
        for a, b, st, code, msg, iec, svc in events.get(t, []):
            v = vocab.setdefault(f"{st}:{code}", {"message": set(), "iec_category": set(), "service_category": set()})
            v["message"].add(msg), v["iec_category"].add(iec), v["service_category"].add(svc)
    vocab = {k: {a: sorted(b) for a, b in v.items()} for k, v in sorted(vocab.items())}

    entities = [f"WT{t:02d}" for t in turbines]
    own = [np.isnan(y[per[t]["first_row_index"]:]).mean() for t, y in zip(turbines, series)]
    a, b = int(SPLIT_FRACTIONS[0] * n), int(SPLIT_FRACTIONS[1] * n)
    rec = np.concatenate([y[per[t]["first_row_index"]:] for t, y in zip(turbines, series)])
    pos = [static_info.get(t, {}) for t in turbines]
    meta = {
        "name": NAME, "entities": entities, "entity_names": [f"Penmanshiel {t:02d}" for t in turbines],
        "lat": [p.get("lat") for p in pos], "lon": [p.get("lon") for p in pos],
        "elevation_m": [p.get("elevation_m") for p in pos], "hub_height_m": [p.get("hub_height_m") for p in pos],
        "rotor_diameter_m": [p.get("rotor_diameter_m") for p in pos],
        "rated_power_kw": [p.get("rated_power_kw") for p in pos],
        "freq": "10min", "start": str(start), "end": str(start + (n - 1) * STEP), "n_steps": n,
        "time_zone": "UTC",  # stated in the header of every file, checked at build
        "stamp": "10-minute period start [to verify: the provider is silent; the first row of each yearly file is its interval start]",
        "units": "m/s, nacelle anemometer 'Wind speed (m/s)'",
        "split_index": {"calibration": [0, a], "val": [a, b], "test": [b, n]},
        "split_note": "half-open [start, end) grid indices, one chronological 70/10/20 cut of the common grid for all turbines",
        "raw_nan_share": float(np.mean(own)),
        "raw_nan_share_note": "mean over turbines of the NaN share from each turbine's own first file row to the grid end "
                              "(rows absent, explicit NaN and out-of-range values); the stretch before first_row_index "
                              "(turbine not yet in the record) is not missingness",
        "raw_nan_share_full_grid": float(np.mean([np.isnan(y).mean() for y in series])),
        "raw_nan_share_by_entity": [float(x) for x in own],
        "first_row_index": [per[t]["first_row_index"] for t in turbines],
        "last_row_index": [per[t]["last_row_index"] for t in turbines],
        "exact_zero_share": float((rec[np.isfinite(rec)] == 0).mean()),
        "value_filter": {"rule": "values outside the signal range of Penmanshiel_WT_dataSignalMapping.xlsx become NaN",
                         "range": list(VALID_RANGE), "n_set_to_nan": n_out},
        "join": {"rule": "files of one turbine joined on the stamp; a finite value beats NaN, two different finite values "
                         "keep the earlier file's", "rows": [per[t]["rows"] for t in turbines],
                 "duplicate_rows": [per[t]["duplicate_rows"] for t in turbines],
                 "conflicts": [per[t]["conflicts"] for t in turbines]},
        "status": {"kept": list(STATUS_KEEP), "counts_all_events_by_status": dict(sorted(status_counts.items())),
                   "timestamp_rules": {"rule": "end '-'/empty/invalid: start + Duration if it parses, else open: runs to the turbine's last data row; bad start: row skipped; end < start: end = start", **status_bad}, "n_runs": {e: len(r) for e, r in runs.items()},
                   "format": "status_runs[entity] = [[start grid index, length in steps, '<Status>:<Code>'], ...]; "
                             "cell k covers [start + 10 min k, +10 min); overlaps between codes are possible",
                   "vocabulary": vocab},
        "status_runs": runs,
        "n_files": n_files, "files": zips,
        "single_source": True,
        "source": {"record": f"https://zenodo.org/records/{RECORD}", "doi": f"10.5281/zenodo.{RECORD}", "version": "0.0.2",
                   "provider": "Cubico Sustainable Investments Ltd (Greenbyte export)"},
        "licence": "CC BY 4.0 [verified: Zenodo API, record 5946808]",
    }
    return series, meta
