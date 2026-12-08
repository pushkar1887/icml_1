"""D6: ICU heart rate, hourly, 3,000 patients of the PhysioNet/CinC Challenge 2019 (plan.md §9.1, §9.2).

Source [verified 2026-12-08]: https://physionet.org/content/challenge-2019/1.0.0/ (Reyna et al. 2020; DOI
10.13026/v64v-d857). Licence CC BY 4.0 ("Creative Commons Attribution 4.0 International Public License"),
access policy "anyone can access the files", no login [verified, project page].
Files [verified 2026-12-08, directory indexes]: ``training/training_setA/`` (20,336 .psv, ids p000001..p020643
with gaps) and ``training/training_setB/`` (20,000 .psv, p100001..p120000); 255 MB uncompressed in all
(131.4 MB + 123.7 MB). There is **no zip of the training sets** on the open server (the "42 MB" link of the page
points to the retired archive.physionet.org request form, and training_set*.zip is 404): the builder downloads
the 40,336 files one by one (16 threads, retries with back-off, size checked against the directory index) from
the AWS open-data copy ``physionet-open.s3.amazonaws.com`` (the one the project page lists), with
``physionet.org/files`` as fallback (it answers each file with a 302 to the same bucket, takes ~1.4 s a file, and
returned an occasional 502, hence the retries). File names and sizes come from the physionet.org directory
index, else from the S3 listing.

One pipe-separated file per patient, one row per ICU hour. 41 columns: HR, O2Sat, Temp, SBP, MAP, DBP, Resp,
EtCO2 (vitals), 26 laboratory values, Age, Gender (0 female, 1 male), Unit1 (MICU), Unit2 (SICU), HospAdmTime,
ICULOS (hours since ICU admission), SepsisLabel. Missing = the string NaN. SepsisLabel is the Challenge label
shifted 6 h early: 1 from t_sepsis - 6 h on (so ``onset`` below is the first label hour, not t_sepsis).

Target: HR (beats/min), one value per ICU hour, missing = NaN, never filled. A series runs from the patient's
first recorded ICULOS to the last; rows are consecutive hours inside every file seen. Leading hours are **not**
invented: some files start at ICULOS 2 or 3 (p000006, p000011), and meta["first_iculos"] says where.
Hours absent between two rows (none seen) would become NaN.

Selection: patients whose series has >= 54 h (context 48 + horizon 6) and HR observed in >= 80% of its hours;
3,000 drawn with a fixed seed, stratified by training set (A/B) x sepsis ever (SepsisLabel = 1 at least once),
in proportion to the eligible pool (largest-remainder allocation). Pool sizes and the draw are in
meta["selection"].
Entities: ``calibration/<pid>``, ``val/<pid>``, ``test/<pid>`` (pid = file stem), a seeded 70 / 10 / 20 split
**by patient** (plan.md §9.2), so a config selects the test patients with ``entity_prefix: "test/"``.
No common calendar: meta["split_index"] = {} and each series has its own ICU-hour axis. Informative sampling is
the point of the set (plan.md §9.1, M5-like); meta["vital_observed_share"] records how often each other vital
is observed, for later.
"""

from __future__ import annotations

import io as _io
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASES = {  # S3 first: physionet.org/files answers every file with a 302 to the same bucket and is slower
    s: ["https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/training_set%s/" % s,
        "https://physionet.org/files/challenge-2019/1.0.0/training/training_set%s/" % s]
    for s in "AB"
}
S3_LIST = "https://physionet-open.s3.amazonaws.com/?prefix=challenge-2019/1.0.0/training/training_set{s}/&max-keys=1000"
USER_AGENT = "mnarfm-d06-builder/0.1 (research data builder)"
EXPECTED_FILES = {"A": 20336, "B": 20000}  # [verified 2026-12-08, directory indexes]

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
COLS = VITALS + ["Age", "Gender", "Unit1", "Unit2", "ICULOS", "SepsisLabel"]
HEADER_START = "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|EtCO2|"

N_PATIENTS = 3000
MIN_HOURS = 54            # context 48 + horizon 6
MIN_HR_SHARE = (4, 5)     # HR observed in >= 4/5 of the hours (integer test, no float edge)
SELECT_SEED = 2019
SPLIT_SEED = 2020
SPLIT_FRACS = (0.7, 0.1, 0.2)  # calibration / val / test
ROLES = ("calibration", "val", "test")
STRATA = ["A/no_sepsis", "A/sepsis", "B/no_sepsis", "B/sepsis"]

WORKERS = 16
TRIES = 6
TIMEOUT = 60


# --------------------------------------------------------------------------- network

def _sleep(attempt: int) -> None:
    time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random() / 2))


def _get(urls, expect_size=None, check=None) -> bytes:
    """GET the first working URL of ``urls``; retries the whole list with back-off. 404 is final."""
    last = None
    for attempt in range(TRIES):
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                    data = r.read()
                if expect_size is not None and len(data) != expect_size:
                    raise OSError(f"{url}: {len(data)} bytes, directory index says {expect_size}")
                if check is not None and not check(data):
                    raise OSError(f"{url}: unexpected content")
                return data
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise FileNotFoundError(url) from e
                last = e
            except (urllib.error.URLError, OSError, TimeoutError) as e:  # incl. IncompleteRead, resets
                last = e
        _sleep(attempt)
    raise RuntimeError(f"download failed after {TRIES} rounds: {urls[0]}: {last!r}")


_INDEX_ROW = re.compile(r'href="(p\d+\.psv)">[^<]*</a>\s+\S+\s+\S+\s+(\d+)')


def parse_index(html: str) -> list[tuple[str, int]]:
    """(file name, bytes) rows of an Apache-style directory index of physionet.org/files."""
    return [(n, int(b)) for n, b in _INDEX_ROW.findall(html)]


_S3_ROW = re.compile(r"<Key>[^<]*/(p\d+\.psv)</Key>.*?<Size>(\d+)</Size>", re.S)


def parse_s3_listing(xml: str) -> tuple[list[tuple[str, int]], str | None]:
    """(rows, next marker or None) of one page of the S3 ListBucket XML."""
    rows = [(n, int(b)) for n, b in _S3_ROW.findall(xml)]
    truncated = "<IsTruncated>true</IsTruncated>" in xml
    keys = re.findall(r"<Key>([^<]+)</Key>", xml)
    return rows, (keys[-1] if truncated and keys else None)


def _list_set(s: str) -> list[tuple[str, int]]:
    """File names and sizes of training set ``s``: the physionet.org index, else the S3 listing."""
    try:
        rows = parse_index(_get([BASES[s][1]]).decode("utf8", "replace"))
    except Exception as e:  # noqa: BLE001 - any failure falls back to S3
        print(f"d06: index of set {s} failed ({e!r}); using the S3 listing", file=sys.stderr)
        rows, marker = [], ""
        while marker is not None:
            page, marker = parse_s3_listing(
                _get([S3_LIST.format(s=s) + (f"&marker={marker}" if marker else "")]).decode("utf8", "replace"))
            rows += page
    return sorted(set(rows))


def _index(raw_dir: Path) -> dict[str, list[tuple[str, int]]]:
    path = raw_dir / "index.json"
    if path.exists():
        return {s: [(n, b) for n, b in rows] for s, rows in json.loads(path.read_text()).items()}
    idx = {s: _list_set(s) for s in "AB"}
    for s, rows in idx.items():
        if len(rows) != EXPECTED_FILES[s]:
            raise ValueError(f"training set {s}: {len(rows)} files, expected {EXPECTED_FILES[s]}: wrong listing")
    path.write_text(json.dumps(idx))
    return idx


def _fetch_one(job):
    s, name, size, dest = job
    if dest.exists() and dest.stat().st_size == size:
        return
    data = _get([b + name for b in BASES[s]], expect_size=size,
                check=lambda d: d.startswith(HEADER_START.encode()))
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def _ensure_files(raw_dir: Path, idx, workers: int) -> None:
    jobs = []
    for s, rows in idx.items():
        d = raw_dir / f"training_set{s}"
        d.mkdir(parents=True, exist_ok=True)
        jobs += [(s, n, b, d / n) for n, b in rows if not ((d / n).exists() and (d / n).stat().st_size == b)]
    if not jobs:
        return
    print(f"d06: downloading {len(jobs)} files", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(_fetch_one, jobs), 1):
            if i % 2000 == 0:
                print(f"d06: {i}/{len(jobs)}", flush=True)


# --------------------------------------------------------------------------- parsing

def parse_psv(src) -> pd.DataFrame:
    """One patient file (path or text) as float64 columns ``COLS``; the string NaN becomes NaN."""
    if isinstance(src, str) and "\n" in src:
        src = _io.StringIO(src)
    df = pd.read_csv(src, sep="|", usecols=COLS, dtype=np.float64)
    return df


def _num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def summarise(pid: str, set_: str, df: pd.DataFrame) -> dict | None:
    """Per-patient facts and the HR series on the patient's own ICU-hour axis; None for a file without rows."""
    df = df[df["ICULOS"].notna()].drop_duplicates("ICULOS", keep="first")
    if len(df) == 0:
        return None
    il = df["ICULOS"].to_numpy(np.int64)
    first, last = int(il.min()), int(il.max())
    n = last - first + 1
    pos = il - first

    def on_grid(col):
        out = np.full(n, np.nan)
        out[pos] = df[col].to_numpy(np.float64)
        return out

    hr = on_grid("HR")
    label = df["SepsisLabel"].fillna(0).to_numpy() > 0
    onset = int(il[label].min()) if label.any() else None
    unit = "MICU" if (df["Unit1"] == 1).any() else "SICU" if (df["Unit2"] == 1).any() else None
    age = df["Age"].dropna()
    gender = df["Gender"].dropna()
    return {"pid": pid, "set": set_, "hr": hr, "length": n, "first_iculos": first,
            "hr_obs": int(np.isfinite(hr).sum()), "sepsis": bool(label.any()), "onset": onset,
            "age": _num(age.iloc[0]) if len(age) else None,
            "gender": int(gender.iloc[0]) if len(gender) else None, "unit": unit,
            "vital_obs": {v: int(df[v].notna().sum()) for v in VITALS}}


def is_eligible(s: dict) -> bool:
    """Stay >= MIN_HOURS and HR observed in >= 80% of the hours (integer arithmetic)."""
    return s["length"] >= MIN_HOURS and s["hr_obs"] * MIN_HR_SHARE[1] >= s["length"] * MIN_HR_SHARE[0]


def stratum(s: dict) -> str:
    return f"{s['set']}/{'sepsis' if s['sepsis'] else 'no_sepsis'}"


# --------------------------------------------------------------------------- selection and split

def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Proportional allocation of ``total`` over strata by the largest-remainder method (ties: stratum order).
    If the pool is not larger than ``total`` every patient is taken."""
    pool = sum(sizes.values())
    if pool <= total:
        return dict(sizes)
    exact = {k: total * v / pool for k, v in sizes.items()}
    out = {k: int(np.floor(e)) for k, e in exact.items()}
    order = sorted(sizes, key=lambda k: (-(exact[k] - out[k]), list(sizes).index(k)))
    for k in order[: total - sum(out.values())]:
        out[k] += 1
    return out


def select(eligible: list[dict], total: int = N_PATIENTS, seed: int = SELECT_SEED):
    """Seeded stratified draw; returns (chosen sorted by pid, pool sizes, allocation)."""
    groups = {k: sorted((s for s in eligible if stratum(s) == k), key=lambda s: s["pid"]) for k in STRATA}
    sizes = {k: len(v) for k, v in groups.items()}
    alloc = allocate(sizes, total)
    chosen = []
    for i, k in enumerate(STRATA):
        idx = np.random.default_rng([seed, i]).choice(len(groups[k]), alloc[k], replace=False)
        chosen += [groups[k][j] for j in sorted(idx)]
    return sorted(chosen, key=lambda s: s["pid"]), sizes, alloc


def split_patients(pids: list[str], seed: int = SPLIT_SEED, fracs=SPLIT_FRACS) -> dict[str, list[str]]:
    """Seeded 70 / 10 / 20 split of the patient ids; each list sorted."""
    pids = sorted(pids)
    n = len(pids)
    perm = np.random.default_rng(seed).permutation(n)
    n_cal, n_val = int(round(fracs[0] * n)), int(round(fracs[1] * n))
    cuts = [0, n_cal, n_cal + n_val, n]
    return {r: sorted(pids[j] for j in perm[cuts[i]:cuts[i + 1]]) for i, r in enumerate(ROLES)}


# --------------------------------------------------------------------------- build

def build_from_summaries(summaries: list[dict], n_empty: int = 0, n_patients: int = N_PATIENTS):
    """Selection, split and meta from the per-patient summaries of every scanned file (no I/O)."""
    pids = [s["pid"] for s in summaries]
    if len(set(pids)) != len(pids):
        raise ValueError("patient ids repeat across the two training sets")
    eligible = [s for s in summaries if is_eligible(s)]
    chosen, sizes, alloc = select(eligible, n_patients)
    by_pid = {s["pid"]: s for s in chosen}
    split = split_patients(list(by_pid))
    order = [(r, p) for r in ROLES for p in split[r]]
    sel = [by_pid[p] for _, p in order]
    names = [f"{r}/{p}" for r, p in order]

    def share(group):
        hours = sum(s["length"] for s in group)
        return {v: sum(s["vital_obs"][v] for s in group) / hours for v in VITALS} if hours else {}

    total_len = sum(s["length"] for s in sel)
    meta = {
        "name": "d06_sepsis", "entities": names, "pid": [s["pid"] for s in sel], "freq": "1h",
        "units": "beats/min (HR)",
        "grid": "ICU hour since admission (ICULOS), per patient; a series starts at the patient's first recorded hour",
        "split_index": {},
        "entity_split": {r: [f"{r}/{p}" for p in split[r]] for r in ROLES},
        "set": [s["set"] for s in sel], "sepsis_ever": [s["sepsis"] for s in sel],
        "sepsis_onset_hour": [s["onset"] for s in sel], "age": [s["age"] for s in sel],
        "gender": [s["gender"] for s in sel], "unit": [s["unit"] for s in sel],
        "length": [s["length"] for s in sel], "first_iculos": [s["first_iculos"] for s in sel],
        "hr_observed_share": [s["hr_obs"] / s["length"] for s in sel],
        "vital_observed_share": {"selected": share(sel), "all_scanned": share(summaries)},
        "raw_nan_share": sum(s["length"] - s["hr_obs"] for s in sel) / total_len,
        "selection": {
            "rule": (f"stay >= {MIN_HOURS} h and HR observed in >= {MIN_HR_SHARE[0]}/{MIN_HR_SHARE[1]} of the hours; "
                     f"{n_patients} drawn with seed {SELECT_SEED}, stratified by training set x sepsis ever "
                     "(largest-remainder proportional allocation, numpy default_rng([seed, stratum index]))"),
            "seed": SELECT_SEED, "n_target": n_patients, "min_hours": MIN_HOURS,
            "min_hr_share": MIN_HR_SHARE[0] / MIN_HR_SHARE[1],
            "files_scanned": {k: sum(1 for s in summaries if s["set"] == k) for k in "AB"},
            "files_without_rows": n_empty, "pool_total": sum(sizes.values()), "pool": sizes,
            "allocation": alloc, "n_short": sum(1 for s in summaries if s["length"] < MIN_HOURS),
            "n_short_hr": sum(1 for s in summaries if s["length"] >= MIN_HOURS and not is_eligible(s)),
            "split": {"seed": SPLIT_SEED, "fractions": list(SPLIT_FRACS),
                      "n": {r: len(split[r]) for r in ROLES},
                      "sepsis_share": {r: float(np.mean([by_pid[p]["sepsis"] for p in split[r]])) if split[r] else None
                                       for r in ROLES}},
            "note": "SepsisLabel is the Challenge label, shifted 6 h before t_sepsis; sepsis_onset_hour is its first 1"},
        "single_source": False,
        "source": "https://physionet.org/content/challenge-2019/1.0.0/ (training_setA, training_setB)",
        "licence": "CC BY 4.0 [verified 2026-12-08: PhysioNet project page, open access, no login]",
    }
    return [s["hr"] for s in sel], meta


def build(raw_dir, n_patients: int = N_PATIENTS, workers: int = WORKERS):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    idx = _index(raw_dir)
    _ensure_files(raw_dir, idx, workers)
    summaries, n_empty = [], 0
    for s, rows in idx.items():
        for name, _ in rows:
            df = parse_psv(raw_dir / f"training_set{s}" / name)
            out = summarise(name[:-4], s, df)
            if out is None:
                n_empty += 1
            else:
                summaries.append(out)
    return build_from_summaries(summaries, n_empty, n_patients)
