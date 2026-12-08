"""D6 builder (PhysioNet/CinC 2019 sepsis), offline: 12 tiny .psv files in the real format (tests/fixtures/d06).

Fixture patients (set / pid / start ICULOS / hours / note):
  A p000001 1 60 full HR                    A p000002 3 70 HR 85.7%, sepsis label from ICULOS 52, MICU, starts at 3
  A p000003 1 30 short                      A p000004 1 60 HR 70% (ineligible)
  A p000005 1 55 HR exactly 80% (eligible)  A p000006 1 53 one hour short
  B p100001 1 56 sepsis from 40, no unit    B p100002 1 54 exactly 54 h
  B p100003 1 80 file lacks ICULOS 21       B p100004 2 60 age 100
  B p100005 1 64 sepsis from 60, HR gap     B p100006 1 10 short
Eligible: A p000001 p000002 p000005; B p100001 p100002 p100003 p100004 p100005.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from mnarfm import io
from mnarfm.data import d06_sepsis as d

FIX = Path(__file__).parent / "fixtures" / "d06"
ELIGIBLE = {"p000001", "p000002", "p000005", "p100001", "p100002", "p100003", "p100004", "p100005"}


def psv(pid):
    s = "A" if pid.startswith("p0") else "B"
    return FIX / f"training_set{s}" / f"{pid}.psv"


def summary(pid):
    return d.summarise(pid, "A" if pid.startswith("p0") else "B", d.parse_psv(psv(pid)))


@pytest.fixture(scope="module")
def all_summaries():
    return [summary(p.stem) for s in "AB" for p in sorted((FIX / f"training_set{s}").glob("*.psv"))]


@pytest.fixture()
def raw(tmp_path):
    """A raw_dir already holding the fixture files and their index: build() then makes no request."""
    idx = {}
    for s in "AB":
        shutil.copytree(FIX / f"training_set{s}", tmp_path / f"training_set{s}")
        idx[s] = [[p.name, p.stat().st_size] for p in sorted((tmp_path / f"training_set{s}").glob("*.psv"))]
    (tmp_path / "index.json").write_text(json.dumps(idx))
    return tmp_path


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr(d.urllib.request, "urlopen", boom)


# ---- parsing and NaN handling ------------------------------------------------------------------
def test_parse_and_nan():
    df = d.parse_psv(psv("p000002"))
    assert list(df.columns)[:3] == ["HR", "O2Sat", "Temp"] and len(df) == 70
    assert df["HR"].dtype == np.float64 and df["HR"].isna().sum() == 10  # the string NaN is NaN
    assert d.parse_psv(psv("p000002").read_text()).equals(df)  # text input too


def test_series_is_hr_on_the_icu_hour_axis_and_never_filled():
    s = summary("p000002")
    assert s["first_iculos"] == 3 and s["length"] == 70  # starts at ICULOS 3: no invented leading hours
    assert s["hr"].dtype == np.float64 and len(s["hr"]) == 70
    assert np.isnan(s["hr"][6]) and s["hr_obs"] == 60
    assert s["hr"][0] == 60.0  # first row of the file is HR 60


def test_missing_hour_in_file_becomes_nan():
    s = summary("p100003")
    assert s["length"] == 80 and s["first_iculos"] == 1
    assert np.isnan(s["hr"][20])  # ICULOS 21 absent from the file
    assert d.parse_psv(psv("p100003")).shape[0] == 79


def test_sepsis_onset_and_covariates():
    a, b, c = summary("p000002"), summary("p000001"), summary("p100001")
    assert a["sepsis"] and a["onset"] == 52 and a["unit"] == "MICU" and a["gender"] == 0 and a["age"] == 52.01
    assert not b["sepsis"] and b["onset"] is None and b["unit"] == "SICU"
    assert c["sepsis"] and c["onset"] == 40 and c["unit"] is None  # both unit flags NaN
    assert summary("p100004")["age"] == 100.0


def test_vital_counts():
    s = summary("p000001")
    assert s["vital_obs"]["HR"] == 60 and s["vital_obs"]["O2Sat"] == 60 and s["vital_obs"]["EtCO2"] == 0
    assert s["vital_obs"]["Temp"] == 15  # every fourth hour


def test_file_without_rows_is_none():
    empty = d.parse_psv(psv("p000001").read_text().splitlines()[0] + "\n")
    assert len(empty) == 0 and d.summarise("p0", "A", empty) is None


# ---- eligibility -------------------------------------------------------------------------------
def test_eligibility_rule(all_summaries):
    got = {s["pid"] for s in all_summaries if d.is_eligible(s)}
    assert got == ELIGIBLE
    by = {s["pid"]: s for s in all_summaries}
    assert by["p000006"]["length"] == 53 and not d.is_eligible(by["p000006"])  # 53 h: too short
    assert by["p100002"]["length"] == 54 and d.is_eligible(by["p100002"])  # 54 h: in
    assert by["p000005"]["hr_obs"] * 5 == by["p000005"]["length"] * 4 and d.is_eligible(by["p000005"])  # exactly 80%
    assert by["p000004"]["hr_obs"] / by["p000004"]["length"] == 0.7 and not d.is_eligible(by["p000004"])


# ---- selection ---------------------------------------------------------------------------------
def test_allocate_largest_remainder():
    sizes = {"A/no_sepsis": 2, "A/sepsis": 1, "B/no_sepsis": 3, "B/sepsis": 2}
    assert d.allocate(sizes, 4) == {"A/no_sepsis": 1, "A/sepsis": 1, "B/no_sepsis": 1, "B/sepsis": 1}
    assert d.allocate(sizes, 8) == sizes and d.allocate(sizes, 100) == sizes  # pool <= target: all
    big = {"A/no_sepsis": 5000, "A/sepsis": 1800, "B/no_sepsis": 4100, "B/sepsis": 1100}
    a = d.allocate(big, 3000)
    assert sum(a.values()) == 3000 and all(abs(a[k] - 3000 * big[k] / 12000) < 1 for k in big)


def test_stratified_seeded_selection(all_summaries):
    elig = [s for s in all_summaries if d.is_eligible(s)]
    chosen, sizes, alloc = d.select(elig, 4, seed=1)
    assert sizes == {"A/no_sepsis": 2, "A/sepsis": 1, "B/no_sepsis": 3, "B/sepsis": 2}
    assert alloc == {"A/no_sepsis": 1, "A/sepsis": 1, "B/no_sepsis": 1, "B/sepsis": 1}
    assert [d.stratum(s) for s in chosen].count("B/sepsis") == 1 and len(chosen) == 4
    assert [s["pid"] for s in chosen] == sorted(s["pid"] for s in chosen)
    again, _, _ = d.select(list(reversed(elig)), 4, seed=1)  # input order does not matter
    assert [s["pid"] for s in again] == [s["pid"] for s in chosen]
    seen = {tuple(s["pid"] for s in d.select(elig, 4, seed=k)[0]) for k in range(12)}
    assert len(seen) > 1  # the seed matters
    everyone, _, _ = d.select(elig, 3000)  # pool below the target: all of it
    assert {s["pid"] for s in everyone} == ELIGIBLE


# ---- split and entity names --------------------------------------------------------------------
def test_split_70_10_20_seeded_and_disjoint():
    pids = [f"p{i:06d}" for i in range(3000)]
    sp = d.split_patients(pids)
    assert [len(sp[r]) for r in d.ROLES] == [2100, 300, 600]
    assert sorted(sum(sp.values(), [])) == pids and len(set(sum(sp.values(), []))) == 3000
    assert sp == d.split_patients(list(reversed(pids)))
    assert sp != d.split_patients(pids, seed=d.SPLIT_SEED + 1)


# ---- build -------------------------------------------------------------------------------------
def test_build_end_to_end_meta_alignment(raw):
    series, meta = d.build(raw, n_patients=4)
    n = len(series)
    assert n == 4 and all(s.dtype == np.float64 for s in series)
    for key in ["entities", "pid", "set", "sepsis_ever", "sepsis_onset_hour", "age", "gender", "unit", "length",
                "first_iculos", "hr_observed_share"]:
        assert len(meta[key]) == n, key
    assert [len(s) for s in series] == meta["length"]
    for s, share in zip(series, meta["hr_observed_share"]):
        assert share == np.isfinite(s).mean()
    assert meta["name"] == "d06_sepsis" and meta["freq"] == "1h" and meta["split_index"] == {}
    assert meta["single_source"] is False and "[verified" in meta["licence"] and "physionet.org" in meta["source"]
    assert "ICULOS" in meta["grid"] and meta["units"].startswith("beats/min")
    nan = sum(int(np.isnan(s).sum()) for s in series) / sum(len(s) for s in series)
    assert meta["raw_nan_share"] == pytest.approx(nan)
    json.dumps(meta)  # plain types only
    # the four strata each contribute one patient
    chosen = dict(zip(meta["pid"], zip(meta["set"], meta["sepsis_ever"])))
    assert sorted(chosen.values()) == [("A", False), ("A", True), ("B", False), ("B", True)]
    # entity i really is that patient's series
    for name, pid, s in zip(meta["entities"], meta["pid"], series):
        assert name.split("/")[1] == pid
        ref = summary(pid)["hr"]
        assert np.array_equal(s, ref, equal_nan=True)


def test_entity_names_prefixes_and_split_lists(raw):
    series, meta = d.build(raw, n_patients=6)
    ents = meta["entities"]
    assert len(series) == 6 and len(set(ents)) == 6
    assert all(e.split("/")[0] in d.ROLES for e in ents)
    assert [len(meta["entity_split"][r]) for r in d.ROLES] == [4, 1, 1]  # round(.7*6)=4, round(.6)=1, rest 1
    assert sorted(sum(meta["entity_split"].values(), [])) == sorted(ents)
    for r in d.ROLES:  # a config's entity_prefix selects exactly the role's entities
        assert [e for e in ents if e.startswith(f"{r}/")] == meta["entity_split"][r]
    # the prefix is the whole name up to '/': "test/" does not catch anything else
    assert not any(e.startswith("test/") for e in meta["entity_split"]["calibration"] + meta["entity_split"]["val"])
    assert meta["selection"]["split"]["n"] == {"calibration": 4, "val": 1, "test": 1}


def test_selection_record(raw):
    _, meta = d.build(raw, n_patients=4)
    sel = meta["selection"]
    assert sel["seed"] == d.SELECT_SEED and sel["min_hours"] == 54 and sel["min_hr_share"] == 0.8
    assert sel["pool_total"] == 8 and sel["files_scanned"] == {"A": 6, "B": 6}
    assert sel["pool"]["B/no_sepsis"] == 3 and sel["allocation"]["A/sepsis"] == 1
    assert sel["n_short"] == 3  # p000003 (30 h), p000006 (53 h), p100006 (10 h)
    assert sel["n_short_hr"] == 1  # p000004: long enough, HR 70%
    assert "4/5" in sel["rule"] and "seed 2019" in sel["rule"]
    vs = meta["vital_observed_share"]
    assert set(vs) == {"selected", "all_scanned"} and set(vs["all_scanned"]) == set(d.VITALS)
    assert vs["all_scanned"]["EtCO2"] == 0.0 and 0.8 < vs["all_scanned"]["O2Sat"] <= 1.0


def test_build_is_deterministic_and_roundtrips(raw, tmp_path):
    a, ma = d.build(raw, n_patients=5)
    b, mb = d.build(raw, n_patients=5)
    assert ma == mb and all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))
    out = tmp_path / "out" / "d06_sepsis.parquet"
    io.save_series(a, out, ma)  # series of different lengths are accepted
    back = io.load_series(out)
    assert [len(x) for x in back] == [len(x) for x in a]
    assert json.loads(out.with_suffix(".json").read_text())["entities"] == ma["entities"]


def test_duplicate_patient_ids_across_sets_are_refused(all_summaries):
    clash = [dict(s) for s in all_summaries] + [dict(all_summaries[0], set="B")]
    with pytest.raises(ValueError, match="repeat"):
        d.build_from_summaries(clash)


# ---- listing parsers and download (no network) -------------------------------------------------
def test_parse_index_and_s3_listing():
    html = ('<a href="../">../</a>\n<a href="p000001.psv">p000001.psv</a> 27-Mar-2019 18:57 9062\n'
            '<a href="p000002.psv">p000002.psv</a> 27-Mar-2019 18:57 3864\n')
    assert d.parse_index(html) == [("p000001.psv", 9062), ("p000002.psv", 3864)]
    xml = ("<ListBucketResult><IsTruncated>true</IsTruncated>"
           "<Contents><Key>challenge-2019/1.0.0/training/training_setA/p000001.psv</Key><LastModified>x</LastModified>"
           "<ETag>e</ETag><Size>9062</Size></Contents>"
           "<Contents><Key>challenge-2019/1.0.0/training/training_setA/p000002.psv</Key><Size>3864</Size></Contents>"
           "</ListBucketResult>")
    rows, nxt = d.parse_s3_listing(xml)
    assert rows == [("p000001.psv", 9062), ("p000002.psv", 3864)]
    assert nxt == "challenge-2019/1.0.0/training/training_setA/p000002.psv"
    assert d.parse_s3_listing(xml.replace("true", "false"))[1] is None


def test_fetch_retries_with_backoff_and_checks_size(monkeypatch, tmp_path):
    good = psv("p000002").read_bytes()
    calls = []

    class Resp:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.data

    def fake(req, timeout=None):
        calls.append((req.full_url, req.get_header("User-agent")))
        n = len(calls)
        if n == 1:
            raise d.urllib.error.HTTPError(req.full_url, 502, "bad gateway", {}, None)
        if n == 2:
            return Resp(good[:100])  # truncated: size differs from the index
        if n == 3:
            return Resp(b"<html>error page</html>" + b"x" * (len(good) - 23))  # right size, wrong content
        return Resp(good)

    sleeps = []
    monkeypatch.setattr(d.urllib.request, "urlopen", fake)
    monkeypatch.setattr(d, "_sleep", lambda attempt: sleeps.append(attempt))
    dest = tmp_path / "p000002.psv"
    d._fetch_one(("A", "p000002.psv", len(good), dest))
    assert dest.read_bytes() == good and not dest.with_name(dest.name + ".part").exists()
    assert all(ua == "mnarfm-d06-builder/0.1 (research data builder)" for _, ua in calls)
    assert calls[0][0].startswith("https://physionet-open.s3.amazonaws.com/")  # S3 first
    assert calls[1][0].startswith("https://physionet.org/files/")  # then the fallback host
    assert sleeps == [0] and len(calls) == 4  # one back-off after the first failed round of both hosts
    n = len(calls)
    d._fetch_one(("A", "p000002.psv", len(good), dest))  # cached: no new request
    assert len(calls) == n


def test_404_is_final_and_retries_are_bounded(monkeypatch):
    def gone(req, timeout=None):
        raise d.urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)

    monkeypatch.setattr(d.urllib.request, "urlopen", gone)
    with pytest.raises(FileNotFoundError):
        d._get(["https://x/y"])
    seen = []

    def flaky(req, timeout=None):
        seen.append(1)
        raise d.urllib.error.URLError("reset")

    monkeypatch.setattr(d.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(d, "_sleep", lambda a: None)
    with pytest.raises(RuntimeError, match="download failed"):
        d._get(["https://x/a", "https://x/b"])
    assert len(seen) == 2 * d.TRIES
