"""ensure(): local file, else the data release (large sets, hash-checked), else a rebuild (plan.md §0 rule 9)."""

import json
import urllib.error

import numpy as np
import pytest

import mnarfm.data as data
from mnarfm import io

YS = [np.array([1.0, np.nan, 3.0]), np.array([4.0, 5.0])]


def _meta(tmp_path, name, ys):
    p = tmp_path / "processed" / f"{name}.parquet"
    p.parent.mkdir(parents=True)
    p.with_suffix(".json").write_text(json.dumps({"values_sha256": io.values_sha256(ys)}))
    return p


def _fake_release(ys):
    def fetch(url, dest):
        assert url.endswith("/data-v1/d01_camelsh.parquet")
        io.save_series(ys, dest.with_suffix(".tmp.parquet"), {})
        dest.with_suffix(".tmp.parquet").replace(dest)
    return fetch


def test_release_copy_used_when_hash_matches(tmp_path, monkeypatch):
    p = _meta(tmp_path, "d01_camelsh", YS)
    monkeypatch.setattr("urllib.request.urlretrieve", _fake_release(YS))
    monkeypatch.setattr(data, "builder", lambda name: pytest.fail("must not rebuild"))
    data.ensure(p)
    got = io.load_series(p)
    assert len(got) == 2 and np.allclose(got[0], YS[0], equal_nan=True)


def test_release_copy_with_wrong_hash_is_refused(tmp_path, monkeypatch):
    p = _meta(tmp_path, "d01_camelsh", YS)
    monkeypatch.setattr("urllib.request.urlretrieve", _fake_release([YS[0] + 1, YS[1]]))
    with pytest.raises(RuntimeError, match="differs from the committed hash"):
        data.ensure(p)
    assert not p.exists()


def test_absent_from_release_falls_back_to_build(tmp_path, monkeypatch):
    p = _meta(tmp_path, "d01_camelsh_shadow", YS)

    def missing(url, dest):
        raise urllib.error.HTTPError(url, 404, "not found", None, None)

    class Mod:
        @staticmethod
        def build_shadow(raw):
            assert raw.name == "d01_camelsh"
            return YS, {}

    monkeypatch.setattr("urllib.request.urlretrieve", missing)
    monkeypatch.setattr(data, "builder", lambda name: (Mod, "build_shadow"))
    data.ensure(p)
    assert p.exists()


def test_builder_maps_shadow_names():
    mod, fn = data.builder("d01_camelsh_shadow")
    assert fn == "build_shadow" and mod.__name__ == "mnarfm.data.d01_camelsh"


def _release_mask(tmp_path):
    from mnarfm import masks

    ys = [np.sin(np.arange(500.0)), np.cos(np.arange(500.0))]
    mk = masks.make_masks(ys, "M0", 0.3, seed=0)
    p = tmp_path / "masks" / "d01_camelsh" / "M0_m30_s0.parquet"
    io.save_mask(mk, ys, p, {})
    blob = p.read_bytes()
    p.unlink()  # in git only the json stays
    return p, blob


def test_release_mask_fetched_and_checked(tmp_path, monkeypatch):
    p, blob = _release_mask(tmp_path)

    def fetch(url, dest):
        assert url.endswith("/masks-v1/d01_camelsh--M0_m30_s0.parquet")
        dest.write_bytes(blob)

    monkeypatch.setattr("urllib.request.urlretrieve", fetch)
    data.ensure_mask(p)
    assert p.read_bytes() == blob


def test_release_mask_with_wrong_hash_is_refused(tmp_path, monkeypatch):
    p, blob = _release_mask(tmp_path)
    monkeypatch.setattr("urllib.request.urlretrieve", lambda url, dest: dest.write_bytes(blob[:-1] + b"x"))
    with pytest.raises(RuntimeError, match="differs from the committed hash"):
        data.ensure_mask(p)
    assert not p.exists()


def test_mask_without_file_or_hash_is_an_error(tmp_path):
    p = tmp_path / "masks" / "dx" / "M0_m30_s0.parquet"
    p.parent.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        data.ensure_mask(p)
    p.with_suffix(".json").write_text(json.dumps({"m": 0.3}))
    with pytest.raises(FileNotFoundError, match="no file_sha256"):
        data.ensure_mask(p)


def test_values_hash_ignores_nan_bit_patterns(tmp_path):
    """A value hash treats every NaN alike: a build holding negative NaN (x86 invalid ops) hashes the same as
    its own parquet copy, which comes back with canonical NaN (D1's release copy failed on this, R014)."""
    neg = np.frombuffer(np.uint64(0xFFF8000000000000).tobytes(), np.float64)[0]
    y = np.array([1.0, np.nan, 3.0, neg, -0.0])
    p = tmp_path / "x.parquet"
    io.save_series([y], p, {})
    assert json.loads(p.with_suffix(".json").read_text())["values_sha256"] == io.values_sha256(io.load_series(p))
    assert io.values_sha256([np.array([np.nan])]) == io.values_sha256([np.array([neg])])
    assert io.values_sha256([np.array([1.0, np.nan])]) != io.values_sha256([np.array([np.nan, 1.0])])


def test_release_masks_from_one_archive(tmp_path, monkeypatch):
    """Masks travel in one tar per (run, dataset): fetched once, each member checked against its own hash."""
    import tarfile

    from mnarfm import masks

    ys = [np.sin(np.arange(400.0)), np.cos(np.arange(400.0))]
    d = tmp_path / "masks" / "d01_camelsh"
    paths = []
    for seed in (0, 1):
        p = d / f"M0_m30_s{seed}.parquet"
        io.save_mask(masks.make_masks(ys, "M0", 0.3, seed=seed), ys, p, {})
        paths.append(p)
    tar = tmp_path / "R0--d01_camelsh.tar"
    with tarfile.open(tar, "w") as tf:
        for p in paths:
            tf.add(p, arcname=p.name)
    blobs = {p: p.read_bytes() for p in paths}
    for p in paths:
        meta = json.loads(p.with_suffix(".json").read_text())
        p.with_suffix(".json").write_text(json.dumps({**meta, "release_asset": tar.name}))
        p.unlink()
    calls = []

    def fetch(url, dest):
        calls.append(url)
        assert url.endswith("/masks-v1/R0--d01_camelsh.tar")
        dest.write_bytes(tar.read_bytes())

    monkeypatch.setattr("urllib.request.urlretrieve", fetch)
    for p in paths:
        data.ensure_mask(p)
        assert p.read_bytes() == blobs[p]
    assert len(calls) == 1  # one download for the whole dataset


# --- campaign folders (v1 archive, v2 current; tag v1-archive) ------------------------------------------------
def test_campaign_and_data_root_from_folders(tmp_path):
    root = tmp_path / "data"
    assert data.campaign(root / "processed" / "v2") == "v2"
    assert data.campaign(root / "masks" / "v2") == "v2"
    assert data.campaign(root / "processed") == "v1"  # flat path from before the split
    assert data.campaign(tmp_path / "masks") == "v1"
    assert data.campaign(root / "processed" / "v2x") == "v1"  # only v<n> counts
    assert data.data_root(root / "processed" / "v2" / "d08_ett.parquet") == root
    assert data.data_root(root / "processed" / "d08_ett.parquet") == root


def test_v2_data_comes_from_the_v2_release(tmp_path, monkeypatch):
    p = tmp_path / "data" / "processed" / "v2" / "d01_camelsh.parquet"
    p.parent.mkdir(parents=True)
    p.with_suffix(".json").write_text(json.dumps({"values_sha256": io.values_sha256(YS)}))

    def fetch(url, dest):
        assert url.endswith("/data-v2/d01_camelsh.parquet")
        io.save_series(YS, dest.with_suffix(".tmp.parquet"), {})
        dest.with_suffix(".tmp.parquet").replace(dest)

    monkeypatch.setattr("urllib.request.urlretrieve", fetch)
    data.ensure(p)
    assert p.exists()


def test_v2_rebuild_reads_raw_from_the_data_root(tmp_path, monkeypatch):
    """A licence-restricted set (rebuilt in every session) finds data/raw/<set> under a campaign folder too."""
    p = tmp_path / "data" / "processed" / "v2" / "d08_ett.parquet"
    p.parent.mkdir(parents=True)
    seen = []

    class Mod:
        @staticmethod
        def build(raw):
            seen.append(raw)
            return YS, {}

    monkeypatch.setattr(data, "builder", lambda name: (Mod, "build"))
    data.ensure(p)
    assert seen == [tmp_path / "data" / "raw" / "d08_ett"] and p.exists()


def test_v2_mask_comes_from_the_v2_release(tmp_path, monkeypatch):
    from mnarfm import masks

    ys = [np.sin(np.arange(300.0))]
    p = tmp_path / "data" / "masks" / "v2" / "d01_camelsh" / "M0_m30_s0.parquet"
    io.save_mask(masks.make_masks(ys, "M0", 0.3, seed=0), ys, p, {})
    blob = p.read_bytes()
    p.unlink()

    def fetch(url, dest):
        assert url.endswith("/masks-v2/d01_camelsh--M0_m30_s0.parquet")
        dest.write_bytes(blob)

    monkeypatch.setattr("urllib.request.urlretrieve", fetch)
    data.ensure_mask(p)
    assert p.read_bytes() == blob


# --- dataset specification hash and the V1-vs-V2 comparison (plan.md §17 Q23) ---------------------------------
def test_spec_hash_covers_structure_not_descriptions(tmp_path):
    base = {"name": "dx", "freq": "1h", "start": "2020-01-01", "split_index": {"test": [2, 3]}, "licence": "CC BY"}
    io.save_series(YS, tmp_path / "dx.parquet", base)
    meta = json.loads((tmp_path / "dx.json").read_text())
    assert meta["spec_sha256"] == io.spec_sha256(meta)
    assert io.spec_sha256({**meta, "licence": "other text"}) == meta["spec_sha256"]  # descriptions do not count
    for k, v in (("split_index", {"test": [1, 3]}), ("freq", "15min"), ("start", "2021-01-01"), ("lengths", [3, 3])):
        assert io.spec_sha256({**meta, k: v}) != meta["spec_sha256"], k


def test_compare_meta_names_the_differing_keys(tmp_path):
    io.save_series(YS, tmp_path / "a.parquet", {"name": "dx", "freq": "1h"})
    a = json.loads((tmp_path / "a.json").read_text())
    same = io.compare_meta(dict(a), a)
    assert same["values_equal"] and same["spec_equal"] and same["spec_keys_differing"] == []
    b = {**a, "freq": "15min", "values_sha256": "x"}
    cmp = io.compare_meta(b, a)
    assert not cmp["values_equal"] and not cmp["spec_equal"] and cmp["spec_keys_differing"] == ["freq"]


def test_prepare_records_the_comparison_with_v1(tmp_path, capsys):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("prepare_data", Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    v1, v2 = tmp_path / "processed" / "v1", tmp_path / "processed" / "v2"
    io.save_series(YS, v1 / "dx.parquet", {"name": "dx", "freq": "1h"})
    prep.save("dx", YS, {"name": "dx", "freq": "1h"}, v2, v1)
    got = json.loads((v2 / "dx.json").read_text())["reference_comparison"]
    assert got["values_equal"] and got["spec_equal"] and "identical" in capsys.readouterr().out
    prep.save("dy", YS, {"name": "dy", "freq": "1h"}, v2, v1)  # no V1 build: noted, nothing recorded
    assert "reference_comparison" not in json.loads((v2 / "dy.json").read_text())


def test_in_session_rebuild_checks_the_spec(tmp_path, monkeypatch):
    """D8/D10 are rebuilt in every session: with a V2 json, a build whose structure changed is refused."""
    p = tmp_path / "data" / "processed" / "v2" / "d08_ett.parquet"
    io.save_series(YS, p, {"name": "d08_ett", "freq": "1h"})
    p.unlink()

    class Mod:
        @staticmethod
        def build(raw):
            return YS, {"name": "d08_ett", "freq": "15min"}

    monkeypatch.setattr(data, "builder", lambda name: (Mod, "build"))
    with pytest.raises(RuntimeError, match="specification differs"):
        data.ensure(p)


def test_laptop_guard_refuses_fetching_into_the_repository_data(monkeypatch):
    """AGENTS.md rule 8 (R024): outside Kaggle / Actions, ensure() never fetches or rebuilds into the repo's data/."""
    import os
    from pathlib import Path

    for k in ("KAGGLE_KERNEL_RUN_TYPE", "GITHUB_ACTIONS", "MNARFM_ALLOW_RAW"):
        monkeypatch.delenv(k, raising=False)
    real_isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda q: False if str(q) == "/kaggle/working" else real_isdir(q))
    monkeypatch.setattr(data, "builder", lambda name: pytest.fail("must not rebuild"))
    target = Path(data.__file__).resolve().parents[3] / "data" / "processed" / "v2" / "d99_absent.parquet"
    with pytest.raises(RuntimeError, match="rule 8"):
        data.ensure(target)
    assert not target.exists()

    def reached(name):
        raise LookupError("reached the build")

    monkeypatch.setenv("MNARFM_ALLOW_RAW", "1")
    monkeypatch.setattr(data, "builder", reached)
    with pytest.raises(LookupError):
        data.ensure(target)
