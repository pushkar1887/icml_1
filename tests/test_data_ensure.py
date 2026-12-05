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
