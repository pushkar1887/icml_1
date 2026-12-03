"""S1 theory checks, quick mode (plan.md §11 S1): the MUST checks of scripts/theory_checks.py must pass.

Each row of a check is predicted (formula or deterministic quadrature) vs measured (simulation) with a
jackknife MC s.e. and a tolerance fixed before running. SHOULD checks (T5, T3, T4) are reported in
summary.json, not asserted here: a failure there is a finding about the theory, not a bug.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "theory_checks.py"
MUST = ("T1_bias", "T1_pit", "H_decomp", "H_iter", "T2_scale")


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("theory_checks", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["theory_checks"] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("s1_quick")
    t0 = time.time()
    summary = mod.run(quick=True, out_dir=out, verbose=False)
    return summary, out, time.time() - t0


def test_runtime_under_budget(quick):
    assert quick[2] < 90, f"quick mode took {quick[2]:.0f} s (budget 90 s)"


def test_outputs_written(quick):
    _, out, _ = quick
    assert (out / "summary.json").exists()
    on_disk = json.loads((out / "summary.json").read_text())
    for check in on_disk["checks"]:
        assert (out / f"{check}.csv").exists(), check
    for k in ("predicted", "measured", "mc_se", "tolerance", "passed"):
        assert all(k in r for c in on_disk["checks"].values() for r in c["rows"])


@pytest.mark.parametrize("check", MUST)
def test_must_checks_pass(quick, check):
    rows = quick[0]["checks"][check]["rows"]
    bad = [(r["case"], r["quantity"], r["predicted"], r["measured"], r["mc_se"], r["tolerance"])
           for r in rows if not r["passed"]]
    assert not bad, f"{check}: {bad}"


def test_history_story(quick):
    """The measured bias is larger than the pure T1 term of the true predictive when gaps are persistent
    (ratio > 1), tilting (c) helps, and the oracle MNAR posterior has zero bias (exact law)."""
    s = {x["case"]: x for x in quick[0]["history_summary"]}
    ref = s["phi=0.9,m=0.3"]
    assert ref["ratio"] > 1.2
    assert ref["bias"]["b"] > ref["bias"]["a"] > 0
    assert 0 < ref["bias"]["c"] < ref["bias"]["b"]
    assert abs(ref["bias"]["oracle"]) < 0.02
