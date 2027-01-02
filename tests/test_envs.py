"""Model-family environments (plan.md §12.4; S3 pin rule 2027-01-02): configs/families.yaml and configs/pins/, the
builder scripts/envs.py (pure command construction, no network) and the Kaggle launcher that uses it."""

import ast
import importlib.util
import os
import re
import sys
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("yaml")

from mnarfm import families as F  # noqa: E402
from mnarfm.controls import CONTROLS  # noqa: E402
from mnarfm.models import REGISTRY  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up while the class is built
    spec.loader.exec_module(mod)
    return mod


envs = _load("envs", ROOT / "scripts" / "envs.py")
FAMS = F.load(ROOT / "configs" / "families.yaml")


# --- families.yaml ------------------------------------------------------------------------------------------------

def test_every_model_in_exactly_one_family():
    listed = [m for s in FAMS.values() for m in s["models"]]
    assert len(listed) == len(set(listed))  # F.load also refuses duplicates
    missing = (set(REGISTRY) | set(CONTROLS)) - set(listed)
    assert not missing, f"models in no family: {sorted(missing)}"
    for fam, s in FAMS.items():  # no stray names: a model is a registry entry or the family's own task alias
        stray = [m for m in s["models"] if m not in REGISTRY and m not in CONTROLS and m != fam]
        assert not stray, (fam, stray)
    assert F.family_of("timesfm2.5", FAMS) == "timesfm" and F.family_of("controls", FAMS) == "controls"


def test_family_fields():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    for fam, s in FAMS.items():
        assert envs.NAME_RE.match(fam)
        assert s["extra"] in extras, (fam, s["extra"])
        assert s["pins"] == f"configs/pins/{fam}.txt"
        assert set(s.get("post") or []) <= set(envs.POST)
        assert isinstance(s.get("imports") or [], list)
        for c in s.get("clones") or []:
            assert envs.NAME_RE.match(c["name"]) and re.fullmatch(r"[0-9a-f]{40}", c["commit"])
            assert c["url"].startswith("https://github.com/")
        if "gpu_gb_hint" in s:
            assert 0 < float(s["gpu_gb_hint"]) < 16  # fits one T4


def test_today_s_special_steps_kept():
    """The launcher's former SPECIAL / CLONES table and server_env.sh, now in families.yaml."""
    assert FAMS["moirai"]["no_deps"] == ["uni2ts==2.0.0"]
    assert FAMS["sundial"]["no_deps"] == ["transformers==4.40.1"] and FAMS["sundial"]["post"] == ["relax_tokenizers"]
    assert FAMS["tsicl"]["no_deps"] == ["tsicl==0.2.1"]
    assert {p.split("==")[0] for p in FAMS["controls"]["no_deps"]} == {
        "pypots", "pygrinder", "tsdb", "benchpots", "nonlinear_benchmarks", "progressbar", "einops"}
    assert {c["name"]: c["commit"][:7] for c in FAMS["controls"]["clones"]} == {"DMM": "a7ba2f1",
                                                                                "ChannelTokenFormer": "b1c100e"}


# --- pins ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fam", sorted(FAMS))
def test_pins_file(fam):
    spec = FAMS[fam]
    text = (ROOT / spec["pins"]).read_text(encoding="utf-8")
    pins, no_deps = envs.load_pins(ROOT, spec)  # parses; torch without local tag; no_deps == pins
    by = {p.name: p for p in pins}
    assert by["torch"].version == "2.11.0"  # one torch on every executor (server cu128, Kaggle cu130)
    assert not any(re.match(r"(nvidia-|cuda-|triton$|pip$|setuptools$|wheel$)", p.name) for p in pins)
    assert "-e " not in text and "mnarfm" not in by
    assert {p.name for p in no_deps} <= set(by)
    for p in pins:
        assert p.version or p.commit


def test_pins_reject_bad_lines():
    with pytest.raises(ValueError):
        envs.parse_pins("numpy>=2\n")
    with pytest.raises(ValueError):
        envs.parse_pins("numpy==2.6.0\nNumPy==2.6.0\n")
    with pytest.raises(ValueError, match="local tag"):
        envs.validate_pins(envs.parse_pins("torch==2.11.0+cu128\n"), [])
    with pytest.raises(ValueError, match="platform"):
        envs.validate_pins(envs.parse_pins("torch==2.11.0\nnvidia-cudnn-cu12==9.19.0.56\n"), [])
    with pytest.raises(ValueError, match="no_deps"):
        envs.validate_pins(envs.parse_pins("torch==2.11.0\nuni2ts==2.0.1\n"), ["uni2ts==2.0.0"])
    vcs = envs.parse_pins("timesfm @ git+https://github.com/google-research/timesfm@" + "a" * 40 + "  # c\n")
    assert vcs[0].name == "timesfm" and vcs[0].commit == "a" * 40


def test_timesfm_pin_is_the_commit_of_the_extra():
    pins, _ = envs.load_pins(ROOT, FAMS["timesfm"])
    extra = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    commit = next(p.commit for p in pins if p.name == "timesfm")
    assert any(commit in d for d in extra["timesfm"])


def test_constraints_requirements_and_mismatches():
    pins = envs.parse_pins("torch==2.11.0\nnumpy==2.6.0\ntransformers==4.40.1\n"
                           "timesfm @ git+https://x.org/t@" + "b" * 40 + "\n")
    no_deps = [envs.parse_pin("transformers==4.40.1")]
    cons = envs.constraints_text(pins, "2.11.0+cu128")
    assert cons.splitlines() == ["torch==2.11.0+cu128", "numpy==2.6.0", "transformers==4.40.1"]  # no URL constraint
    reqs = envs.requirements_text(pins, no_deps)
    assert "torch" not in reqs and "transformers" not in reqs and "numpy==2.6.0" in reqs and "b" * 40 in reqs
    freeze = ("numpy==2.6.0\ntorch==2.11.0+cu128\ntransformers==4.40.1\n-e git+https://g/icml_1@c#egg=mnarfm\n"
              "timesfm @ git+https://x.org/t@" + "b" * 40 + "\n")
    assert envs.pin_mismatches(freeze, pins) == []
    bad = envs.pin_mismatches(freeze.replace("numpy==2.6.0", "numpy==2.5.0").replace("b" * 40, "c" * 40), pins)
    assert len(bad) == 2
    assert envs.pin_mismatches("torch==2.11.0\n", envs.parse_pins("torch==2.11.0\nbenchpots==1\n")) == [
        "benchpots==1: not installed"]
    assert envs.same_release("1", "1.0") and envs.same_release("2.11.0+cu130", "2.11.0")
    assert not envs.same_release("2.10.0+cu130", "2.11.0")


# --- base guard and caches -----------------------------------------------------------------------------------------

def test_base_guard(tmp_path):
    base = tmp_path / "MNAR"
    assert envs.env_dir(base, "sundial") == (base / "envs" / "sundial").resolve()
    for bad in ("../x", "a/b", "..", ".hidden", ""):
        with pytest.raises(SystemExit):
            envs.env_dir(base, bad)
    with pytest.raises(SystemExit, match="outside"):
        envs.guard(tmp_path / "elsewhere", base)
    with pytest.raises(SystemExit):
        envs.clone_dir(tmp_path / "repo", "../DMM")
    assert envs.inside(base / "cache" / "tmp", base) and not envs.inside(tmp_path, base)


def test_default_base_is_the_repo_parent(monkeypatch, tmp_path):
    monkeypatch.delenv("MNARFM_BASE", raising=False)
    assert envs.default_base(tmp_path / "icml") == tmp_path.resolve()
    monkeypatch.setenv("MNARFM_BASE", str(tmp_path / "other"))
    assert envs.default_base(tmp_path / "icml") == (tmp_path / "other").resolve()


def test_cache_env_inside_base(tmp_path):
    env = envs.cache_env(tmp_path)
    for k in ("HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "PIP_CACHE_DIR", "UV_CACHE_DIR", "TMPDIR",
              "UV_PYTHON_INSTALL_DIR", "HF_HOME", "MPLCONFIGDIR"):
        assert envs.inside(env[k], tmp_path), k
    assert env["PYTHONNOUSERSITE"] == "1"


# --- CUDA tag -----------------------------------------------------------------------------------------------------

def test_cuda_tag_detection(tmp_path):
    tags = ["cu126", "cu128", "cu130"]
    assert envs.tag_from_torch("2.11.0+cu128") == "cu128"
    assert envs.tag_from_torch("2.11.0+cpu") is None and envs.tag_from_torch("2.11.0") is None
    assert envs.tag_from_driver("| NVIDIA-SMI 580.1   Driver Version: 580.1   CUDA Version: 12.8 |", tags) == "cu128"
    assert envs.tag_from_driver("CUDA Version: 13.0", tags) == "cu130"
    assert envs.tag_from_driver("CUDA Version: 12.9", tags) == "cu128"
    assert envs.tag_from_driver("CUDA Version: 12.4", tags) is None
    assert envs.detect_cuda_tag(True, None, None, tags) == ("cpu", "--cpu")
    assert envs.detect_cuda_tag(False, "cu126", None, tags)[0] == "cu126"
    with pytest.raises(SystemExit):
        envs.detect_cuda_tag(False, "cuda12", None, tags)
    main = tmp_path / "python"
    main.write_text("")

    class R:
        returncode, stdout = 0, "2.11.0+cu128\n"

    assert envs.detect_cuda_tag(False, None, main, tags, run=lambda *a, **k: R())[0] == "cu128"


# --- install plan ---------------------------------------------------------------------------------------------------

def _plan(fam, torch_index="https://download.pytorch.org/whl/cu128", uv=None, tag="cu128"):
    spec = FAMS[fam]
    pins, no_deps = envs.load_pins(ROOT, spec)
    py = Path("/b/envs") / fam / "bin" / "python"
    return envs.plan(spec, pins, no_deps, repo=ROOT, pip=envs.pip_prefix(py, uv), workdir=Path("/b/envs") / fam,
                     torch_index=torch_index, tag=tag if torch_index else None, uv=bool(uv))


def test_install_order_server():
    steps = _plan("sundial", uv="uv")
    assert [k for k, _ in steps] == ["torch", "constraints", "extra", "pins", "no_deps", "post", "freeze", "verify",
                                     "check"]
    a = dict(steps)
    assert a["torch"][:6] == ["uv", "pip", "install", "-q", "--python", str(Path("/b/envs/sundial/bin/python"))]
    assert "torch==2.11.0+cu128" in a["torch"] and a["torch"][-2:] == ["--index-url",
                                                                       "https://download.pytorch.org/whl/cu128"]
    cons = str(Path("/b/envs/sundial") / "constraints.txt")
    assert a["extra"][a["extra"].index("-c") + 1] == cons and f"{ROOT}[sundial]" in a["extra"]
    assert "--extra-index-url" in a["extra"] and "unsafe-best-match" in a["extra"]
    assert a["pins"][a["pins"].index("-r") + 1] == str(Path("/b/envs/sundial") / "requirements.txt")
    assert a["no_deps"][-2:] == ["--no-deps", "transformers==4.40.1"] and a["post"] == "relax_tokenizers"


def test_install_order_controls_and_pip():
    steps = _plan("controls")
    kinds = [k for k, _ in steps]
    assert kinds == ["torch", "constraints", "extra", "pins", "no_deps", "clone", "clone", "freeze", "verify", "check"]
    a = dict(steps)
    assert a["torch"][1:5] == ["-m", "pip", "install", "-q"] and "unsafe-best-match" not in a["extra"]
    assert "einops==0.8.2" in a["no_deps"] and "pypots==2.1" in a["no_deps"]


def test_kaggle_plan_keeps_torch():
    steps = _plan("moirai", torch_index=None)
    assert [k for k, _ in steps][:3] == ["torch_keep", "constraints", "extra"]
    assert dict(steps)["torch_keep"] == "2.11.0"
    assert not any("--index-url" in (arg or []) or "--extra-index-url" in (arg or [])
                   for k, arg in steps if k in ("extra", "pins", "no_deps"))


def test_venv_and_freeze_commands(tmp_path):
    env = tmp_path / "envs" / "t0"
    assert envs.venv_argv("/usr/bin/python3.12", env, "uv") == ["uv", "venv", "-q", "--python", "/usr/bin/python3.12",
                                                                str(env)]
    assert envs.venv_argv("/usr/bin/python3.12", env, None) == ["/usr/bin/python3.12", "-m", "venv", str(env)]
    assert envs.freeze_argv("py", "uv") == ["uv", "pip", "freeze", "--python", "py"]
    assert envs.freeze_argv("py", None) == ["py", "-m", "pip", "freeze"]
    argv = envs.check_argv("py", FAMS["sundial"])
    assert argv[:2] == ["py", "-c"] and "transformers.models.auto" in argv[-1] and "sundial" in argv[-2]
    c = envs.clone_argvs(tmp_path / "DMM", "https://github.com/x/DMM", "a" * 40)
    assert c[1][-2:] == ["https://github.com/x/DMM", "a" * 40] and c[2][-1] == "FETCH_HEAD"


def test_resolve_family():
    assert envs.resolve_family(FAMS, "sundial") == "sundial"
    with pytest.raises(SystemExit):
        envs.resolve_family(FAMS, "nope")
    fams = {"a": {"extra": "xa", "models": []}}
    assert envs.resolve_family(fams, "xa") == "a"


# --- relax_tokenizers -------------------------------------------------------------------------------------------------

TABLE = 'deps = {\n    "tokenizers": "tokenizers>=0.19,<0.20",\n}\n'  # as in transformers 4.40.1


def test_relax_tokenizers_idempotent(tmp_path):
    new, changed = envs.relax_tokenizers_text(TABLE)
    assert changed and '"tokenizers>=0.19"' in new and "<0.20" not in new
    again, changed2 = envs.relax_tokenizers_text(new)
    assert again == new and not changed2
    with pytest.raises(ValueError):
        envs.relax_tokenizers_text('deps = {"tokenizers": "tokenizers>=0.14"}')
    # on a fake transformers package: run twice through the same path lookup the builder uses
    pkg = tmp_path / "site" / "transformers"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    table = pkg / "dependency_versions_table.py"
    table.write_text(TABLE)
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "site")}
    assert envs.relax_tokenizers(sys.executable, env).startswith("relaxed")
    assert envs.relax_tokenizers(sys.executable, env) == "tokenizers pin already relaxed"
    assert '"tokenizers>=0.19"' in table.read_text()


# --- Kaggle launcher ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fam", sorted(FAMS))
def test_launcher_renders_for_every_family(fam):
    ops = _load("kaggle_ops", ROOT / "scripts" / "kaggle_ops.py")
    text = ops.render("units/x.json", fam, "a" * 40, "first")
    ast.parse(text)
    assert f'EXTRA = "{fam}"' in text and "envs.kernel_install(DST, EXTRA, OUT)" in text


def test_launcher_has_no_family_table():
    tpl = (ROOT / "notebooks" / "kaggle" / "launcher_template.py").read_text(encoding="utf-8")
    for s in ("SPECIAL", "CLONES", "RELAX_TOKENIZERS", "uni2ts", "transformers==", "pypots", "tsicl==", "keep.txt",
              "DMIRLAB", "--no-deps"):
        assert s not in tpl, s
    # the TabPFN licence secret handling is unchanged
    assert 'os.environ["TABPFN_TOKEN"] = UserSecretsClient().get_secret("TABPFN_TOKEN")' in tpl
    assert 'if EXTRA == "tabpfn":' in tpl


def test_server_scripts_have_no_machine_paths():
    for name in ("server_env.sh", "server_run.sh", "envs.py"):
        s = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "/mnt/" not in s and "adinath" not in s and "MNAR_IC" not in s, name
    run = (ROOT / "scripts" / "server_run.sh").read_text(encoding="utf-8")
    assert 'echo "$BASE/envs/$1/bin/python"' in run and "MNARFM_BASE" in run
    assert "scripts/envs.py\" build" in (ROOT / "scripts" / "server_env.sh").read_text(encoding="utf-8")


def test_execute_without_network(tmp_path, monkeypatch):
    """The steps that need no installer: Kaggle's torch check, constraints, freeze, pin check."""
    pins = envs.parse_pins("torch==2.11.0\nnumpy==2.6.0\n")
    spec = {"extra": "x", "models": []}
    kw = dict(family="x", spec=spec, pins=pins, no_deps=[], repo=ROOT, py=sys.executable,
              freeze_out=tmp_path / "out" / "pip_freeze.txt")
    monkeypatch.setattr(envs, "installed_torch", lambda py, runenv=None: "2.10.0+cu130")
    with pytest.raises(SystemExit, match="STOP: this machine's torch is 2.10.0"):
        envs.execute([("torch_keep", "2.11.0")], freeze_cmd=[], **kw)
    monkeypatch.setattr(envs, "installed_torch", lambda py, runenv=None: "2.11.0+cu130")
    cons, reqs = tmp_path / "constraints.txt", tmp_path / "requirements.txt"
    good = [sys.executable, "-c", "print('torch==2.11.0+cu130'); print('numpy==2.6.0')"]
    envs.execute([("torch_keep", "2.11.0"), ("constraints", (cons, reqs)), ("freeze", None), ("verify", None)],
                 freeze_cmd=good, **kw)
    assert cons.read_text().splitlines() == ["torch==2.11.0+cu130", "numpy==2.6.0"]
    assert reqs.read_text() == "numpy==2.6.0\n"
    assert "numpy==2.6.0" in (tmp_path / "out" / "pip_freeze.txt").read_text()
    bad = [sys.executable, "-c", "print('torch==2.11.0+cu130'); print('numpy==2.5.0')"]
    with pytest.raises(SystemExit, match="1 pin"):
        envs.execute([("freeze", None), ("verify", None)], freeze_cmd=bad, **kw)
    assert "numpy==2.5.0" in (tmp_path / "out" / "pip_freeze.txt").read_text()  # saved before the check fails
