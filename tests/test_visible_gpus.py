"""GPU discovery respects CUDA_VISIBLE_DEVICES (shared-server fix, plan.md §12.1). CPU only, no torch."""

import pytest

from mnarfm import runner


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("MNARFM_FORCE_CPU", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def test_env_list_is_used_and_nvidia_smi_is_not_called(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("nvidia-smi must not be called"))
    assert runner.visible_gpus() == [2]
    assert runner.count_gpus() == 1


def test_env_list_keeps_physical_ids(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3, 5")
    assert runner.visible_gpus() == [3, 5]


def test_empty_env_means_no_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert runner.visible_gpus() == []


def test_uuid_list_is_refused(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-0a1b2c")
    with pytest.raises(ValueError):
        runner.visible_gpus()


def test_force_cpu_wins(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("MNARFM_FORCE_CPU", "1")
    assert runner.visible_gpus() == []


def test_unset_env_counts_nvidia_smi_lines(monkeypatch):
    out = "GPU 0: Tesla T4 (UUID: GPU-a)\nGPU 1: Tesla T4 (UUID: GPU-b)\n"
    monkeypatch.setattr(runner.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": out})())
    assert runner.visible_gpus() == [0, 1]  # Kaggle 2xT4: unchanged behaviour
