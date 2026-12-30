"""Kernel discovery, optional setup and training diagnostics. No GPU or network required."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vlm_grounding.models.gam.vtg import flash_backend as fb
from vlm_grounding.tools.gam import prepare_fa3


@pytest.mark.parametrize("arch,abi", [("x86_64", True), ("aarch64", True), ("x86_64", False)])
def test_variant_matches_torch_cuda_and_cxx_abi(monkeypatch, arch, abi):
    monkeypatch.setattr(torch, "__version__", "2.8.0+cu128")
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(fb.platform, "machine", lambda: arch)
    monkeypatch.setattr(torch, "compiled_with_cxx11_abi", lambda: abi)
    assert fb.fa3_variant() == f"torch28-{'cxx11' if abi else 'cxx98'}-cu128-{arch}-linux"


def test_snapshot_uses_hub_cache_and_honours_explicit_root(monkeypatch, tmp_path):
    import huggingface_hub.constants as constants

    monkeypatch.delenv("VTG_FA3_KERNEL_DIR", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    assert fb.fa3_snapshot() == tmp_path / "models--kernels-community--flash-attn3" / "snapshots" / fb.FA3_REVISION
    monkeypatch.setenv("VTG_FA3_KERNEL_DIR", str(tmp_path / "local"))
    assert fb.fa3_snapshot() == tmp_path / "local"


def test_missing_build_is_actionable_and_never_downloads(monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setenv("VTG_FA3_KERNEL_DIR", str(tmp_path))
    monkeypatch.setattr(fb, "fa3_variant", lambda: "no-such-build")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: pytest.fail("implicit download"))
    with pytest.raises(FileNotFoundError, match=r"python -m vlm_grounding\.tools\.gam\.prepare_fa3 --download"):
        prepare_fa3.prepare()


def test_failed_import_does_not_poison_cache(monkeypatch, tmp_path):
    name = "test-missing-symbol"
    monkeypatch.setenv("VTG_FA3_KERNEL_DIR", str(tmp_path))
    monkeypatch.setattr(fb, "fa3_variant", lambda: name)
    location = tmp_path / "build" / name
    location.mkdir(parents=True)
    (location / "_flash_attn3_broken.so").touch()
    (location / "__init__.py").write_text("raise ImportError('broken test build')\n")
    with pytest.raises(ImportError, match="broken test build"):
        fb._load_fa3()
    assert "vtg_flash_attn3_test_missing_symbol" not in sys.modules


def test_explicit_download_only_selects_pinned_variant(monkeypatch, tmp_path):
    import huggingface_hub

    requests = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: requests.append(kwargs))
    monkeypatch.setenv("VTG_FA3_KERNEL_DIR", str(tmp_path))
    monkeypatch.setattr(fb, "fa3_variant", lambda: "torch28-cxx11-cu128-x86_64-linux")
    monkeypatch.setattr(fb, "_load_fa3", lambda: (len, str(tmp_path)))
    monkeypatch.setattr(fb, "load_varlen_fa3", lambda: len)
    result = prepare_fa3.prepare(download=True)
    assert len(result["interfaces"]) == 2
    assert requests == [dict(repo_id="kernels-community/flash-attn3",
                             revision="e29f138fc363b396e5d2706c8a5f6fa7d36f41e0",
                             local_dir=tmp_path, allow_patterns=["build/torch28-cxx11-cu128-x86_64-linux/*"])]
    monkeypatch.setattr(fb, "load_varlen_fa3", lambda: None)
    with pytest.raises(RuntimeError, match="variable-length"):
        prepare_fa3.prepare()


def test_usage_is_instance_local_and_does_not_change_state_dict():
    a, b = (torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)) for _ in range(2))
    state = {name: value.clone() for name, value in a.state_dict().items()}

    def wrap(lm):
        return SimpleNamespace(backbone=SimpleNamespace(model=SimpleNamespace(language_model=lm)))

    assert fb.attention_counts(wrap(a)) is None
    fb.track_attention(a, torch.nn.Linear)
    fb.track_attention(b, torch.nn.Linear)
    fb.record_attention(a[0], "packed_varlen")
    fb.record_attention(a[1], "regular")
    fb.record_attention(a[1], "regular")
    cpu_fallback = fb.make_attention(None, lambda *args, **kwargs: "original", torch.nn.Linear)
    q = torch.zeros(1, 1, 1, 2)
    assert cpu_fallback(a[0], q, q, q, None) == "original"
    assert fb.attention_counts(wrap(a)) == {"packed_varlen": 1, "regular": 2, "fallback": 1}
    assert sum(fb.attention_counts(wrap(b)).values()) == 0
    torch.testing.assert_close(state, a.state_dict(), rtol=0, atol=0)


def test_auto_hopper_and_explicit_sdpa(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    assert fb.resolve_kind("auto", "cuda") == "fa3"
    assert fb.resolve_kind("sdpa", "cuda") is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    assert fb.resolve_kind("auto", "cuda") == "fa2"


def test_auto_training_selects_one_available_kernel_for_all_ranks(monkeypatch):
    loaded = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (device, 0))
    monkeypatch.setattr(fb, "_load", loaded.append)
    assert fb.training_attention("auto", [9, 9]) == "fa3"
    assert fb.training_attention("auto", [8, 8]) == "fa2"
    assert fb.training_attention("auto", [8, 9]) == "sdpa"
    assert fb.training_attention("auto", [10]) == "sdpa"
    assert loaded == ["fa3", "fa2"]


def test_only_auto_falls_back_when_kernel_is_missing(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("VTG_FA3_KERNEL_DIR", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    assert fb.training_attention("auto", [0]) == "sdpa"
    assert "FA3 unavailable" in caplog.text
    assert fb.training_attention("fa3", [0]) == "fa3"
    assert fb.training_attention("sdpa", [0]) == "sdpa"


def test_worker_keeps_cache_and_kernel_paths_from_the_callers_directory(monkeypatch, tmp_path):
    from huggingface_hub import constants

    from vlm_grounding.models.gam.common import child_env

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", "hub")
    monkeypatch.setenv("VTG_FA3_KERNEL_DIR", "kernels/flash-attn3")
    env = child_env()
    assert env["HF_HUB_CACHE"] == str(tmp_path / "hub")
    assert env["VTG_FA3_KERNEL_DIR"] == str(tmp_path / "kernels/flash-attn3")
