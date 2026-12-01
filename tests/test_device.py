from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from mnemos.device import (
    DeviceSpec,
    autocast_ctx,
    capture_rng_state,
    compile_step,
    get_device,
    probe_device,
    restore_rng_state,
    seed_everything,
)

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch


@pytest.mark.eng
def test_get_device_explicit_and_env_override(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("MNEMOS_DEVICE", "cuda:0")
    assert get_device() == torch.device("cuda:0")
    assert get_device("cuda") == torch.device("cuda")


@pytest.mark.eng
def test_get_device_rejects_non_cuda_and_missing_cuda(monkeypatch: MonkeyPatch) -> None:
    for bad in ("cpu", "tpu", "mps", "xla"):
        with pytest.raises(ValueError, match="requires CUDA"):
            get_device(bad)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("MNEMOS_DEVICE", raising=False)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        get_device()
    with pytest.raises(RuntimeError, match="CUDA is required"):
        get_device("cuda")


@pytest.mark.eng
def test_rng_capture_and_restore_is_bit_exact() -> None:
    np_rng = seed_everything(123, deterministic=True)
    _ = torch.randn(4, device="cuda")  # Ensure CUDA RNG context is initialized
    snap = capture_rng_state(np_rng)

    expected_py = random.random()
    expected_np = np_rng.standard_normal(8)
    expected_t = torch.randn(8, 8)
    expected_cuda = torch.randn(8, 8, device="cuda")

    _ = np_rng.standard_normal(100)
    _ = torch.randn(100)
    _ = torch.randn(100, device="cuda")
    restore_rng_state(snap, np_rng)

    assert random.random() == expected_py
    assert np.array_equal(np_rng.standard_normal(8), expected_np)
    assert torch.equal(torch.randn(8, 8), expected_t)
    assert torch.equal(torch.randn(8, 8, device="cuda"), expected_cuda)


@pytest.mark.eng
def test_seed_everything_rejects_negative_seed() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        seed_everything(-5)


@pytest.mark.eng
def test_autocast_ctx_bf16_and_f32_noop() -> None:
    spec = probe_device("cuda")
    x = torch.randn(4, 4, device="cuda", dtype=torch.float32)

    with autocast_ctx(spec, dtype=torch.bfloat16, enabled=True):
        y = x @ x.T
    assert y.dtype == torch.bfloat16

    with autocast_ctx(spec, dtype=torch.float32, enabled=True):
        z = x @ x.T
    assert z.dtype == torch.float32


@pytest.mark.eng
def test_compile_step_enforces_static_fullgraph_on_cuda(monkeypatch: MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    def fake_compile(fn: object, **kwargs: object) -> object:
        calls.append(kwargs)
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)

    def step(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    cuda_spec = DeviceSpec(torch.device("cuda"), "cuda", True, True, True)
    assert compile_step(step, cuda_spec, enable=False) is step
    assert calls == []

    compile_step(step, cuda_spec, enable=True)
    assert calls[-1] == {"fullgraph": True, "dynamic": False}
    assert len(calls) == 1
