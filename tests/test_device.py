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
    monkeypatch.setenv("MNEMOS_DEVICE", "cpu")
    assert get_device() == torch.device("cpu")
    assert get_device("cpu") == torch.device("cpu")


@pytest.mark.eng
def test_get_device_rejects_invalid_and_missing_backends(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("mnemos.device.is_tpu_available", lambda: False)

    with pytest.raises(ValueError, match="Unsupported device"):
        get_device("mps")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        get_device("cuda")
    with pytest.raises(RuntimeError, match="TorchTPU is not available"):
        get_device("tpu")


@pytest.mark.eng
def test_rng_capture_and_restore_is_bit_exact() -> None:
    np_rng = seed_everything(123, deterministic=True)
    snap = capture_rng_state(np_rng)

    expected_py = random.random()
    expected_np = np_rng.standard_normal(8)
    expected_t = torch.randn(8, 8)

    # Advance all RNGs further, then restore
    _ = np_rng.standard_normal(100)
    _ = torch.randn(100)
    restore_rng_state(snap, np_rng)

    assert random.random() == expected_py
    assert np.array_equal(np_rng.standard_normal(8), expected_np)
    assert torch.equal(torch.randn(8, 8), expected_t)


@pytest.mark.eng
def test_seed_everything_rejects_negative_seed() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        seed_everything(-5)


@pytest.mark.eng
def test_autocast_ctx_bf16_and_f32_noop() -> None:
    spec = probe_device("cpu")
    x = torch.randn(4, 4, dtype=torch.float32)

    with autocast_ctx(spec, dtype=torch.bfloat16, enabled=True):
        y = x @ x.T
    assert y.dtype == torch.bfloat16

    with autocast_ctx(spec, dtype=torch.float32, enabled=True):
        z = x @ x.T
    assert z.dtype == torch.float32


@pytest.mark.eng
def test_compile_step_enforces_static_fullgraph_per_backend(monkeypatch: MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    def fake_compile(fn: object, **kwargs: object) -> object:
        calls.append(kwargs)
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)

    def step(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    cpu_spec = DeviceSpec(torch.device("cpu"), "cpu", True, False, False)
    cuda_spec = DeviceSpec(torch.device("cuda"), "cuda", True, True, True)

    assert compile_step(step, cpu_spec) is step
    assert calls == []

    compile_step(step, cuda_spec)
    assert calls[-1] == {"fullgraph": True, "dynamic": False}

    assert len(calls)
