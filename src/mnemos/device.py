"""
Copyright [2026] [Yash Verms]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
"""

from __future__ import annotations

import importlib.util
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from contextlib import AbstractContextManager


BackendType = Literal["cpu", "cuda", "tpu"]
SUPPORTED_BACKENDS: frozenset[str] = frozenset(["cpu", "cuda", "tpu"])


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    """Immutable hardware capability snapshot computed once at startup."""

    device: torch.device
    backend: BackendType
    supports_bf16: bool
    supports_tf32: bool
    supports_fla: bool

    @property
    def amp_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.supports_bf16 else torch.float32


@dataclass(frozen=True, slots=True)
class RNGState:
    """Complete RNG snapshot for bit-exact checkpoint resume."""

    python_state: tuple[Any, ...]
    numpy_bitgen_state: dict[str, Any] | Mapping[str, Any] | None
    torch_cpu_state: torch.Tensor
    torch_cuda_states: tuple[torch.Tensor, ...]


def is_tpu_available() -> bool:
    """Return True when the TorchTPU PrivateUse1 backend is loaded and active."""
    tpu_mod = getattr(torch, "tpu", None)
    return bool(tpu_mod is not None and callable(tpu_mod.is_available) and tpu_mod.is_available())


def is_fla_available() -> bool:
    """Return True when `fla` (fla-core) and `triton` are importable for fused GPU kernels."""
    return (
        importlib.util.find_spec("fla") is not None
        and importlib.util.find_spec("triton") is not None
    )


def get_device(preferred: str | None = None) -> torch.device:
    """Resolve execution device: arg -> MNEMOS_DEVICE -> tpu -> cuda -> cpu."""
    choice = (preferred or os.environ.get("MNEMOS_DEVICE", "")).strip().lower()
    if choice:
        backend = choice.split(":", maxsplit=1)[0]
        if backend not in SUPPORTED_BACKENDS:
            msg = f"Unsupported device '{choice}'. Expected one of {sorted(SUPPORTED_BACKENDS)}."
            raise ValueError(msg)
        if backend == "cuda" and not torch.cuda.is_available():
            msg = f"Requested device '{choice}', but CUDA is not available."
            raise RuntimeError(msg)
        if backend == "tpu" and not is_tpu_available():
            msg = f"Requested device '{choice}', but TorchTPU is not available."
            raise RuntimeError(msg)
        return torch.device(choice)

    if is_tpu_available():
        return torch.device("tpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def probe_device(preferred: str | torch.device | None = None) -> DeviceSpec:
    """Probe and freeze device capabilities once to avoid runtime overhead in hot loops."""
    device = preferred if isinstance(preferred, torch.device) else get_device(preferred)
    backend: BackendType = device.type  # type: ignore[assignment]

    if backend == "cuda":
        major, _minor = torch.cuda.get_device_capability(device)
        supports_bf16 = bool(torch.cuda.is_bf16_supported())
        supports_tf32 = major >= 8  # Ampere (sm_80) and newer
        supports_fla = is_fla_available()
    elif backend == "tpu":
        supports_bf16 = False
        supports_tf32 = False
        supports_fla = False  # Triton FLA kernels are GPU-only; TPU uses compiled composite ops
    else:
        supports_bf16 = True  # PyTorch CPU supports bf16 matmul/autocast
        supports_tf32 = False
        supports_fla = False

    return DeviceSpec(
        device=device,
        backend=backend,
        supports_bf16=supports_bf16,
        supports_tf32=supports_tf32,
        supports_fla=supports_fla,
    )


def configure_backend(
    spec: DeviceSpec,
    *,
    allow_tf32: bool = True,
    tpu_cache_dir: str = "/tmp/mnemos_tpu_cache",
) -> None:
    """Configure accelerator math precision and persistent compilation caches."""
    if spec.backend == "cuda":
        use_tf32 = allow_tf32 and spec.supports_tf32
        torch.backends.cuda.matmul.allow_tf32 = use_tf32

        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.allow_tf32 = use_tf32

        torch.set_float32_matmul_precision("high" if use_tf32 else "highest")
    elif spec.backend == "tpu":
        os.environ.setdefault("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", tpu_cache_dir)


def seed_everything(seed: int, *, deterministic: bool = True) -> np.random.Generator:
    """Seed Python and PyTorch RNGs, return a seeded NumPy Generator, and set determinism."""
    if seed < 0:
        msg = f"Seed must be non-negative, got {seed}."
        raise ValueError(msg)

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=False)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    else:
        torch.use_deterministic_algorithms(False)

    return np.random.default_rng(seed)


def capture_rng_state(np_rng: np.random.Generator | None = None) -> RNGState:
    """Capture full RNG state for exact checkpoint resume."""
    cuda_states = tuple(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else ()
    return RNGState(
        python_state=random.getstate(),
        numpy_bitgen_state=np_rng.bit_generator.state if np_rng is not None else None,
        torch_cpu_state=torch.get_rng_state().clone(),
        torch_cuda_states=tuple(s.clone() for s in cuda_states),
    )


def restore_rng_state(
    state: RNGState,
    np_rng: np.random.Generator | None = None,
) -> None:
    """Restore a previously captured RNG snapshot."""
    random.setstate(state.python_state)
    if np_rng is not None and state.numpy_bitgen_state is not None:
        np_rng.bit_generator.state = state.numpy_bitgen_state

    torch.set_rng_state(state.torch_cpu_state.clone())
    if state.torch_cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.clone() for s in state.torch_cuda_states])


def autocast_ctx(
    spec: DeviceSpec,
    dtype: torch.dtype | None = None,
    *,
    enabled: bool = True,
) -> AbstractContextManager[Any]:
    """Return a unified autocast context; skips overhead when disabled or f32."""
    target_dtype = spec.amp_dtype if dtype is None else dtype
    if not enabled or target_dtype == torch.float32:
        return nullcontext()

    return torch.amp.autocast(device_type=spec.backend, dtype=target_dtype, enabled=True)


def compile_step[F: Callable[..., Any]](
    fn: F,
    spec: DeviceSpec,
    *,
    enable: bool = True,
    fullgraph: bool = True,
    dynamic: bool = False,
) -> F:
    """Compile a step with static-shape discipline (fullgraph=True, dynamic=False by default)."""
    if not enable or spec.backend == "cpu":
        return fn

    if spec.backend == "tpu":
        return torch.compile(
            fn,
            backend="tpu",
            fullgraph=fullgraph,
            dynamic=dynamic,
        )

    return torch.compile(
        fn,
        fullgraph=fullgraph,
        dynamic=dynamic,
    )


def sync_device(device: torch.device) -> None:
    """Synchronize the active accelerator outside hot training steps (e.g., benchmarking)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "tpu":
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and callable(getattr(tpu_mod, "synchronize", None)):
            tpu_mod.synchronize()
