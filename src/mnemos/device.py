"""
Copyright [2026] [Yash Verma]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

from __future__ import annotations

import importlib.util
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import torch

from mnemos.runtime import release_device_memory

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
    torch_tpu_states: tuple[torch.Tensor, ...] = ()


def is_tpu_available() -> bool:
    """Return True when the TorchTPU PrivateUse1 backend is loaded and active."""
    tpu_mod = getattr(torch, "tpu", None)
    return bool(tpu_mod is not None and callable(getattr(tpu_mod, "is_available", None)) and tpu_mod.is_available())


def is_fla_available() -> bool:
    """Return True when `fla` (fla-core) and `triton` are importable for fused GPU kernels."""
    return (
        importlib.util.find_spec("fla") is not None
        and importlib.util.find_spec("triton") is not None
    )


def _validate_backend(backend: str, raw_choice: object) -> None:
    if backend not in SUPPORTED_BACKENDS:
        msg = f"Unsupported device '{raw_choice}'. Expected one of {sorted(SUPPORTED_BACKENDS)}."
        raise ValueError(msg)
    if backend == "cuda" and not torch.cuda.is_available():
        msg = f"Requested device '{raw_choice}', but CUDA is not available."
        raise RuntimeError(msg)
    if backend == "tpu" and not is_tpu_available():
        msg = f"Requested device '{raw_choice}', but TorchTPU is not available."
        raise RuntimeError(msg)


def get_device(preferred: str | torch.device | None = None) -> torch.device:
    """Resolve execution device: arg -> MNEMOS_DEVICE -> tpu -> cuda -> cpu."""
    if preferred is not None and not isinstance(preferred, str):
        _validate_backend(preferred.type, preferred)
        return preferred

    choice = (preferred or os.environ.get("MNEMOS_DEVICE", "")).strip().lower()
    if choice:
        backend = choice.split(":", maxsplit=1)[0]
        _validate_backend(backend, choice)
        return torch.device(choice)

    if is_tpu_available():
        return torch.device("tpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def probe_device(preferred: str | torch.device | None = None) -> DeviceSpec:
    """Probe and freeze device capabilities once to avoid runtime overhead in hot loops."""
    device = get_device(preferred)
    backend: BackendType = device.type  # type: ignore[assignment]

    if backend == "cuda":
        major, _minor = torch.cuda.get_device_capability(device)
        supports_bf16 = bool(torch.cuda.is_bf16_supported())
        supports_tf32 = major >= 8  # Ampere (sm_80) and newer
        supports_fla = is_fla_available()
    elif backend == "tpu":
        supports_bf16 = True  # TPUs execute matrix multiplications natively in bf16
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
        torch.set_float32_matmul_precision("high" if use_tf32 else "highest")
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "tf32" if use_tf32 else "ieee"
            if torch.backends.cudnn.is_available():
                conv_mod = getattr(torch.backends.cudnn, "conv", None)
                if conv_mod is not None and hasattr(conv_mod, "fp32_precision"):
                    conv_mod.fp32_precision = "tf32" if use_tf32 else "ieee"
        else:
            torch.backends.cuda.matmul.allow_tf32 = use_tf32
            if torch.backends.cudnn.is_available():
                torch.backends.cudnn.allow_tf32 = use_tf32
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
    if is_tpu_available():
        tpu_mod = getattr(torch, "tpu", None)
        for fn_name in ("manual_seed_all", "manual_seed"):
            fn = getattr(tpu_mod, fn_name, None)
            if callable(fn):
                fn(seed)
                break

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
    """Capture full RNG state for exact checkpoint resume without initializing idle CUDA contexts."""
    cuda_states = (
        tuple(s.clone() for s in torch.cuda.get_rng_state_all())
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else ()
    )
    tpu_states: tuple[torch.Tensor, ...] = ()
    if is_tpu_available():
        tpu_mod = getattr(torch, "tpu", None)
        get_all: Any = getattr(tpu_mod, "get_rng_state_all", None)
        if callable(get_all):
            raw_tpu_states: Any = get_all()
            tpu_states = tuple(s.cpu().clone() for s in raw_tpu_states)

    return RNGState(
        python_state=random.getstate(),
        numpy_bitgen_state=np_rng.bit_generator.state if np_rng is not None else None,
        torch_cpu_state=torch.get_rng_state().clone(),
        torch_cuda_states=cuda_states,
        torch_tpu_states=tpu_states,
    )


def restore_rng_state(
    state: RNGState,
    np_rng: np.random.Generator | None = None,
) -> None:
    """Restore a previously captured RNG snapshot."""
    random.setstate(state.python_state)
    if np_rng is not None and state.numpy_bitgen_state is not None:
        np_rng.bit_generator.state = dict(state.numpy_bitgen_state)

    torch.set_rng_state(state.torch_cpu_state.clone())
    if state.torch_cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.clone() for s in state.torch_cuda_states])
    if state.torch_tpu_states and is_tpu_available():
        tpu_mod = getattr(torch, "tpu", None)
        set_all = getattr(tpu_mod, "set_rng_state_all", None)
        if callable(set_all):
            set_all([s.clone() for s in state.torch_tpu_states])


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
        return cast(
            "F",
            torch.compile(
                fn,
                backend="tpu",
                fullgraph=fullgraph,
                dynamic=dynamic,
            ),
        )

    return cast(
        "F",
        torch.compile(
            fn,
            fullgraph=fullgraph,
            dynamic=dynamic,
        ),
    )


def sync_device(device: torch.device) -> None:
    """Synchronize the active accelerator outside hot training steps (e.g., benchmarking)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "tpu":
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and callable(getattr(tpu_mod, "synchronize", None)):
            tpu_mod.synchronize()


__all__ = [
    "SUPPORTED_BACKENDS",
    "BackendType",
    "DeviceSpec",
    "RNGState",
    "autocast_ctx",
    "capture_rng_state",
    "compile_step",
    "configure_backend",
    "get_device",
    "is_fla_available",
    "is_tpu_available",
    "probe_device",
    "release_device_memory",
    "restore_rng_state",
    "seed_everything",
    "sync_device",
]
