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


BackendType = Literal["cuda"]
SUPPORTED_BACKENDS: frozenset[str] = frozenset(["cuda"])


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    """Immutable CUDA capability snapshot computed once at startup."""

    device: torch.device
    backend: BackendType
    supports_bf16: bool
    supports_fp16: bool
    supports_tf32: bool
    supports_sdpa_flash: bool = False
    supports_sdpa_mem_efficient: bool = False

    @property
    def amp_dtype(self) -> torch.dtype:
        if self.supports_bf16:
            return torch.bfloat16
        if self.supports_fp16:
            return torch.float16
        return torch.float32

    @property
    def needs_grad_scaler(self) -> bool:
        return self.amp_dtype == torch.float16


@dataclass(frozen=True, slots=True)
class RNGState:
    """Complete RNG snapshot for bit-exact checkpoint resume."""

    python_state: tuple[Any, ...]
    numpy_bitgen_state: dict[str, Any] | Mapping[str, Any] | None
    torch_cpu_state: torch.Tensor
    torch_cuda_states: tuple[torch.Tensor, ...]


def _validate_backend(backend: str, raw_choice: object) -> None:
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported device '{raw_choice}'. MNEMOS requires CUDA.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by MNEMOS, but torch.cuda.is_available() is False.")


def _resolve_cuda_local_device() -> torch.device:
    raw_local = os.environ.get("LOCAL_RANK", "").strip()
    if raw_local:
        local_rank = int(raw_local)
        count = torch.cuda.device_count()
        if 0 <= local_rank < count:
            return torch.device(f"cuda:{local_rank}")
    return torch.device("cuda")


def get_device(preferred: str | torch.device | None = None) -> torch.device:
    """Resolve CUDA execution device: arg -> MNEMOS_DEVICE -> LOCAL_RANK/cuda. Fails fast without CUDA."""
    if preferred is not None and not isinstance(preferred, str):
        _validate_backend(preferred.type, preferred)
        return preferred

    choice = (preferred or os.environ.get("MNEMOS_DEVICE", "")).strip().lower()
    if choice and choice != "auto":
        backend = choice.split(":", maxsplit=1)[0]
        _validate_backend(backend, choice)
        if choice == "cuda" and "LOCAL_RANK" in os.environ:
            return _resolve_cuda_local_device()
        return torch.device(choice)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by MNEMOS, but torch.cuda.is_available() is False.")
    return _resolve_cuda_local_device()


def probe_device(preferred: str | torch.device | None = None) -> DeviceSpec:
    """Probe and freeze CUDA capabilities once at startup."""
    device = get_device(preferred)
    major, _minor = torch.cuda.get_device_capability(device)
    return DeviceSpec(
        device=device,
        backend="cuda",
        supports_bf16=bool(torch.cuda.is_bf16_supported()),
        supports_fp16=major >= 7,
        supports_tf32=major >= 8,
        supports_sdpa_flash=major >= 8 and bool(torch.backends.cuda.flash_sdp_enabled()),
        supports_sdpa_mem_efficient=major >= 7 and bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
    )


def configure_backend(spec: DeviceSpec, *, allow_tf32: bool = True) -> None:
    """Configure CUDA TensorCore math precision."""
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


def seed_everything(seed: int, *, deterministic: bool = True) -> np.random.Generator:
    """Seed Python, PyTorch CUDA/CPU, and NumPy RNGs."""
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")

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
    """Capture Python, NumPy, CPU, and CUDA RNG states for exact resume."""
    cuda_states = (
        tuple(s.clone() for s in torch.cuda.get_rng_state_all())
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else ()
    )
    return RNGState(
        python_state=random.getstate(),
        numpy_bitgen_state=np_rng.bit_generator.state if np_rng is not None else None,
        torch_cpu_state=torch.get_rng_state().clone(),
        torch_cuda_states=cuda_states,
    )


def restore_rng_state(state: RNGState, np_rng: np.random.Generator | None = None) -> None:
    """Restore a previously captured RNG snapshot."""
    random.setstate(state.python_state)
    if np_rng is not None and state.numpy_bitgen_state is not None:
        np_rng.bit_generator.state = dict(state.numpy_bitgen_state)

    torch.set_rng_state(state.torch_cpu_state.clone())
    if state.torch_cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.clone() for s in state.torch_cuda_states])


def autocast_ctx(
    spec: DeviceSpec,
    dtype: torch.dtype | None = None,
    *,
    enabled: bool = True,
) -> AbstractContextManager[Any]:
    """Return a CUDA autocast context or no-op when disabled / fp32."""
    target_dtype = spec.amp_dtype if dtype is None else dtype
    if not enabled or target_dtype == torch.float32:
        return nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=target_dtype, enabled=True)


def compile_step[F: Callable[..., Any]](
    fn: F,
    spec: DeviceSpec,
    *,
    enable: bool = True,
    fullgraph: bool = True,
    dynamic: bool = False,
    mode: str | None = None,
) -> F:
    """Compile a CUDA step directly via `torch.compile` with static-shape discipline."""
    _ = spec
    if not enable:
        return fn
    if mode is not None:
        return cast("F", torch.compile(fn, fullgraph=fullgraph, dynamic=dynamic, mode=mode))
    return cast("F", torch.compile(fn, fullgraph=fullgraph, dynamic=dynamic))


def sync_device(device: torch.device) -> None:
    """Synchronize the CUDA stream outside hot loops."""
    torch.cuda.synchronize(device)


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
    "probe_device",
    "release_device_memory",
    "restore_rng_state",
    "seed_everything",
    "sync_device",
]
