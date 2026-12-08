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

from typing import TYPE_CHECKING, Any, Literal

from mnemos.device import DeviceSpec, detect_device

if TYPE_CHECKING:
    from mnemos.config.engine import KernelBackend

ResolvedBackend = Literal["pallas", "xla"]
KernelTier = Literal["mosaic", "triton", "xla"]


def triton_compiler_params(
    tier: KernelTier,
    *,
    num_warps: int = 4,
    num_stages: int = 1,
) -> Any:
    """Return bounded Triton compiler params for ``sm_80..89``, or ``None`` for Mosaic/XLA."""
    if tier != "triton":
        return None
    import jax.experimental.pallas.triton as pl_triton

    return pl_triton.CompilerParams(num_warps=num_warps, num_stages=num_stages)


def resolve_kernel_tier(
    cfg_backend: KernelBackend,
    spec: DeviceSpec | None = None,
) -> KernelTier:
    """Resolve kernel tier: ``'mosaic'`` (TPU/sm_90+), ``'triton'`` (sm_80..89), or ``'xla'``."""
    resolved_spec = detect_device() if spec is None else spec
    if cfg_backend == "xla":
        return "xla"
    if resolved_spec.backend == "tpu" or resolved_spec.supports_mosaic_gpu:
        tier: KernelTier = "mosaic"
    elif resolved_spec.supports_triton:
        tier = "triton"
    else:
        tier = "xla"

    if cfg_backend == "pallas":
        if tier == "xla":
            raise RuntimeError(
                f"Requested kernel_backend='pallas', but active device "
                f"{resolved_spec.device_kind!r} ({resolved_spec.backend}, "
                f"cc={resolved_spec.compute_capability}) does not support Pallas."
            )
        return tier
    if cfg_backend == "auto":
        return tier
    raise ValueError(f"Unsupported kernel_backend: {cfg_backend!r}")


def resolve_backend(
    cfg_backend: KernelBackend,
    spec: DeviceSpec | None = None,
) -> ResolvedBackend:
    """Resolve kernel backend to ``'pallas'`` (Mosaic/Triton) or ``'xla'`` (Turing/CPU)."""
    return "xla" if resolve_kernel_tier(cfg_backend, spec) == "xla" else "pallas"
