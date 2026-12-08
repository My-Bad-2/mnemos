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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

BackendPlatform = Literal["tpu", "gpu", "cpu"]


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    """Detected JAX execution backend and Pallas Mosaic / Triton capability summary."""

    backend: BackendPlatform
    device_kind: str
    device_count: int
    compute_capability: tuple[int, int] | None
    supports_mosaic_gpu: bool
    supports_pallas: bool
    supports_triton: bool = False


def parse_compute_capability(raw: object) -> tuple[int, int] | None:
    """Parse a CUDA compute capability value into ``(major, minor)`` or ``None``."""
    if raw is None:
        return None
    if isinstance(raw, tuple) and len(raw) == 2:
        try:
            return (int(raw[0]), int(raw[1]))
        except (TypeError, ValueError):
            return None
    if isinstance(raw, (int, float)):
        raw_str = f"{raw}"
    elif isinstance(raw, str):
        raw_str = raw.strip()
    else:
        return None
    if not raw_str:
        return None
    parts = raw_str.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return None
    return (major, minor)


def _normalize_backend(raw_platform: str) -> BackendPlatform:
    lowered = raw_platform.lower()
    if lowered in ("gpu", "cuda", "rocm"):
        return "gpu"
    if lowered == "tpu":
        return "tpu"
    return "cpu"


def detect_device() -> DeviceSpec:
    """Inspect active JAX devices and determine Mosaic TPU/GPU support."""
    devices = jax.devices()
    if not devices:
        return DeviceSpec(
            backend="cpu",
            device_kind="unknown",
            device_count=0,
            compute_capability=None,
            supports_mosaic_gpu=False,
            supports_pallas=False,
        )

    primary = devices[0]
    raw_platform = getattr(primary, "platform", jax.default_backend())
    backend = _normalize_backend(str(raw_platform))
    device_kind = str(getattr(primary, "device_kind", "unknown"))

    cc: tuple[int, int] | None = None
    if backend == "gpu":
        raw_cc = getattr(primary, "compute_capability", None)
        if callable(raw_cc):
            raw_cc = raw_cc()
        cc = parse_compute_capability(raw_cc)

    supports_mosaic_gpu = backend == "gpu" and cc is not None and cc >= (9, 0)
    supports_triton = backend == "gpu" and cc is not None and (8, 0) <= cc < (9, 0)
    supports_pallas = backend == "tpu" or supports_mosaic_gpu or supports_triton
    return DeviceSpec(
        backend=backend,
        device_kind=device_kind,
        device_count=len(devices),
        compute_capability=cc,
        supports_mosaic_gpu=supports_mosaic_gpu,
        supports_pallas=supports_pallas,
        supports_triton=supports_triton,
    )


def make_mesh(
    fsdp_size: int = 1,
    devices: Sequence[Any] | None = None,
) -> jax.sharding.Mesh:
    """Build a 2-D ``('dp', 'fsdp')`` JAX device mesh."""
    if fsdp_size < 1:
        raise ValueError(f"fsdp_size must be >= 1, got {fsdp_size}")
    devs = list(jax.devices() if devices is None else devices)
    if not devs:
        raise RuntimeError("No JAX devices available to construct Mesh.")
    if len(devs) % fsdp_size != 0:
        raise ValueError(
            f"Total devices ({len(devs)}) must be divisible by fsdp_size ({fsdp_size})"
        )
    dp_size = len(devs) // fsdp_size
    mesh_devices = np.asarray(devs, dtype=object).reshape((dp_size, fsdp_size))
    return jax.sharding.Mesh(mesh_devices, axis_names=("dp", "fsdp"))


def default_compute_dtype(spec: DeviceSpec) -> jnp.dtype:
    """Return the recommended default compute dtype for the detected hardware."""
    if spec.backend == "tpu":
        return jnp.dtype(jnp.bfloat16)
    if spec.backend == "gpu" and spec.compute_capability is not None:
        if spec.compute_capability >= (8, 0):
            return jnp.dtype(jnp.bfloat16)
        return jnp.dtype(jnp.float32)
    return jnp.dtype(jnp.float32)


def replicate_tree[T](tree: T, mesh: jax.sharding.Mesh) -> T:
    """Replicate all array leaves of an Equinox PyTree across ``mesh``."""
    replicated = NamedSharding(mesh, PartitionSpec())
    return eqx.filter_shard(tree, replicated)


def shard_batch[T](batch: T, mesh: jax.sharding.Mesh, *, dp_axis: str = "dp") -> T:
    """Shard the leading batch dimension of all array leaves along ``dp_axis``."""
    dp_sharding = NamedSharding(mesh, PartitionSpec(dp_axis))
    return eqx.filter_shard(batch, dp_sharding)


def shard_fsdp_params[T](
    model: T,
    mesh: jax.sharding.Mesh,
    *,
    fsdp_axis: str = "fsdp",
) -> T:
    """Shard 2-D+ parameter leaves along ``fsdp_axis`` when ``fsdp > 1``, else replicate."""
    fsdp_dim = int(mesh.shape.get(fsdp_axis, 1))
    replicated = NamedSharding(mesh, PartitionSpec())
    if fsdp_dim <= 1:
        return eqx.filter_shard(model, replicated)

    fsdp_2d = NamedSharding(mesh, PartitionSpec(None, fsdp_axis))

    def _pick_sharding(leaf: Any) -> NamedSharding | None:
        if not eqx.is_array(leaf):
            return None
        if leaf.ndim >= 2 and leaf.shape[1] % fsdp_dim == 0:
            return fsdp_2d
        return replicated

    shardings = jax.tree.map(_pick_sharding, model)
    return eqx.filter_shard(model, shardings)
