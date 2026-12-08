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

import signal

import jax
import jax.numpy as jnp
import pytest

from mnemos.device import (
    DeviceSpec,
    default_compute_dtype,
    detect_device,
    make_mesh,
    parse_compute_capability,
    replicate_tree,
    shard_batch,
    shard_fsdp_params,
)
from mnemos.kernels.dispatch import resolve_backend, resolve_kernel_tier
from mnemos.nn.layers import Linear
from mnemos.runtime import (
    ResourceScope,
    capture_prng_state,
    make_prng_key,
    restore_prng_state,
    split_key,
)


@pytest.mark.eng
def test_parse_compute_capability_and_dispatch() -> None:
    assert parse_compute_capability("8.6") == (8, 6)
    assert parse_compute_capability("9.0") == (9, 0)
    assert parse_compute_capability((10, 0)) == (10, 0)
    assert parse_compute_capability(None) is None
    assert parse_compute_capability("invalid") is None

    turing = DeviceSpec("gpu", "T4", 1, (7, 5), False, False, False)
    ampere = DeviceSpec("gpu", "RTX 3050", 1, (8, 6), False, True, True)
    hopper = DeviceSpec("gpu", "H100", 1, (9, 0), True, True, False)
    tpu = DeviceSpec("tpu", "TPU v5e", 4, None, False, True, False)
    cpu = DeviceSpec("cpu", "cpu", 1, None, False, False, False)

    assert resolve_kernel_tier("auto", turing) == "xla"
    assert resolve_kernel_tier("auto", ampere) == "triton"
    assert resolve_kernel_tier("auto", hopper) == "mosaic"
    assert resolve_kernel_tier("auto", tpu) == "mosaic"
    assert resolve_kernel_tier("auto", cpu) == "xla"

    assert resolve_backend("auto", turing) == "xla"
    assert resolve_backend("auto", ampere) == "pallas"
    assert resolve_backend("auto", hopper) == "pallas"
    assert resolve_backend("auto", tpu) == "pallas"
    assert resolve_backend("auto", cpu) == "xla"
    assert resolve_backend("xla", hopper) == "xla"
    assert resolve_backend("pallas", ampere) == "pallas"
    assert resolve_backend("pallas", hopper) == "pallas"

    with pytest.raises(RuntimeError, match="does not support Pallas"):
        resolve_backend("pallas", turing)

    assert default_compute_dtype(ampere) == jnp.dtype(jnp.bfloat16)
    assert default_compute_dtype(tpu) == jnp.dtype(jnp.bfloat16)
    assert default_compute_dtype(turing) == jnp.dtype(jnp.float32)
    assert default_compute_dtype(cpu) == jnp.dtype(jnp.float32)


@pytest.mark.eng
def test_detect_device_and_mesh() -> None:
    spec = detect_device()
    assert spec.device_count >= 1
    assert spec.backend in ("tpu", "gpu", "cpu")

    mesh = make_mesh(fsdp_size=1)
    assert mesh.axis_names == ("dp", "fsdp")
    assert mesh.shape["fsdp"] == 1

    with pytest.raises(ValueError, match="fsdp_size must be >= 1"):
        make_mesh(fsdp_size=0)

    lin = Linear(16, 16, key=make_prng_key(1), use_bias=True, dtype=jnp.float32)
    rep = replicate_tree(lin, mesh)
    fsdp_m = shard_fsdp_params(lin, mesh)
    batch = shard_batch(jnp.ones((4, 16), dtype=jnp.float32), mesh)
    assert rep.weight.shape == (16, 16)
    assert fsdp_m.weight.shape == (16, 16)
    assert batch.shape == (4, 16)


@pytest.mark.eng
def test_prng_roundtrip_and_resource_scope() -> None:
    key = make_prng_key(2026)
    k1, k2 = split_key(key, 2)
    assert not bool(jnp.all(jax.random.key_data(k1) == jax.random.key_data(k2)))

    saved = capture_prng_state(k1)
    restored = restore_prng_state(saved)
    assert bool(jnp.all(jax.random.key_data(k1) == jax.random.key_data(restored)))
    assert bool(
        jnp.all(
            jax.random.normal(k1, (8,)) == jax.random.normal(restored, (8,))
        )
    )

    events: list[str] = []
    with ResourceScope(clear_caches_on_exit=False) as scope:
        scope.register_cleanup(lambda: events.append("first"))
        scope.register_cleanup(lambda: events.append("second"))
        scope._on_signal(signal.SIGTERM, None)
        assert scope.interrupted is True
        assert scope.received_signal == signal.SIGTERM

    assert events == ["second", "first"]
