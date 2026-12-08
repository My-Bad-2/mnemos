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

import contextlib
import signal
import threading
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import FrameType, TracebackType


def make_prng_key(seed: int) -> jax.Array:
    """Create a deterministic typed JAX PRNG key from an integer seed."""
    return jax.random.key(seed)


def split_key(key: jax.Array, num: int = 2) -> tuple[jax.Array, ...]:
    """Split a JAX PRNG key into a Python tuple of ``num`` subkeys."""
    if num < 1:
        raise ValueError(f"num must be >= 1, got {num}")
    split = jax.random.split(key, num)
    return tuple(split[i] for i in range(num))


def capture_prng_state(key: jax.Array) -> dict[str, Any]:
    """Serialize a JAX typed PRNG key into a msgpack/JSON-safe dictionary."""
    impl = str(jax.random.key_impl(key))
    key_bits = np.asarray(jax.random.key_data(key), dtype=np.uint32)
    return {
        "impl": impl,
        "shape": [int(dim) for dim in key_bits.shape],
        "data": [int(val) for val in key_bits.ravel()],
    }


def restore_prng_state(state: Mapping[str, Any]) -> jax.Array:
    """Restore a JAX typed PRNG key from ``capture_prng_state`` output."""
    impl = str(state["impl"])
    shape = tuple(int(dim) for dim in state["shape"])
    data = np.asarray(state["data"], dtype=np.uint32).reshape(shape)
    return jax.random.wrap_key_data(jnp.asarray(data, dtype=jnp.uint32), impl=impl)


class ResourceScope:
    """Context manager handling SIGINT/SIGTERM graceful shutdown and JAX cache cleanup."""

    def __init__(self, *, clear_caches_on_exit: bool = True) -> None:
        self._clear_caches_on_exit = clear_caches_on_exit
        self._cleanups: list[Callable[[], None]] = []
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None
        self._installed_signals = False
        self.interrupted: bool = False
        self.received_signal: int | None = None

    def register_cleanup(self, fn: Callable[[], None]) -> None:
        """Register a callback executed in LIFO order when exiting the scope."""
        self._cleanups.append(fn)

    def _on_signal(self, signum: int, _frame: FrameType | None) -> None:
        self.interrupted = True
        self.received_signal = signum

    def __enter__(self) -> ResourceScope:
        if threading.current_thread() is threading.main_thread():
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, self._on_signal)
            signal.signal(signal.SIGTERM, self._on_signal)
            self._installed_signals = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        try:
            while self._cleanups:
                fn = self._cleanups.pop()
                with contextlib.suppress(Exception):
                    fn()
            if self._clear_caches_on_exit:
                jax.clear_caches()
        finally:
            if self._installed_signals:
                signal.signal(signal.SIGINT, self._prev_sigint)
                signal.signal(signal.SIGTERM, self._prev_sigterm)
                self._installed_signals = False
        return False
