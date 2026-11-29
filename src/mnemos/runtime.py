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
import gc
import signal
import sys
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType, TracebackType

    import torch


class SignalInterrupt(KeyboardInterrupt):
    """KeyboardInterrupt subclass carrying the POSIX signal number that triggered teardown."""

    def __init__(self, signum: int) -> None:
        self.signum = int(signum)
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = f"SIG({signum})"
        super().__init__(f"Interrupted by {name}")


def _tpu_module(torch_mod: Any) -> Any | None:
    tpu_mod = getattr(torch_mod, "tpu", None)
    if tpu_mod is None:
        return None
    is_avail = getattr(tpu_mod, "is_available", None)
    if callable(is_avail) and is_avail():
        return tpu_mod
    return None


def release_device_memory(
    device: torch.device | str | None = None,
    *,
    destroy_dist: bool = False,
) -> None:
    """Immediately collect Python cycles and release CUDA / TorchTPU / distributed allocations."""
    gc.collect()

    if "torch" not in sys.modules:
        return

    import torch

    target_type = torch.device(device).type if device is not None else None

    if (target_type in (None, "cuda")) and torch.cuda.is_available() and torch.cuda.is_initialized():
        with contextlib.suppress(Exception):
            if target_type == "cuda" and device is not None:
                torch.cuda.synchronize(device)
            else:
                torch.cuda.synchronize()
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
        with contextlib.suppress(Exception):
            torch.cuda.ipc_collect()

    if target_type in (None, "tpu"):
        tpu_mod = _tpu_module(torch)
        if tpu_mod is not None:
            for attr in ("synchronize", "empty_cache"):
                fn = getattr(tpu_mod, attr, None)
                if callable(fn):
                    with contextlib.suppress(Exception):
                        fn()

    if destroy_dist:
        dist = getattr(torch, "distributed", None)
        if (
            dist is not None
            and callable(getattr(dist, "is_available", None))
            and dist.is_available()
            and callable(getattr(dist, "is_initialized", None))
            and dist.is_initialized()
        ):
            with contextlib.suppress(Exception):
                dist.destroy_process_group()


def terminate_process(proc: Any, *, timeout: float = 2.0) -> None:
    """Stop a multiprocessing.Process or subprocess.Popen within a bounded timeout."""
    if proc is None:
        return

    wait_s = max(0.05, float(timeout))
    is_mp = callable(getattr(proc, "is_alive", None))

    try:
        if is_mp:
            if not proc.is_alive():
                return
            proc.join(timeout=min(0.25, wait_s))
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=wait_s)
            if proc.is_alive() and callable(getattr(proc, "kill", None)):
                proc.kill()
                proc.join(timeout=1.0)
        else:
            poll = getattr(proc, "poll", None)
            if callable(poll) and poll() is not None:
                return
            proc.terminate()
            wait_fn = getattr(proc, "wait", None)
            if callable(wait_fn):
                try:
                    wait_fn(timeout=wait_s)
                except Exception:
                    if callable(getattr(proc, "kill", None)):
                        proc.kill()
                        wait_fn(timeout=1.0)
    except Exception:
        pass
    finally:
        close_fn = getattr(proc, "close", None)
        if callable(close_fn):
            with contextlib.suppress(Exception):
                close_fn()


class ResourceScope:
    """Deterministic LIFO resource & signal coordinator for training, eval, sharding, and GUI runs.

    Installs SIGINT/SIGTERM handlers on the main thread so interrupts unwind immediately through
    registered cleanup callbacks, then collects Python garbage and frees accelerator allocations.
    """

    def __init__(
        self,
        *,
        device: torch.device | str | None = None,
        install_signals: bool = True,
        destroy_dist_on_exit: bool = False,
    ) -> None:
        self.device = device
        self.install_signals = install_signals
        self.destroy_dist_on_exit = destroy_dist_on_exit
        self.stop_requested = threading.Event()
        self.signal_received: int | None = None

        self._callbacks: list[Callable[[], Any]] = []
        self._prev_handlers: dict[int, Any] = {}
        self._closed = False

    def register(self, callback: Callable[[], Any]) -> Callable[[], Any]:
        """Register a teardown callback executed in LIFO order on scope exit."""
        self._callbacks.append(callback)
        return callback

    def register_process(self, proc: Any, *, timeout: float = 2.0) -> Any:
        """Register a child process for bounded terminate/kill teardown on exit."""
        self.register(lambda: terminate_process(proc, timeout=timeout))
        return proc

    def _handle_signal(self, signum: int, _frame: FrameType | None) -> None:
        if self.stop_requested.is_set():
            return
        self.signal_received = signum
        self.stop_requested.set()
        # Restore default handler so a second signal terminates immediately if stuck in C/I/O,
        # without raising exceptions inside C++/Qt signal-wakeup slots (_may_clear_sock).
        with contextlib.suppress(OSError, RuntimeError, ValueError):
            signal.signal(signum, signal.SIG_DFL)

    def raise_if_stopped(self) -> None:
        """Raise `SignalInterrupt` at a safe Python checkpoint if a stop signal was received."""
        if self.stop_requested.is_set():
            signum = self.signal_received if self.signal_received is not None else int(signal.SIGINT)
            raise SignalInterrupt(signum)

    def reset_signal_state(self) -> None:
        """Clear a handled stop flag and re-arm this scope's signal handlers."""
        self.stop_requested.clear()
        self.signal_received = None
        if self.install_signals and threading.current_thread() is threading.main_thread():
            for sig in self._prev_handlers:
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    signal.signal(sig, self._handle_signal)

    def __enter__(self) -> ResourceScope:
        if self.install_signals and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    self._prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, self._handle_signal)
        return self

    def close(self) -> None:
        """Execute all registered cleanups in LIFO order and release accelerator memory."""
        if self._closed:
            return
        self._closed = True

        try:
            while self._callbacks:
                cb = self._callbacks.pop()
                with contextlib.suppress(Exception):
                    cb()
        finally:
            for sig, prev in self._prev_handlers.items():
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    signal.signal(sig, prev)
            self._prev_handlers.clear()
            release_device_memory(self.device, destroy_dist=self.destroy_dist_on_exit)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
