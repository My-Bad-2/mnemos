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

import importlib
from typing import TYPE_CHECKING, Any

from mnemos.runtime.limits import (
    ContainerLimits,
    available_memory_bytes,
    can_pin_host_bytes,
    effective_cpu_count,
    probe_container_limits,
    recommend_dataloader_workers,
    shm_free_bytes,
)
from mnemos.runtime.scope import (
    ResourceScope,
    SignalInterrupt,
    release_device_memory,
    terminate_process,
)

if TYPE_CHECKING:
    from mnemos.runtime.distributed import DistContext, init_distributed, unwrap_model

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DistContext": ("mnemos.runtime.distributed", "DistContext"),
    "init_distributed": ("mnemos.runtime.distributed", "init_distributed"),
    "unwrap_model": ("mnemos.runtime.distributed", "unwrap_model"),
}

__all__ = [
    "ContainerLimits",
    "DistContext",
    "ResourceScope",
    "SignalInterrupt",
    "available_memory_bytes",
    "can_pin_host_bytes",
    "effective_cpu_count",
    "init_distributed",
    "probe_container_limits",
    "recommend_dataloader_workers",
    "release_device_memory",
    "shm_free_bytes",
    "terminate_process",
    "unwrap_model",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
