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
import math
import os
from dataclasses import dataclass
from pathlib import Path

_UNBOUNDED_SENTINEL: int = 1 << 60


@dataclass(frozen=True, slots=True)
class ContainerLimits:
    """Snapshot of host and cgroup CPU, memory, and `/dev/shm` resource quotas."""

    cpu_quota: int
    memory_limit_bytes: int | None
    memory_available_bytes: int | None
    shm_free_bytes: int | None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _parse_int(raw: str | None) -> int | None:
    if not raw or raw == "max":
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val


def _affinity_cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):
        with contextlib.suppress(OSError):
            cpus = len(os.sched_getaffinity(0))
            if cpus >= 1:
                return cpus
    return max(1, os.cpu_count() or 1)


def _probe_cgroup_cpus(cgroup_root: Path) -> int | None:
    # cgroup v2: cpu.max -> "<quota> <period>" or "max <period>"
    raw_v2 = _read_text(cgroup_root / "cpu.max")
    if raw_v2:
        parts = raw_v2.split()
        if len(parts) == 2 and parts[0] != "max":
            quota = _parse_int(parts[0])
            period = _parse_int(parts[1])
            if quota is not None and period is not None and quota > 0 and period > 0:
                return max(1, math.ceil(quota / period))

    # cgroup v1: cpu/cpu.cfs_quota_us & cpu/cpu.cfs_period_us
    quota_v1 = _parse_int(_read_text(cgroup_root / "cpu" / "cpu.cfs_quota_us"))
    period_v1 = _parse_int(_read_text(cgroup_root / "cpu" / "cpu.cfs_period_us"))
    if quota_v1 is not None and period_v1 is not None and quota_v1 > 0 and period_v1 > 0:
        return max(1, math.ceil(quota_v1 / period_v1))

    return None


def _probe_cgroup_memory(cgroup_root: Path) -> tuple[int | None, int | None]:
    # cgroup v2: memory.max & memory.current
    limit_v2 = _parse_int(_read_text(cgroup_root / "memory.max"))
    if limit_v2 is not None and 0 < limit_v2 < _UNBOUNDED_SENTINEL:
        cur_v2 = _parse_int(_read_text(cgroup_root / "memory.current")) or 0
        return limit_v2, max(0, limit_v2 - cur_v2)

    # cgroup v1: memory/memory.limit_in_bytes & memory/memory.usage_in_bytes
    limit_v1 = _parse_int(_read_text(cgroup_root / "memory" / "memory.limit_in_bytes"))
    if limit_v1 is not None and 0 < limit_v1 < _UNBOUNDED_SENTINEL:
        usage_v1 = _parse_int(_read_text(cgroup_root / "memory" / "memory.usage_in_bytes")) or 0
        return limit_v1, max(0, limit_v1 - usage_v1)

    return None, None


def _probe_proc_mem_available(proc_meminfo: Path) -> int | None:
    raw = _read_text(proc_meminfo)
    if not raw:
        return None
    for line in raw.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                kb = _parse_int(parts[1])
                if kb is not None and kb >= 0:
                    return kb * 1024
    return None


def _probe_shm_free(shm_path: Path) -> int | None:
    if not shm_path.exists():
        return None
    try:
        st = os.statvfs(shm_path)
    except OSError:
        return None
    return max(0, int(st.f_bavail) * int(st.f_frsize))


def probe_container_limits(
    *,
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    proc_meminfo: Path = Path("/proc/meminfo"),
    shm_path: Path = Path("/dev/shm"),
) -> ContainerLimits:
    """Detect effective CPU, memory, and `/dev/shm` quotas across hosts and containers."""
    affinity_cpus = _affinity_cpu_count()
    cg_cpus = _probe_cgroup_cpus(cgroup_root)
    cpu_quota = max(1, min(affinity_cpus, cg_cpus)) if cg_cpus is not None else affinity_cpus

    mem_limit, cg_avail = _probe_cgroup_memory(cgroup_root)
    proc_avail = _probe_proc_mem_available(proc_meminfo)
    if cg_avail is not None and proc_avail is not None:
        mem_avail: int | None = min(cg_avail, proc_avail)
    else:
        mem_avail = cg_avail if cg_avail is not None else proc_avail

    return ContainerLimits(
        cpu_quota=cpu_quota,
        memory_limit_bytes=mem_limit,
        memory_available_bytes=mem_avail,
        shm_free_bytes=_probe_shm_free(shm_path),
    )


def effective_cpu_count() -> int:
    """Return usable CPU core count honoring affinity masks and container cgroup quotas."""
    return probe_container_limits().cpu_quota


def available_memory_bytes() -> int | None:
    """Return available RAM in bytes considering host `/proc/meminfo` and cgroup memory caps."""
    return probe_container_limits().memory_available_bytes


def shm_free_bytes() -> int | None:
    """Return free bytes on `/dev/shm`, or `None` when unavailable."""
    return probe_container_limits().shm_free_bytes


def recommend_dataloader_workers(
    requested: int | None = None,
    *,
    max_auto_workers: int = 4,
    min_shm_bytes_per_worker: int = 64 * 1024 * 1024,
    min_ram_bytes_per_worker: int = 512 * 1024 * 1024,
    limits: ContainerLimits | None = None,
) -> int:
    """Select safe PyTorch DataLoader `num_workers` honoring CPU, RAM, and `/dev/shm` quotas."""
    if requested is not None:
        if requested < 0:
            raise ValueError(f"num_workers must be non-negative when set, got {requested}.")
        return requested

    if max_auto_workers <= 0:
        return 0

    snap = limits if limits is not None else probe_container_limits()
    cap = max(0, min(max_auto_workers, snap.cpu_quota - 1))
    if snap.shm_free_bytes is not None and min_shm_bytes_per_worker > 0:
        # Leave margin below total /dev/shm (e.g. default 64 MiB Docker shm -> 0 workers to prevent SIGBUS)
        shm_workers = max(0, (snap.shm_free_bytes - 1) // min_shm_bytes_per_worker)
        cap = min(cap, shm_workers)
    if snap.memory_available_bytes is not None and min_ram_bytes_per_worker > 0:
        ram_workers = max(0, (snap.memory_available_bytes // min_ram_bytes_per_worker) - 1)
        cap = min(cap, ram_workers)
    return cap


def can_pin_host_bytes(num_bytes: int, *, limits: ContainerLimits | None = None) -> bool:
    """Return True iff pinning `num_bytes` stays comfortably within container RAM limits."""
    if num_bytes <= 0:
        return False
    avail = (
        limits.memory_available_bytes
        if limits is not None
        else available_memory_bytes()
    )
    if avail is None:
        return True
    return (num_bytes * 4) < avail


__all__ = [
    "ContainerLimits",
    "available_memory_bytes",
    "can_pin_host_bytes",
    "effective_cpu_count",
    "probe_container_limits",
    "recommend_dataloader_workers",
    "shm_free_bytes",
]
