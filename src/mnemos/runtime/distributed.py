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
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from torch import Tensor, nn


@dataclass(slots=True)
class DistContext:
    """Single-GPU / multi-GPU DDP runtime handle driven by `RANK` / `WORLD_SIZE` / `LOCAL_RANK`."""

    enabled: bool
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    _owns_pg: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.enabled and dist.is_available() and dist.is_initialized():
            dist.barrier()

    def all_reduce_sum(self, tensor: Tensor) -> Tensor:
        if not (self.enabled and dist.is_available() and dist.is_initialized()):
            return tensor
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    def all_reduce_mean(self, tensor: Tensor) -> Tensor:
        if not (self.enabled and dist.is_available() and dist.is_initialized()):
            return tensor
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor / float(self.world_size)

    def wrap_ddp(self, model: nn.Module) -> nn.Module:
        """Wrap `model` in `DistributedDataParallel` when `world_size > 1`."""
        if not self.enabled:
            return model
        return cast(
            "nn.Module",
            torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.device.index],
                gradient_as_bucket_view=True,
            ),
        )

    def close(self) -> None:
        if self._owns_pg and dist.is_available() and dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()
            self._owns_pg = False


def init_distributed(device: torch.device) -> DistContext:
    """Initialize process group cleanly when `WORLD_SIZE > 1`; zero-cost pass-through otherwise."""
    raw_world = os.environ.get("WORLD_SIZE", "1").strip() or "1"
    raw_rank = os.environ.get("RANK", "0").strip() or "0"
    raw_local = os.environ.get("LOCAL_RANK", "0").strip() or "0"
    world_size = int(raw_world)
    rank = int(raw_rank)
    local_rank = int(raw_local)

    if world_size < 1 or not (0 <= rank < world_size):
        raise ValueError(f"Invalid distributed RANK/WORLD_SIZE: {rank}/{world_size}.")
    if local_rank < 0:
        raise ValueError(f"Invalid distributed LOCAL_RANK: {local_rank}.")

    if world_size == 1:
        return DistContext(
            enabled=False,
            rank=0,
            world_size=1,
            local_rank=0,
            device=device,
            _owns_pg=False,
        )

    if device.type != "cuda":
        raise ValueError(f"Distributed DDP requires a CUDA device, got {device}.")
    torch.cuda.set_device(device)

    owns_pg = False
    if dist.is_available() and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        owns_pg = True

    return DistContext(
        enabled=True,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        device=device,
        _owns_pg=owns_pg,
    )


def unwrap_model(model: Any) -> nn.Module:
    """Return the underlying `nn.Module` from a `DistributedDataParallel` wrapper if present."""
    inner = getattr(model, "module", None)
    if inner is not None and isinstance(inner, torch.nn.Module):
        return inner
    return cast("nn.Module", model)


__all__ = [
    "DistContext",
    "init_distributed",
    "unwrap_model",
]
