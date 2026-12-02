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

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from mnemos.config import ModeFlag, SpecialByte, source_loss_weights
from mnemos.kernels import fused_ce_z_loss, require_cuda

_INV_LN2: float = 1.0 / math.log(2.0)


@dataclass(frozen=True, slots=True)
class ByteLossOutput:
    """Structured loss outputs (`z_loss` is weighted by `z_loss_weight`); all scalars stay on CUDA."""

    total: Tensor
    ce_loss: Tensor
    z_loss: Tensor
    bpb: Tensor
    per_byte_ce: Tensor
    active_weight: Tensor


def _build_mode_weight_matrix() -> Tensor:
    """Return a `[2, 8]` lookup table indexed by `(ModeFlag, SourceTag)`."""
    return torch.tensor(
        [
            source_loss_weights(ModeFlag.FACTUAL),
            source_loss_weights(ModeFlag.CREATIVE),
        ],
        dtype=torch.float32,
    )


def byte_cross_entropy_with_z_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    source_tags: Tensor | None = None,
    mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
    mode_weight_table: Tensor | None = None,
    z_loss_weight: float = 1e-4,
    ignore_index: int = int(SpecialByte.PAD),
) -> ByteLossOutput:
    """Fused Triton logsumexp cross-entropy + weighted z-loss with exact zero-gradient provenance masking.

    Returns `z_loss = z_loss_weight * mean(logsumexp(logits)^2)` so `total == ce_loss + z_loss`.
    """
    require_cuda(logits, "logits")
    if logits.ndim != 3:
        raise ValueError(f"Expected logits of shape (B, T, V), got {tuple(logits.shape)}.")
    if targets.shape != logits.shape[:2]:
        raise ValueError(
            f"Expected targets of shape {tuple(logits.shape[:2])}, got {tuple(targets.shape)}."
        )
    if source_tags is not None and source_tags.shape != targets.shape:
        raise ValueError(
            f"Expected source_tags of shape {tuple(targets.shape)}, got {tuple(source_tags.shape)}."
        )
    if z_loss_weight < 0.0:
        raise ValueError(f"z_loss_weight must be non-negative, got {z_loss_weight}.")

    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    valid_mask = targets.ne(ignore_index)

    if source_tags is not None:
        table = (
            mode_weight_table.to(device=logits.device, dtype=compute_dtype)
            if mode_weight_table is not None
            else _build_mode_weight_matrix().to(device=logits.device, dtype=compute_dtype)
        )
        tags_long = source_tags.to(device=logits.device, dtype=torch.long)
        if isinstance(mode, (int, ModeFlag)):
            tag_weights = table[int(ModeFlag(mode))][tags_long]
        else:
            mode_idx = mode.to(device=logits.device, dtype=torch.long)
            if mode_idx.ndim == 0:
                tag_weights = table[mode_idx][tags_long]
            elif mode_idx.ndim == 1 and mode_idx.shape[0] == logits.shape[0]:
                tag_weights = table[mode_idx].gather(1, tags_long)
            else:
                raise ValueError(
                    f"Expected scalar or ({logits.shape[0]},) mode tensor, got {tuple(mode_idx.shape)}."
                )
        weights = torch.where(valid_mask, tag_weights, 0.0)
    else:
        weights = valid_mask.to(compute_dtype)

    ce_loss, z_raw, per_byte_ce = fused_ce_z_loss(logits, targets, weights)
    active_weight = weights.sum()
    if z_loss_weight != 0.0:
        z_loss = z_raw * z_loss_weight
        total = ce_loss + z_loss
    else:
        z_loss = ce_loss.new_zeros(())
        total = ce_loss

    return ByteLossOutput(
        total=total,
        ce_loss=ce_loss,
        z_loss=z_loss,
        bpb=ce_loss * _INV_LN2,
        per_byte_ce=per_byte_ce,
        active_weight=active_weight,
    )


class ByteLoss(nn.Module):
    mode_weight_table: Tensor

    def __init__(self, *, z_loss_weight: float = 1e-4, ignore_index: int = int(SpecialByte.PAD)):
        super().__init__()
        if z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be non-negative, got {z_loss_weight}.")

        self.z_loss_weight = z_loss_weight
        self.ignore_index = ignore_index
        self.register_buffer("mode_weight_table", _build_mode_weight_matrix(), persistent=False)

    def extra_repr(self) -> str:
        return f"z_loss_weight={self.z_loss_weight}, ignore_index={self.ignore_index}"

    def forward(
        self,
        logits: Tensor,
        targets: Tensor,
        *,
        source_tags: Tensor | None = None,
        mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
    ) -> ByteLossOutput:
        return byte_cross_entropy_with_z_loss(
            logits,
            targets,
            source_tags=source_tags,
            mode=mode,
            mode_weight_table=self.mode_weight_table,
            z_loss_weight=self.z_loss_weight,
            ignore_index=self.ignore_index,
        )
