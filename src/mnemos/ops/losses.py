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

_INV_LN2: float = 1.0 / math.log(2.0)


@dataclass(frozen=True, slots=True)
class ByteLossOutput:
    """Structured loss outputs; all scalars stay on-device."""

    total: Tensor
    ce_loss: Tensor
    z_loss: Tensor
    bpb: Tensor
    per_byte_ce: Tensor
    active_weight: Tensor


def _build_mode_weight_matrix() -> Tensor:
    """Return a [2, 8] lookup table indexed by (ModeFlag, SourceTag)."""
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
    """Single-pass logsumexp cross-entropy + z-loss with bit-exact zero-gradient provenance masking.

    Shapes:
        logits: (B, T, V)
        targets: (B, T)
        source_tags: optional (B, T) of `SourceTag` indices
        mode: scalar ModeFlag/int/0-D Tensor or per-sample 1-D `(B,)` Tensor
        mode_weight_table: optional pre-allocated (2, 8) device buffer to avoid H2D copies.
    """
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
    logits_f = logits.to(compute_dtype)

    valid_mask = targets.ne(ignore_index)
    if source_tags is not None:
        table = (
            mode_weight_table.to(device=logits.device, dtype=compute_dtype)
            if mode_weight_table is not None
            else _build_mode_weight_matrix().to(device=logits.device, dtype=compute_dtype)
        )
        tags_long = source_tags.to(device=logits.device, dtype=torch.long)
        if isinstance(mode, (int, ModeFlag)):
            mode_i = int(ModeFlag(mode))
            tag_weights = table[mode_i][tags_long]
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

    # Guard out-of-range ignore_index (e.g., -100) before gather.
    safe_targets = torch.where(valid_mask, targets.to(torch.long), 0)

    # Single logsumexp pass feeds both cross-entropy and z-loss
    lse = torch.logsumexp(logits_f, dim=-1)
    target_logits = logits_f.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    raw_ce = lse - target_logits

    # Scalar 0.0 broadcast avoids zeros_like allocations and enforces exact 0.0 gradients
    active = weights > 0.0
    per_byte_ce = torch.where(active, raw_ce, 0.0)

    active_weight = weights.sum()
    denom = active_weight.clamp_min(1.0)
    ce_loss = (per_byte_ce * weights).sum() / denom

    if z_loss_weight != 0.0:
        masked_z = torch.where(active, lse.square() * weights, 0.0)
        z_loss = masked_z.sum() / denom
        total = ce_loss + z_loss_weight * z_loss
    else:
        z_loss = logits_f.new_zeros(())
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
