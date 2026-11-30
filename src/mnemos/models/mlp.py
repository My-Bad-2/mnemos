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
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from mnemos.config import Phase1ModelConfig
from mnemos.models.bigram import LN2

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class ByteMLPLoss:
    """Structured loss output from `ByteMLP.compute_loss`."""

    total_loss: Tensor  # Scalar optimization objective (ce_loss + z_loss_weight * z_loss)
    ce_loss: Tensor  # Scalar cross-entropy in nats
    z_loss: Tensor  # Scalar mean(logsumexp(logits)^2)
    bpb: Tensor  # Scalar bits-per-byte (ce_loss / ln(2))


class ByteMLP(nn.Module):
    """Fixed-context byte-level MLP baseline (Model B, 1.2M params by default)."""

    def __init__(self, config: Phase1ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or Phase1ModelConfig()

        self.embed = nn.Embedding(self.config.vocab_size, self.config.embed_dim)
        layers: list[nn.Linear] = []
        in_dim = self.config.context_len * self.config.embed_dim

        for out_dim in self.config.hidden_dims:
            layers.append(nn.Linear(in_dim, out_dim, bias=self.config.use_bias))
            in_dim = out_dim

        self.hidden = nn.ModuleList(layers)
        self.lm_head = nn.Linear(in_dim, self.config.vocab_size, bias=self.config.use_bias)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Deterministic, fan-in-scaled initialization."""
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        for layer in self.hidden:
            if isinstance(layer, nn.Linear):
                std = 1.0 / math.sqrt(layer.in_features)
                nn.init.normal_(layer.weight, mean=0.0, std=std)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

        nn.init.normal_(
            self.lm_head.weight, mean=0.0, std=1.0 / math.sqrt(self.lm_head.in_features)
        )
        if self.lm_head.bias is not None:
            nn.init.zeros_(self.lm_head.bias)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, context: Tensor) -> Tensor:
        """Maps `(B, context_len)` byte IDs to `(B, vocab_size)` next-byte logits."""
        if context.ndim != 2 or context.shape[1] != self.config.context_len:
            raise ValueError(
                f"Expected context shape (B, {self.config.context_len}), got {tuple(context.shape)}."
            )

        x = self.embed(context.to(torch.long)).reshape(context.shape[0], -1)
        for layer in self.hidden:
            x = F.gelu(layer(x), approximate="tanh")
        return self.lm_head(x)

    def compute_loss(
        self, context: Tensor, target: Tensor, *, z_loss_weight: float = 0.0
    ) -> ByteMLPLoss:
        """Compute cross-entropy (nats), optional z-loss, and bits-per-byte (BPB)."""
        if z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be non-negative, got {z_loss_weight}.")
        if target.shape != (context.shape[0],):
            raise ValueError(
                f"Expected target shape ({context.shape[0]},), got {tuple(target.shape)}."
            )

        logits = self.forward(context)
        logits_acc = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
        log_z = torch.logsumexp(logits_acc, dim=-1)
        target_idx = target.to(device=logits.device, dtype=torch.long)
        target_logits = logits_acc.gather(dim=-1, index=target_idx.unsqueeze(-1)).squeeze(-1)
        ce_loss = (log_z - target_logits).mean()
        z_loss = log_z.square().mean()
        total_loss = ce_loss + z_loss_weight * z_loss if z_loss_weight > 0.0 else ce_loss
        bpb = ce_loss / LN2
        return ByteMLPLoss(total_loss=total_loss, ce_loss=ce_loss, z_loss=z_loss, bpb=bpb)
