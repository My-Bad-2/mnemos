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

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mnemos.config import (
    NUM_MODES,
    NUM_SOURCE_TAGS,
    NUM_UTF8_ROLES,
    VOCAB_SIZE,
    ModeFlag,
    SourceTag,
    UTF8Role,
)


def build_utf8_role_lut() -> Tensor:
    """Build the exact 260-entry RFC 3629 UTF-8 role lookup table (0..259 -> UTF8Role)."""
    lut = [int(UTF8Role.INVALID)] * VOCAB_SIZE
    for b in range(0x00, 0x80):
        lut[b] = int(UTF8Role.ASCII)
    for b in range(0x80, 0xC0):
        lut[b] = int(UTF8Role.CONTINUATION)

    # 0xC0 and 0xC1 are illegal overlong encodings in UTF-8 -> stay INVALID
    for b in range(0xC2, 0xE0):
        lut[b] = int(UTF8Role.LEAD_2)
    for b in range(0xE0, 0xF0):
        lut[b] = int(UTF8Role.LEAD_3)

    # 0xF5..0xFF exceed U+10FFFF -> stay INVALID
    for b in range(0xF0, 0xF5):
        lut[b] = int(UTF8Role.LEAD_4)
    for b in range(256, VOCAB_SIZE):
        lut[b] = int(UTF8Role.CONTROL)

    return torch.tensor(lut, dtype=torch.long)


def utf8_roles(byte_ids: Tensor, *, lut: Tensor | None = None) -> Tensor:
    """Map raw byte/control IDs in [0, 259] to their UTF8Role via a single O(1) table gather."""
    table = (
        lut.to(device=byte_ids.device)
        if lut is not None
        else build_utf8_role_lut().to(device=byte_ids.device)
    )
    return table[byte_ids.to(torch.long)]


class Linear(nn.Module):
    """MNEMOS Linear layer (`y = x @ W^T`, bias off by default, explicit Muon routing tag)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        init_std: float = 0.02,
        residual_depth: int | None = None,
        zero_init: bool = False,
        use_muon: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"Features must be positive, got ({in_features}, {out_features}).")
        if residual_depth is not None and residual_depth <= 0:
            raise ValueError(f"residual_depth must be positive, got ({residual_depth}).")
        if init_std <= 0.0:
            raise ValueError(f"init_std must be positive, got {init_std}.")

        self.in_features = in_features
        self.out_features = out_features
        self.init_std = init_std
        self.residual_depth = residual_depth
        self.zero_init = zero_init
        self.use_muon = use_muon

        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.zero_init:
            nn.init.zeros_(self.weight)
        else:
            std = self.init_std
            if self.residual_depth is not None:
                std /= math.sqrt(2.0 * self.residual_depth)
            nn.init.normal_(self.weight, mean=0.0, std=std)

        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, use_muon={self.use_muon}"
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias)


class ByteEmbedding(nn.Module):
    """Byte Embedding: byte table + UTF-8 role + runtime source-tag & mode channel.

    All embeddings live on AdamW. `source_table` and `mode_table` start at zero so provenance
    channels begin as exact no-ops while receiving full gradients immediately.
    """

    utf8_role_lut: Tensor

    def __init__(
        self, d_model: int, *, vocab_size: int = VOCAB_SIZE, init_std: float = 0.02
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got ({d_model}).")
        if vocab_size <= 0 or vocab_size > VOCAB_SIZE:
            raise ValueError(f"vocab_size must be in [1, {VOCAB_SIZE}], got {vocab_size}.")
        if init_std <= 0.0:
            raise ValueError(f"init_std must be positive, got {init_std}.")

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.init_std = init_std

        self.byte_table = nn.Embedding(vocab_size, d_model)
        self.role_table = nn.Embedding(NUM_UTF8_ROLES, d_model)
        self.source_table = nn.Embedding(NUM_SOURCE_TAGS, d_model)
        self.mode_table = nn.Embedding(NUM_MODES, d_model)
        self.register_buffer("utf8_role_lut", build_utf8_role_lut(), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.byte_table.weight, mean=0.0, std=self.init_std)
        nn.init.normal_(self.role_table.weight, mean=0.0, std=self.init_std)

        # Zero-init provenance & mode offsets so step-0 representation matches pure byte+role
        nn.init.zeros_(self.source_table.weight)
        nn.init.zeros_(self.mode_table.weight)

    def extra_repr(self) -> str:
        return f"vocab_size={self.vocab_size}, d_model={self.d_model}"

    def forward(
        self,
        byte_ids: Tensor,
        *,
        source_tags: Tensor | None = None,
        mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
    ) -> Tensor:
        ids = byte_ids.to(torch.long)
        roles = self.utf8_role_lut[ids]
        out = self.byte_table(ids) + self.role_table(roles)

        if source_tags is None:
            # Zero-allocation broadcast for pretraining
            out = out + self.source_table.weight[int(SourceTag.DOCUMENT)]
        else:
            if source_tags.shape != byte_ids.shape:
                raise ValueError(
                    f"Expected source_tags shape {tuple(byte_ids.shape)}, got {tuple(source_tags.shape)}."
                )
            out = out + self.source_table(source_tags.to(torch.long))

        if isinstance(mode, (int, ModeFlag)):
            mode_vec = self.mode_table.weight[int(ModeFlag(mode))]
        else:
            mode_t = mode.to(device=byte_ids.device, dtype=torch.long)
            if mode_t.ndim == 0:
                mode_vec = self.mode_table(mode_t)
            elif mode_t.ndim == 1 and mode_t.shape[0] == byte_ids.shape[0]:
                mode_vec = self.mode_table(mode_t).unsqueeze(1)
            else:
                raise ValueError(
                    f"Expected scalar or ({byte_ids.shape[0]},) mode tensor, got {tuple(mode_t.shape)}."
                )

        return out + mode_vec
