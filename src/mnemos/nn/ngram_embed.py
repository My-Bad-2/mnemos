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
import torch.nn.functional as F
from torch import Tensor, nn

from mnemos.config import VOCAB_SIZE, ModeFlag, Phase2ModelConfig, SpecialByte
from mnemos.nn import ByteEmbedding

_BOS_ID: int = int(SpecialByte.BOS)  # 256

# 30-bit odd prime multipliers (u32 * mult) < 2^62 < 2^63 - 1 -> overflow.
_HASH_MULT: int = 0x27D4EB2D  # 668,265,261 (Murmur3 avalanche odd constant)
_MASK_32: int = 0xFFFFFFFF
_ORDER_SEEDS: tuple[int, ...] = (
    0x165667B1,
    0x3255AED3,
    0x1B873593,
    0x2B992DD5,
    0x085EBCA7,
    0x3C6EF372,
    0x243F6A88,
    0x13198A2E,
)
_LAG_PRIMES: tuple[int, ...] = (
    0x000F4243,  # 1,000,003
    0x000F4261,  # 1,000,033
    0x000F4265,  # 1,000,037
    0x000F4267,  # 1,000,039
    0x000F428F,  # 1,000,079
    0x000F4291,  # 1,000,081
    0x000F42A3,  # 1,000,099
    0x000F42A5,  # 1,000,101
    0x000F42B5,  # 1,000,117
    0x000F42B9,  # 1,000,121
    0x000F42C5,  # 1,000,133
    0x000F42CD,  # 1,000,141
    0x000F42DB,  # 1,000,155
    0x000F42DF,  # 1,000,159
    0x000F42E5,  # 1,000,165
    0x000F42F5,  # 1,000,181
)


@dataclass(frozen=True, slots=True)
class NGramCache:
    """O(1) streaming tail buffer (`max_order - 1` tokens) for incremental n-gram hashing."""

    prev_bytes: Tensor  # (B, K), torch.long
    prev_resets: Tensor  # (B, K), torch.bool


def compute_ngram_bucket_ids(
    byte_ids: Tensor,
    *,
    orders: tuple[int, ...],
    num_buckets: int,
    reset_mask: Tensor | None = None,
    cache: NGramCache | None = None,
) -> tuple[Tensor, NGramCache]:
    """Compute BOS-isolated hashed n-gram bucket indices for all `orders` in parallel.

    Args:
        byte_ids: `(B, T)` integer byte/control IDs in `[0, VOCAB_SIZE)`.
        orders: Strictly increasing n-gram lengths (e.g. `(3, 4, 5, 6)`).
        num_buckets: Hash buckets per n-gram order (power of 2 enables fast bitmask).
        reset_mask: Optional `(B, T)` bool mask forcing document boundaries (in addition to `BOS`).
        cache: Optional `NGramCache` carrying the trailing `max(orders) - 1` tokens from prior steps.

    Returns:
        `(bucket_ids, next_cache)` where `bucket_ids` has shape `(B, T, len(orders))` with
        order `k` pre-offset by `k * num_buckets` for a single fused `F.embedding` lookup.
    """
    if byte_ids.ndim != 2:
        raise ValueError(f"Expected 2-D byte_ids (B, T), got {tuple(byte_ids.shape)}.")

    bsz, seq_len = byte_ids.shape
    max_order = orders[-1]
    k_pad = max_order - 1
    if max_order > len(_LAG_PRIMES):
        raise ValueError(f"Maximum supported n-gram order is {len(_LAG_PRIMES)}, got {max_order}.")

    ids = byte_ids.to(torch.long)
    cur_resets = ids == _BOS_ID
    if reset_mask is not None:
        if reset_mask.shape != byte_ids.shape:
            raise ValueError(
                f"Expected reset_mask shape {tuple(byte_ids.shape)}, got {tuple(reset_mask.shape)}."
            )
        cur_resets = cur_resets | reset_mask.to(device=ids.device, dtype=torch.bool)

    if cache is None:
        prev_bytes = torch.full((bsz, k_pad), _BOS_ID, dtype=torch.long, device=ids.device)
        prev_resets = torch.ones((bsz, k_pad), dtype=torch.bool, device=ids.device)
    else:
        if cache.prev_bytes.shape != (bsz, k_pad):
            raise ValueError(
                f"Expected cache.prev_bytes shape {(bsz, k_pad)}, got {tuple(cache.prev_bytes.shape)}."
            )
        prev_bytes = cache.prev_bytes.to(device=ids.device, dtype=torch.long)
        prev_resets = cache.prev_resets.to(device=ids.device, dtype=torch.bool)

    padded_ids = torch.cat((prev_bytes, ids), dim=1)  # (B, T + K)
    padded_resets = torch.cat((prev_resets, cur_resets), dim=1)  # (B, T + K)

    # Segment IDs increment at every BOS / reset boundary -> lags from earlier docs are masked cleanly
    seg_ids = padded_resets.to(torch.long).cumsum(dim=1)
    cur_seg = seg_ids[:, k_pad : k_pad + seq_len]

    # Pre-extract masked lag tokens (lag 0 = current byte, lag j = j bytes back)
    masked_lags: list[Tensor] = []
    for lag in range(max_order):
        start = k_pad - lag
        tok = padded_ids[:, start : start + seq_len]
        if lag == 0:
            masked_lags.append(tok)
        else:
            lag_seg = seg_ids[:, start : start + seq_len]
            masked_lags.append(torch.where(lag_seg == cur_seg, tok, _BOS_ID))

    is_pow2 = (num_buckets & (num_buckets - 1)) == 0
    bucket_mask = num_buckets - 1
    order_indices: list[Tensor] = []

    for order_idx, n in enumerate(orders):
        h = torch.full_like(ids, _ORDER_SEEDS[order_idx % len(_ORDER_SEEDS)])
        for lag in range(n):
            mixed = ((masked_lags[lag] + 1) * _LAG_PRIMES[lag]) & _MASK_32
            h = ((h ^ mixed) * _HASH_MULT) & _MASK_32
        # Final avalanche xor-shift before bucket projection
        h = ((h ^ (h >> 16)) * _HASH_MULT) & _MASK_32
        bucket = (h & bucket_mask) if is_pow2 else torch.remainder(h, num_buckets)
        order_indices.append(bucket + order_idx * num_buckets)

    stacked = torch.stack(order_indices, dim=-1)  # (B, T, M)
    next_cache = NGramCache(
        prev_bytes=padded_ids[:, -k_pad:].detach(),
        prev_resets=padded_resets[:, -k_pad:].detach(),
    )
    return stacked, next_cache


class HashedNGramEmbedding(nn.Module):
    """Fused multi-order hashed n-gram byte embedding (n=3,4,5,6 x 4096 buckets).

    Packs all n-gram tables into a single contiguous `(len(orders) * num_buckets, d_model)`
    embedding matrix so all orders execute in one fused gather kernel.
    """

    def __init__(
        self,
        d_model: int,
        *,
        orders: tuple[int, ...] = (3, 4, 5, 6),
        num_buckets: int = 4096,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}.")
        if not orders or any(n < 2 for n in orders) or tuple(sorted(set(orders))) != orders:
            raise ValueError(
                f"orders must be non-empty strictly increasing tuple of ints >= 2, got {orders}."
            )
        if num_buckets <= 0:
            raise ValueError(f"num_buckets must be positive, got {num_buckets}.")

        self.d_model = d_model
        self.orders = orders
        self.num_buckets = num_buckets
        # Scale init_std by 1/sqrt(len(orders)) so summed n-gram variance stays well-conditioned
        self.init_std = init_std / math.sqrt(len(orders))

        self.table = nn.Embedding(len(orders) * num_buckets, d_model)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.table.weight, mean=0.0, std=self.init_std)

    @property
    def num_parameters(self) -> int:
        return self.table.weight.numel()

    def extra_repr(self) -> str:
        return f"orders={self.orders}, num_buckets={self.num_buckets}, d_model={self.d_model}"

    def forward(
        self, byte_ids: Tensor, *, reset_mask: Tensor | None = None, cache: NGramCache | None = None
    ) -> tuple[Tensor, NGramCache]:
        bucket_ids, next_cache = compute_ngram_bucket_ids(
            byte_ids,
            orders=self.orders,
            num_buckets=self.num_buckets,
            reset_mask=reset_mask,
            cache=cache,
        )

        # Single fused gather: (B, T, M, D) -> sum over M -> (B, T, D)
        emb = F.embedding(bucket_ids, self.table.weight).sum(dim=2)
        return emb, next_cache


class MnemosByteEmbedding(nn.Module):
    """ByteEmbedding (byte + UTF-8 role + provenance) + Hashed N-grams"""

    def __init__(
        self,
        d_model: int,
        *,
        vocab_size: int = VOCAB_SIZE,
        ngram_orders: tuple[int, ...] = (3, 4, 5, 6),
        ngram_buckets: int = 4096,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.byte_embed = ByteEmbedding(d_model, vocab_size=vocab_size, init_std=init_std)
        self.ngram_embed: HashedNGramEmbedding | None = (
            HashedNGramEmbedding(
                d_model,
                orders=ngram_orders,
                num_buckets=ngram_buckets,
                init_std=init_std,
            )
            if ngram_orders
            else None
        )

    @classmethod
    def from_config(cls, config: Phase2ModelConfig) -> MnemosByteEmbedding:
        return cls(
            d_model=config.d_model,
            vocab_size=config.vocab_size,
            ngram_orders=config.ngram_orders,
            ngram_buckets=config.ngram_buckets,
        )

    def reset_parameters(self) -> None:
        self.byte_embed.reset_parameters()
        if self.ngram_embed is not None:
            self.ngram_embed.reset_parameters()

    def forward(
        self,
        byte_ids: Tensor,
        *,
        source_tags: Tensor | None = None,
        mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
        reset_mask: Tensor | None = None,
        cache: NGramCache | None = None,
    ) -> tuple[Tensor, NGramCache | None]:
        out = self.byte_embed(byte_ids, source_tags=source_tags, mode=mode)
        if self.ngram_embed is None:
            return out, None
        ng_emb, next_cache = self.ngram_embed(byte_ids, reset_mask=reset_mask, cache=cache)
        return out + ng_emb, next_cache
