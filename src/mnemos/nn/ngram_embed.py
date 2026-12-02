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

from mnemos.config import VOCAB_SIZE, ModeFlag, Phase2ModelConfig, SourceTag, SpecialByte
from mnemos.kernels import fused_byte_ngram_embed, fused_ngram_hash, require_cuda
from mnemos.nn.layers import ByteEmbedding

_BOS_ID: int = int(SpecialByte.BOS)  # 256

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

def _build_ngram_constants(
    orders: tuple[int, ...], device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    max_order = orders[-1]
    orders_t = torch.tensor(orders, dtype=torch.int64, device=device)
    seeds_t = torch.tensor(
        [_ORDER_SEEDS[i % len(_ORDER_SEEDS)] for i in range(len(orders))],
        dtype=torch.int64,
        device=device,
    )
    lag_primes_t = torch.tensor(_LAG_PRIMES[:max_order], dtype=torch.int64, device=device)
    return orders_t, seeds_t, lag_primes_t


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
    orders_t: Tensor | None = None,
    seeds_t: Tensor | None = None,
    lag_primes_t: Tensor | None = None,
) -> tuple[Tensor, NGramCache]:
    """Compute BOS-isolated hashed n-gram bucket indices in a single Triton kernel."""
    require_cuda(byte_ids, "byte_ids")
    if byte_ids.ndim != 2:
        raise ValueError(f"Expected 2-D byte_ids (B, T), got {tuple(byte_ids.shape)}.")

    bsz, _seq_len = byte_ids.shape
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
    seg_ids = padded_resets.to(torch.int32).cumsum(dim=1)
    if orders_t is None or seeds_t is None or lag_primes_t is None:
        orders_t, seeds_t, lag_primes_t = _build_ngram_constants(orders, ids.device)

    stacked = fused_ngram_hash(
        padded_ids,
        seg_ids,
        orders_t,
        seeds_t,
        lag_primes_t,
        k_pad=k_pad,
        num_buckets=num_buckets,
    )
    next_cache = NGramCache(
        prev_bytes=padded_ids[:, -k_pad:].detach(),
        prev_resets=padded_resets[:, -k_pad:].detach(),
    )
    return stacked, next_cache


class HashedNGramEmbedding(nn.Module):
    """Fused multi-order hashed n-gram byte embedding (`n=3,4,5,6 x 4096` buckets)."""

    _orders_buf: Tensor
    _seeds_buf: Tensor
    _lag_primes_buf: Tensor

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
        self.init_std = init_std / math.sqrt(len(orders))

        orders_t, seeds_t, lag_primes_t = _build_ngram_constants(orders, torch.device("cpu"))
        self.register_buffer("_orders_buf", orders_t, persistent=False)
        self.register_buffer("_seeds_buf", seeds_t, persistent=False)
        self.register_buffer("_lag_primes_buf", lag_primes_t, persistent=False)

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
            orders_t=self._orders_buf,
            seeds_t=self._seeds_buf,
            lag_primes_t=self._lag_primes_buf,
        )
        bsz, seq_len, num_orders = bucket_ids.shape
        emb = F.embedding_bag(
            bucket_ids.reshape(bsz * seq_len, num_orders),
            self.table.weight,
            mode="sum",
        ).view(bsz, seq_len, self.d_model)
        return emb, next_cache


class MnemosByteEmbedding(nn.Module):
    """ByteEmbedding (byte + UTF-8 role + provenance) + Hashed N-grams."""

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
        if (
            self.ngram_embed is not None
            and byte_ids.is_cuda
            and source_tags is None
            and isinstance(mode, (int, ModeFlag))
            and self.byte_embed.byte_table.weight.dtype != torch.float64
        ):
            bucket_ids, next_cache = compute_ngram_bucket_ids(
                byte_ids,
                orders=self.ngram_embed.orders,
                num_buckets=self.ngram_embed.num_buckets,
                reset_mask=reset_mask,
                cache=cache,
                orders_t=self.ngram_embed._orders_buf,
                seeds_t=self.ngram_embed._seeds_buf,
                lag_primes_t=self.ngram_embed._lag_primes_buf,
            )
            static_bias = (
                self.byte_embed.source_table.weight[int(SourceTag.DOCUMENT)]
                + self.byte_embed.mode_table.weight[int(ModeFlag(mode))]
            )
            out = fused_byte_ngram_embed(
                byte_ids,
                self.byte_embed.utf8_role_lut,
                bucket_ids,
                self.byte_embed.byte_table.weight,
                self.byte_embed.role_table.weight,
                self.ngram_embed.table.weight,
                static_bias,
            )
            return out, next_cache

        out = self.byte_embed(byte_ids, source_tags=source_tags, mode=mode)
        if self.ngram_embed is None:
            return out, None
        ng_emb, next_cache = self.ngram_embed(byte_ids, reset_mask=reset_mask, cache=cache)
        return out + ng_emb, next_cache
