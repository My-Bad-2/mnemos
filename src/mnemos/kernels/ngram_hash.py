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

from typing import Any, cast

import torch
import triton  # type: ignore[import-not-found]
import triton.language as tl  # type: ignore[import-not-found]
from torch import Tensor

from mnemos.kernels import require_cuda

_HASH_MULT: int = 0x27D4EB2D
_MASK_32: int = 0xFFFFFFFF
_BOS_ID: int = 256


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_T": 64}, num_warps=4),
        triton.Config({"BLOCK_T": 128}, num_warps=4),
        triton.Config({"BLOCK_T": 256}, num_warps=8),
    ],
    key=["T", "NUM_ORDERS", "MAX_ORDER"],
)
@triton.jit
def _ngram_hash_fwd_kernel(
    padded_ids_ptr,
    seg_ids_ptr,
    orders_ptr,
    seeds_ptr,
    lag_primes_ptr,
    out_ptr,
    T,
    L_PAD,
    K_PAD: tl.constexpr,
    NUM_BUCKETS: tl.constexpr,
    IS_POW2: tl.constexpr,
    NUM_ORDERS: tl.constexpr,
    MAX_ORDER: tl.constexpr,
    HASH_MULT: tl.constexpr,
    MASK_32: tl.constexpr,
    BOS_ID: tl.constexpr,
    BLOCK_T: tl.constexpr,
) -> None:
    pid_bt = tl.program_id(0)
    num_t_blocks = tl.cdiv(T, BLOCK_T)
    b_idx = pid_bt // num_t_blocks
    t_block = pid_bt % num_t_blocks
    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T

    pos = K_PAD + t_offs
    row_base = b_idx * L_PAD
    cur_seg = tl.load(seg_ids_ptr + row_base + pos, mask=t_mask, other=0)

    for order_idx in tl.static_range(NUM_ORDERS):
        ord_n = tl.load(orders_ptr + order_idx)
        h = tl.full((BLOCK_T,), tl.load(seeds_ptr + order_idx), dtype=tl.int64)
        for lag in tl.static_range(MAX_ORDER):
            tap_pos = pos - lag
            raw_tok = tl.load(padded_ids_ptr + row_base + tap_pos, mask=t_mask, other=BOS_ID).to(tl.int64)
            if lag == 0:
                tok = raw_tok
            else:
                lag_seg = tl.load(seg_ids_ptr + row_base + tap_pos, mask=t_mask, other=-1)
                tok = tl.where(lag_seg == cur_seg, raw_tok, BOS_ID)
            lp = tl.load(lag_primes_ptr + lag).to(tl.int64)
            mixed = ((tok + 1) * lp) & MASK_32
            h_next = ((h ^ mixed) * HASH_MULT) & MASK_32
            h = tl.where(lag < ord_n, h_next, h)

        h = ((h ^ (h >> 16)) * HASH_MULT) & MASK_32
        bucket = (h & (NUM_BUCKETS - 1)) if IS_POW2 else (h % NUM_BUCKETS)
        out_val = bucket + order_idx * NUM_BUCKETS
        tl.store(
            out_ptr + ((b_idx * T + t_offs) * NUM_ORDERS + order_idx),
            out_val,
            mask=t_mask,
        )


@torch.library.custom_op("mnemos::ngram_hash", mutates_args=())
def _ngram_hash_op(
    padded_ids: Tensor,
    seg_ids: Tensor,
    orders_t: Tensor,
    seeds_t: Tensor,
    lag_primes_t: Tensor,
    k_pad: int,
    num_buckets: int,
) -> Tensor:
    bsz, l_pad = padded_ids.shape
    seq_len = l_pad - k_pad
    num_orders = int(orders_t.shape[0])
    max_order = k_pad + 1

    out = torch.empty((bsz, seq_len, num_orders), device=padded_ids.device, dtype=torch.long)
    if bsz > 0 and seq_len > 0:
        ids_c = padded_ids.contiguous()
        seg_c = seg_ids.contiguous()
        def grid(meta: dict[str, int]) -> tuple[int]:
            return (bsz * int(triton.cdiv(seq_len, meta["BLOCK_T"])),)

        cast("Any", _ngram_hash_fwd_kernel)[grid](
            ids_c,
            seg_c,
            orders_t,
            seeds_t,
            lag_primes_t,
            out,
            seq_len,
            l_pad,
            K_PAD=k_pad,
            NUM_BUCKETS=num_buckets,
            IS_POW2=(num_buckets & (num_buckets - 1)) == 0,
            NUM_ORDERS=num_orders,
            MAX_ORDER=max_order,
            HASH_MULT=_HASH_MULT,
            MASK_32=_MASK_32,
            BOS_ID=_BOS_ID,
        )
    return out


@_ngram_hash_op.register_fake
def _(
    padded_ids: Tensor,
    seg_ids: Tensor,
    orders_t: Tensor,
    seeds_t: Tensor,
    lag_primes_t: Tensor,
    k_pad: int,
    num_buckets: int,
) -> Tensor:
    _ = seg_ids, seeds_t, lag_primes_t, num_buckets
    bsz, l_pad = padded_ids.shape
    return torch.empty(
        (bsz, l_pad - k_pad, orders_t.shape[0]),
        device=padded_ids.device,
        dtype=torch.long,
    )


def fused_ngram_hash(
    padded_ids: Tensor,
    seg_ids: Tensor,
    orders_t: Tensor,
    seeds_t: Tensor,
    lag_primes_t: Tensor,
    *,
    k_pad: int,
    num_buckets: int,
) -> Tensor:
    """Single-launch Triton BOS-isolated multi-order n-gram hash returning `(B, T, M)` `int64`."""
    require_cuda(padded_ids, "padded_ids")
    require_cuda(seg_ids, "seg_ids")
    return _ngram_hash_op(
        padded_ids,
        seg_ids,
        orders_t,
        seeds_t,
        lag_primes_t,
        int(k_pad),
        int(num_buckets),
    )
