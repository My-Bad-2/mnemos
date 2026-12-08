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
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jax.typing import DTypeLike

from mnemos.config.constants import (
    NUM_MODES,
    NUM_SOURCE_TAGS,
    NUM_UTF8_ROLES,
    VOCAB_SIZE,
    ModeFlag,
    SpecialByte,
    UTF8Role,
)


def build_utf8_role_lut() -> jax.Array:
    """Build the exact 260-entry RFC 3629 UTF-8 role lookup table."""
    lut = np.empty((VOCAB_SIZE,), dtype=np.int32)
    for byte_val in range(256):
        if byte_val <= 0x7F:
            role = UTF8Role.ASCII
        elif byte_val <= 0xBF:
            role = UTF8Role.CONTINUATION
        elif byte_val <= 0xC1:
            role = UTF8Role.INVALID
        elif byte_val <= 0xDF:
            role = UTF8Role.LEAD_2
        elif byte_val <= 0xEF:
            role = UTF8Role.LEAD_3
        elif byte_val <= 0xF4:
            role = UTF8Role.LEAD_4
        else:
            role = UTF8Role.INVALID
        lut[byte_val] = int(role)
    for special_id in range(256, VOCAB_SIZE):
        lut[special_id] = int(UTF8Role.CONTROL)
    return jnp.asarray(lut, dtype=jnp.int32)


_UTF8_ROLE_LUT_NP: np.ndarray = np.asarray(build_utf8_role_lut(), dtype=np.int32)


def utf8_roles(byte_ids: jax.Array) -> jax.Array:
    """Map integer byte/control token IDs ``0..259`` to their ``UTF8Role`` IDs."""
    lut = jnp.asarray(_UTF8_ROLE_LUT_NP, dtype=jnp.int32)
    clipped = jnp.clip(byte_ids.astype(jnp.int32), 0, VOCAB_SIZE - 1)
    return lut[clipped]


class Linear(eqx.Module):
    """Equinox Linear projection carrying explicit ``use_muon`` routing metadata."""

    weight: jax.Array
    bias: jax.Array | None
    in_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    use_muon: bool = eqx.field(static=True, default=True)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: jax.Array,
        use_bias: bool = False,
        use_muon: bool = True,
        init_std: float | None = None,
        residual_depth: int | None = None,
        zero_init: bool = False,
        dtype: DTypeLike = jnp.bfloat16,
    ) -> None:
        if in_features < 1 or out_features < 1:
            raise ValueError(
                f"in_features and out_features must be >= 1, got {(in_features, out_features)}"
            )
        resolved_dtype = jnp.dtype(dtype)
        self.in_features = in_features
        self.out_features = out_features
        self.use_muon = use_muon

        if zero_init:
            self.weight = jnp.zeros((out_features, in_features), dtype=resolved_dtype)
        else:
            std = 1.0 / math.sqrt(in_features) if init_std is None else init_std
            if residual_depth is not None and residual_depth > 0:
                std = std / math.sqrt(2.0 * residual_depth)
            self.weight = (
                jax.random.normal(key, (out_features, in_features), dtype=jnp.float32) * std
            ).astype(resolved_dtype)

        self.bias = jnp.zeros((out_features,), dtype=resolved_dtype) if use_bias else None

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply linear transform ``x @ weight.T (+ bias)`` in ``x.dtype``."""
        y = x @ self.weight.astype(x.dtype).T
        if self.bias is not None:
            y = y + self.bias.astype(x.dtype)
        return y


class SwiGLU(eqx.Module):
    """Fused SwiGLU MLP block with Muon-routed linear projections."""

    gate_up: Linear
    down: Linear

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        *,
        key: jax.Array,
        residual_depth: int | None = None,
        dtype: DTypeLike = jnp.bfloat16,
    ) -> None:
        k_up, k_down = jax.random.split(key, 2)
        self.gate_up = Linear(
            d_model,
            2 * hidden_dim,
            key=k_up,
            use_bias=False,
            use_muon=True,
            dtype=dtype,
        )
        self.down = Linear(
            hidden_dim,
            d_model,
            key=k_down,
            use_bias=False,
            use_muon=True,
            residual_depth=residual_depth,
            dtype=dtype,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply ``down(silu(gate) * up)``."""
        gate, up = jnp.split(self.gate_up(x), 2, axis=-1)
        return self.down(jax.nn.silu(gate) * up)


class NGramCache(eqx.Module):
    """Fixed-size ``O(1)`` streaming n-gram history buffer for ``ByteEmbedding``."""

    history: jax.Array
    doc_len: jax.Array
    max_n: int = eqx.field(static=True)

    @classmethod
    def init(cls, batch_size: int, max_n: int) -> NGramCache:
        """Allocate a zeroed ``NGramCache`` for ``batch_size`` streams."""
        hist_len = max(0, max_n - 1)
        return cls(
            history=jnp.zeros((batch_size, hist_len), dtype=jnp.int32),
            doc_len=jnp.zeros((batch_size,), dtype=jnp.int32),
            max_n=max_n,
        )


def _hash_ngram_windows(windows: jax.Array, buckets: int) -> jax.Array:
    """Hash ``(B, T, n)`` integer windows via FNV-1a + Murmur3 finalizer in uint32."""
    n_order = windows.shape[-1]
    u_win = windows.astype(jnp.uint32)
    h = jnp.full(windows.shape[:-1], 2_166_136_261, dtype=jnp.uint32)
    prime = jnp.asarray(16_777_619, dtype=jnp.uint32)
    for idx in range(n_order):
        h = (h ^ u_win[..., idx]) * prime

    h = h ^ (h >> jnp.asarray(16, dtype=jnp.uint32))
    h = h * jnp.asarray(0x85EBCA6B, dtype=jnp.uint32)
    h = h ^ (h >> jnp.asarray(13, dtype=jnp.uint32))
    h = h * jnp.asarray(0xC2B2AE35, dtype=jnp.uint32)
    h = h ^ (h >> jnp.asarray(16, dtype=jnp.uint32))
    return (h % jnp.asarray(buckets, dtype=jnp.uint32)).astype(jnp.int32)


class ByteEmbedding(eqx.Module):
    """Byte + UTF-8 role + zero-init SourceTag/ModeFlag + BOS-isolated n-gram embedding."""

    byte_table: jax.Array
    utf8_role_table: jax.Array
    source_tag_table: jax.Array
    mode_flag_table: jax.Array
    ngram_tables: tuple[jax.Array, ...]
    ngram_orders: tuple[int, ...] = eqx.field(static=True)
    ngram_buckets: int = eqx.field(static=True)
    d_model: int = eqx.field(static=True)
    vocab_size: int = eqx.field(static=True)

    def __init__(
        self,
        d_model: int,
        *,
        key: jax.Array,
        vocab_size: int = VOCAB_SIZE,
        ngram_orders: tuple[int, ...] = (3, 4, 5, 6),
        ngram_buckets: int = 16_384,
        init_std: float = 0.02,
        dtype: DTypeLike = jnp.bfloat16,
    ) -> None:
        resolved_dtype = jnp.dtype(dtype)
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.ngram_orders = ngram_orders
        self.ngram_buckets = ngram_buckets

        keys = jax.random.split(key, 2 + len(ngram_orders))
        self.byte_table = (
            jax.random.normal(keys[0], (vocab_size, d_model), dtype=jnp.float32) * init_std
        ).astype(resolved_dtype)
        self.utf8_role_table = (
            jax.random.normal(keys[1], (NUM_UTF8_ROLES, d_model), dtype=jnp.float32)
            * (init_std * 0.5)
        ).astype(resolved_dtype)

        # Zero-init provenance and mode conditioning so Phase 0/1 priors stay neutral.
        self.source_tag_table = jnp.zeros((NUM_SOURCE_TAGS, d_model), dtype=resolved_dtype)
        self.mode_flag_table = jnp.zeros((NUM_MODES, d_model), dtype=resolved_dtype)

        ng_std = init_std / max(1.0, math.sqrt(max(1, len(ngram_orders))))
        self.ngram_tables = tuple(
            (
                jax.random.normal(keys[2 + idx], (ngram_buckets, d_model), dtype=jnp.float32)
                * ng_std
            ).astype(resolved_dtype)
            for idx in range(len(ngram_orders))
        )

    def call_with_cache(
        self,
        byte_ids: jax.Array,
        *,
        cache: NGramCache | None = None,
        source_tags: jax.Array | None = None,
        mode: ModeFlag | int | jax.Array = ModeFlag.FACTUAL,
        reset_mask: jax.Array | None = None,
        doc_pos: jax.Array | None = None,
        dtype: DTypeLike | None = None,
    ) -> tuple[jax.Array, NGramCache]:
        """Embed ``(B, T)`` byte IDs while updating the BOS-isolated ``NGramCache``."""
        batch, seq_len = byte_ids.shape
        out_dtype = self.byte_table.dtype if dtype is None else jnp.dtype(dtype)
        acc_dtype = (
            jnp.dtype(jnp.float64) if out_dtype == jnp.float64 else jnp.dtype(jnp.float32)
        )

        max_n = self.ngram_orders[-1] if self.ngram_orders else 1
        active_cache = NGramCache.init(batch, max_n) if cache is None else cache

        ids_i32 = byte_ids.astype(jnp.int32)
        roles_i32 = utf8_roles(ids_i32)
        if seq_len > 1 and self.byte_table.dtype == jnp.bfloat16:
            oh_b = jax.nn.one_hot(ids_i32, self.vocab_size, dtype=self.byte_table.dtype)
            emb = jnp.matmul(oh_b, self.byte_table).astype(acc_dtype)
            oh_r = jax.nn.one_hot(
                roles_i32, self.utf8_role_table.shape[0], dtype=self.utf8_role_table.dtype
            )
            emb = emb + jnp.matmul(oh_r, self.utf8_role_table).astype(acc_dtype)
            if source_tags is not None:
                tag_idx = jnp.clip(source_tags.astype(jnp.int32), 0, NUM_SOURCE_TAGS - 1)
                oh_s = jax.nn.one_hot(
                    tag_idx, self.source_tag_table.shape[0], dtype=self.source_tag_table.dtype
                )
                emb = emb + jnp.matmul(oh_s, self.source_tag_table).astype(acc_dtype)
        else:
            emb = self.byte_table[ids_i32].astype(acc_dtype)
            emb = emb + self.utf8_role_table[roles_i32].astype(acc_dtype)
            if source_tags is not None:
                tag_idx = jnp.clip(source_tags.astype(jnp.int32), 0, NUM_SOURCE_TAGS - 1)
                emb = emb + self.source_tag_table[tag_idx].astype(acc_dtype)

        mode_idx = jnp.asarray(mode, dtype=jnp.int32)
        emb = emb + self.mode_flag_table[mode_idx].astype(acc_dtype)[None, None, :]

        if doc_pos is None:
            is_doc_start = ids_i32 == int(SpecialByte.BOS)
            if reset_mask is not None:
                is_doc_start = is_doc_start | reset_mask.astype(jnp.bool_)

            if seq_len == 1:
                doc_pos = jnp.where(
                    is_doc_start[:, 0],
                    jnp.asarray(0, dtype=jnp.int32),
                    active_cache.doc_len,
                )[:, None]
            else:
                pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
                reset_pos = jnp.where(is_doc_start, pos, -1)
                last_reset = jax.lax.associative_scan(jnp.maximum, reset_pos, axis=-1)
                doc_pos = jnp.where(
                    last_reset >= 0, pos - last_reset, active_cache.doc_len[:, None] + pos
                )

        hist_len = max(0, max_n - 1)
        combined = jnp.concatenate([active_cache.history, ids_i32], axis=1)

        if self.ngram_tables:
            fused_ng = (
                self.ngram_tables[0]
                if len(self.ngram_tables) == 1
                else jnp.concatenate(self.ngram_tables, axis=0)
            )
            idx_list: list[jax.Array] = []
            for table_idx, order in enumerate(self.ngram_orders):
                shifts = [
                    combined[:, hist_len + offset : hist_len + offset + seq_len]
                    for offset in range(-(order - 1), 1)
                ]
                windows = jnp.stack(shifts, axis=-1)
                b_ids = _hash_ngram_windows(windows, self.ngram_buckets)
                idx_list.append(b_ids + table_idx * self.ngram_buckets)
            all_idx = jnp.stack(idx_list, axis=-1)
            orders_minus_1 = jnp.asarray([o - 1 for o in self.ngram_orders], dtype=jnp.int32)
            valid_orders = (doc_pos[..., None] >= orders_minus_1).astype(acc_dtype)[..., None]
            ng_embs = fused_ng[all_idx].astype(acc_dtype) * valid_orders
            emb = emb + jnp.sum(ng_embs, axis=-2)

        next_history = (
            combined[:, -hist_len:]
            if hist_len > 0
            else jnp.zeros((batch, 0), dtype=jnp.int32)
        )
        next_doc_len = doc_pos[:, -1] + 1
        next_cache = NGramCache(
            history=next_history,
            doc_len=next_doc_len,
            max_n=active_cache.max_n,
        )
        return emb.astype(out_dtype), next_cache

    def __call__(
        self,
        byte_ids: jax.Array,
        *,
        source_tags: jax.Array | None = None,
        mode: ModeFlag | int | jax.Array = ModeFlag.FACTUAL,
        reset_mask: jax.Array | None = None,
        doc_pos: jax.Array | None = None,
        dtype: DTypeLike | None = None,
    ) -> jax.Array:
        """Stateless full-sequence embedding call."""
        emb, _ = self.call_with_cache(
            byte_ids,
            cache=None,
            source_tags=source_tags,
            mode=mode,
            reset_mask=reset_mask,
            doc_pos=doc_pos,
            dtype=dtype,
        )
        return emb
