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

from mnemos.config.constants import ModeFlag, SpecialByte
from mnemos.kernels import WindowKVCache, rms_norm
from mnemos.nn.blocks import FastWeightBlock, FastWeightCache, WindowAttentionBlock
from mnemos.nn.layers import ByteEmbedding, Linear, NGramCache
from mnemos.ops.losses import LossOutput, _token_weights, byte_cross_entropy_with_z_loss

if TYPE_CHECKING:
    from jax.typing import DTypeLike

    from mnemos.config.engine import KernelBackend
    from mnemos.config.flat import FlatModelConfig


class FlatCache(eqx.Module):
    """Constant-size ``O(1)`` streaming inference cache for ``MnemosFlatLM``."""

    ngram: NGramCache
    layers: tuple[FastWeightCache | WindowKVCache, ...]

    @classmethod
    def init(
        cls,
        cfg: FlatModelConfig,
        batch_size: int = 1,
        *,
        compute_dtype: DTypeLike = jnp.bfloat16,
        state_dtype: DTypeLike = jnp.float32,
    ) -> FlatCache:
        """Allocate a zeroed ``O(1)`` ``FlatCache`` for ``batch_size`` streams."""
        max_n = cfg.ngram_orders[-1] if cfg.ngram_orders else 1
        ngram_cache = NGramCache.init(batch_size, max_n)
        layer_caches: list[FastWeightCache | WindowKVCache] = []
        for kind in cfg.block_pattern:
            if kind == "F":
                layer_caches.append(
                    FastWeightCache.init(
                        batch_size,
                        cfg.n_heads,
                        cfg.head_dim,
                        cfg.d_model,
                        cfg.conv_kernel,
                        compute_dtype=compute_dtype,
                        state_dtype=state_dtype,
                    )
                )
            else:
                layer_caches.append(
                    WindowKVCache.init(
                        batch_size,
                        cfg.n_heads,
                        cfg.window_size,
                        cfg.head_dim,
                        dtype=compute_dtype,
                    )
                )
        return cls(ngram=ngram_cache, layers=tuple(layer_caches))

    def memory_bytes(self) -> int:
        """Return total byte footprint of all tensor leaves in this cache."""
        leaves = jax.tree.leaves(eqx.filter(self, eqx.is_array))
        return int(sum(int(leaf.size) * int(leaf.dtype.itemsize) for leaf in leaves))


class MnemosFlatLM(eqx.Module):
    """MNEMOS v4 Phase 2/3 flat hybrid sequence model (``FFFFFFFF`` or ``FFFAFFFA``)."""

    embed: ByteEmbedding
    blocks: tuple[FastWeightBlock | WindowAttentionBlock, ...]
    final_norm: jax.Array
    lm_head: Linear
    mtp_heads: tuple[Linear, ...]
    cfg: FlatModelConfig = eqx.field(static=True)
    kernel_backend: KernelBackend = eqx.field(static=True)

    def __init__(
        self,
        cfg: FlatModelConfig,
        *,
        key: jax.Array,
        dtype: DTypeLike = jnp.bfloat16,
        kernel_backend: KernelBackend = "auto",
    ) -> None:
        resolved_dtype = jnp.dtype(dtype)
        self.cfg = cfg
        self.kernel_backend = kernel_backend
        keys = jax.random.split(key, 2 + cfg.n_layers + cfg.mtp_heads)

        self.embed = ByteEmbedding(
            cfg.d_model,
            key=keys[0],
            vocab_size=cfg.vocab_size,
            ngram_orders=cfg.ngram_orders,
            ngram_buckets=cfg.ngram_buckets,
            dtype=resolved_dtype,
        )

        blocks: list[FastWeightBlock | WindowAttentionBlock] = []
        for idx, kind in enumerate(cfg.block_pattern):
            blk_key = keys[1 + idx]
            if kind == "F":
                blocks.append(FastWeightBlock(cfg, key=blk_key, dtype=resolved_dtype))
            else:
                blocks.append(WindowAttentionBlock(cfg, key=blk_key, dtype=resolved_dtype))
        self.blocks = tuple(blocks)

        self.final_norm = jnp.ones((cfg.d_model,), dtype=resolved_dtype)
        self.lm_head = Linear(
            cfg.d_model,
            cfg.vocab_size,
            key=keys[1 + cfg.n_layers],
            use_bias=False,
            use_muon=False,
            dtype=resolved_dtype,
        )
        self.mtp_heads = tuple(
            Linear(
                cfg.d_model,
                cfg.vocab_size,
                key=keys[2 + cfg.n_layers + idx],
                use_bias=False,
                use_muon=False,
                dtype=resolved_dtype,
            )
            for idx in range(cfg.mtp_heads)
        )

    def param_count(self) -> int:
        """Return total number of scalar parameters."""
        leaves = jax.tree.leaves(eqx.filter(self, eqx.is_array))
        return int(sum(int(leaf.size) for leaf in leaves))

    def init_cache(
        self,
        batch_size: int = 1,
        *,
        state_dtype: DTypeLike = jnp.float32,
    ) -> FlatCache:
        """Allocate a fresh ``O(1)`` ``FlatCache`` matching this model's dtype and layout."""
        return FlatCache.init(
            self.cfg,
            batch_size=batch_size,
            compute_dtype=self.embed.byte_table.dtype,
            state_dtype=state_dtype,
        )

    def _run_hidden(
        self,
        byte_ids: jax.Array,
        *,
        cache: FlatCache | None = None,
        is_fresh_cache: bool = False,
        source_tags: jax.Array | None = None,
        mode: ModeFlag | int | jax.Array = ModeFlag.FACTUAL,
        reset_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, FlatCache | None]:
        effective_reset = byte_ids.astype(jnp.int32) == int(SpecialByte.BOS)
        if reset_mask is not None:
            effective_reset = effective_reset | reset_mask.astype(jnp.bool_)

        shared_doc_pos: jax.Array | None = None
        if cache is None:
            seq_len = byte_ids.shape[1]
            if seq_len == 1:
                shared_doc_pos = jnp.zeros((byte_ids.shape[0], 1), dtype=jnp.int32)
            else:
                pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
                reset_pos = jnp.where(effective_reset, pos, -1)
                last_reset = jax.lax.associative_scan(jnp.maximum, reset_pos, axis=-1)
                shared_doc_pos = jnp.where(last_reset >= 0, pos - last_reset, pos)

        if cache is None:
            h = self.embed(
                byte_ids,
                source_tags=source_tags,
                mode=mode,
                reset_mask=effective_reset,
                doc_pos=shared_doc_pos,
            )
            next_ngram = None
        else:
            h, next_ngram = self.embed.call_with_cache(
                byte_ids,
                cache=cache.ngram,
                source_tags=source_tags,
                mode=mode,
                reset_mask=effective_reset,
            )

        use_ckpt = bool(self.cfg.grad_checkpointing) and cache is None
        next_layer_caches: list[FastWeightCache | WindowKVCache] = []

        for idx, block in enumerate(self.blocks):
            layer_cache = None if cache is None else cache.layers[idx]

            def _apply_block(
                blk: FastWeightBlock | WindowAttentionBlock,
                x_in: jax.Array,
                lc: FastWeightCache | WindowKVCache | None,
            ) -> tuple[jax.Array, FastWeightCache | WindowKVCache | None]:
                if isinstance(blk, FastWeightBlock):
                    assert lc is None or isinstance(lc, FastWeightCache)
                    return blk.call_with_cache(
                        x_in,
                        cache=lc,
                        reset_mask=effective_reset,
                        doc_pos=shared_doc_pos,
                        kernel_backend=self.kernel_backend,
                    )
                assert lc is None or isinstance(lc, WindowKVCache)
                return blk.call_with_cache(
                    x_in,
                    cache=lc,
                    reset_mask=effective_reset,
                    is_fresh_cache=is_fresh_cache,
                    kernel_backend=self.kernel_backend,
                )

            if use_ckpt:
                h, next_lc = eqx.filter_checkpoint(_apply_block)(block, h, layer_cache)
            else:
                h, next_lc = _apply_block(block, h, layer_cache)

            if next_lc is not None:
                next_layer_caches.append(next_lc)

        h = rms_norm(h, self.final_norm, eps=self.cfg.rms_norm_eps)
        if cache is None:
            return h, None
        assert next_ngram is not None
        return h, FlatCache(ngram=next_ngram, layers=tuple(next_layer_caches))

    def call_with_cache(
        self,
        byte_ids: jax.Array,
        *,
        cache: FlatCache | None = None,
        is_fresh_cache: bool = False,
        source_tags: jax.Array | None = None,
        mode: ModeFlag | int | jax.Array = ModeFlag.FACTUAL,
        reset_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, FlatCache | None]:
        """Compute next-byte logits ``(B, T, V)`` updating ``FlatCache`` when provided."""
        h, next_cache = self._run_hidden(
            byte_ids,
            cache=cache,
            is_fresh_cache=is_fresh_cache,
            source_tags=source_tags,
            mode=mode,
            reset_mask=reset_mask,
        )
        return self.lm_head(h), next_cache

    def __call__(
        self,
        byte_ids: jax.Array,
        *,
        source_tags: jax.Array | None = None,
        mode: ModeFlag | int | jax.Array = ModeFlag.FACTUAL,
        reset_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Stateless full-sequence forward pass returning logits ``(B, T, V)``."""
        logits, _ = self.call_with_cache(
            byte_ids,
            cache=None,
            source_tags=source_tags,
            mode=mode,
            reset_mask=reset_mask,
        )
        return logits

    def _loss_from_hidden(
        self,
        h: jax.Array,
        input_ids: jax.Array,
        target_ids: jax.Array,
        *,
        source_tags: jax.Array | None = None,
        mode: ModeFlag | int | jax.Array = ModeFlag.FACTUAL,
        reset_mask: jax.Array | None = None,
        z_loss_weight: float = 1e-4,
        mtp_weight: float = 0.1,
    ) -> LossOutput:
        effective_reset = input_ids.astype(jnp.int32) == int(SpecialByte.BOS)
        if reset_mask is not None:
            effective_reset = effective_reset | reset_mask.astype(jnp.bool_)

        if self.kernel_backend == "pallas" or h.dtype == jnp.float64:
            logits = self.lm_head(h)
            mtp_logits = tuple(head(h) for head in self.mtp_heads) if self.mtp_heads else None
            return byte_cross_entropy_with_z_loss(
                logits,
                target_ids,
                source_tags=source_tags,
                mode=mode,
                z_loss_weight=z_loss_weight,
                ignore_index=int(SpecialByte.PAD),
                ignore_bos=True,
                reset_mask=effective_reset,
                mtp_logits=mtp_logits,
                mtp_weight=mtp_weight,
                backend=self.kernel_backend,
            )

        # Fuse LM + MTP heads into a single 16-aligned GEMM and sequence-chunk CE+Z loss
        # so large float32 logit/softmax intermediates are never materialized across full T.
        n_heads_out = 1 + len(self.mtp_heads)
        vocab = self.cfg.vocab_size
        w_cat = (
            self.lm_head.weight
            if not self.mtp_heads
            else jnp.concatenate(
                [self.lm_head.weight, *(head.weight for head in self.mtp_heads)], axis=0
            )
        )
        pad_rows = (-w_cat.shape[0]) % 16
        w_pad = jnp.pad(w_cat, ((0, pad_rows), (0, 0))) if pad_rows > 0 else w_cat
        w_pad_t = w_pad.astype(h.dtype).T

        seq_len = h.shape[1]
        doc_start = effective_reset.at[..., 0].set(True)
        seg_id = jnp.cumsum(doc_start.astype(jnp.int32), axis=-1)
        tgt_i32 = target_ids.astype(jnp.int32)
        acc_dtype = jnp.dtype(jnp.float32)
        z_w = jnp.asarray(z_loss_weight, dtype=acc_dtype)
        m_w = jnp.asarray(mtp_weight, dtype=acc_dtype)

        def _head_stats(
            lg_slice: jax.Array,
            tgt_slice: jax.Array,
            w_slice: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            lg32 = lg_slice.astype(acc_dtype)
            lse = jax.scipy.special.logsumexp(lg32, axis=-1)
            safe_t = jnp.clip(tgt_slice, 0, vocab - 1)
            t_log = jnp.take_along_axis(lg32, safe_t[..., None], axis=-1)[..., 0]
            ce_tok = lse - t_log
            return (
                jnp.sum(w_slice * ce_tok),
                jnp.sum(w_slice * jnp.square(lse)),
                jnp.sum(w_slice),
            )

        n_mtp = len(self.mtp_heads)
        chunk_t = 256 if (h.shape[0] * seq_len > 8192 and seq_len >= 512) else seq_len

        def _chunk_acc(
            h_blk: jax.Array,
            w_t_blk: jax.Array,
            s_idx: int,
            e_idx: int,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            lg_all = (h_blk @ w_t_blk)[..., : n_heads_out * vocab].reshape(
                h_blk.shape[0], h_blk.shape[1], n_heads_out, vocab
            )
            tgt0 = tgt_i32[:, s_idx:e_idx]
            tag0 = None if source_tags is None else source_tags[:, s_idx:e_idx]
            tok_w0 = _token_weights(
                tgt0,
                tag0,
                mode,
                int(SpecialByte.PAD),
                acc_dtype,
                extra_valid=tgt0 != int(SpecialByte.BOS),
            )
            ce_num, z_num, w_den = _head_stats(lg_all[:, :, 0, :], tgt0, tok_w0)
            m_ce_nums: list[jax.Array] = []
            m_z_nums: list[jax.Array] = []
            m_dens: list[jax.Array] = []
            for offset in range(1, n_mtp + 1):
                end_src = min(e_idx, seq_len - offset)
                valid_len = max(0, end_src - s_idx)
                if valid_len == 0:
                    z0 = jnp.asarray(0.0, dtype=acc_dtype)
                    m_ce_nums.append(z0)
                    m_z_nums.append(z0)
                    m_dens.append(z0)
                    continue
                t_slice = tgt_i32[:, s_idx + offset : s_idx + offset + valid_len]
                tag_slice = (
                    None
                    if source_tags is None
                    else source_tags[:, s_idx + offset : s_idx + offset + valid_len]
                )
                same_doc = (
                    seg_id[:, s_idx : s_idx + valid_len]
                    == seg_id[:, s_idx + offset : s_idx + offset + valid_len]
                )
                extra_v = (t_slice != int(SpecialByte.BOS)) & same_doc
                mw = _token_weights(
                    t_slice,
                    tag_slice,
                    mode,
                    int(SpecialByte.PAD),
                    acc_dtype,
                    extra_valid=extra_v,
                )
                mc, mz, md = _head_stats(lg_all[:, :valid_len, offset, :], t_slice, mw)
                m_ce_nums.append(mc)
                m_z_nums.append(mz)
                m_dens.append(md)
            if n_mtp == 0:
                empty = jnp.zeros((0,), dtype=acc_dtype)
                return ce_num, z_num, w_den, empty, empty, empty
            return (
                ce_num,
                z_num,
                w_den,
                jnp.stack(m_ce_nums),
                jnp.stack(m_z_nums),
                jnp.stack(m_dens),
            )

        ce_acc = jnp.asarray(0.0, dtype=acc_dtype)
        z_acc = jnp.asarray(0.0, dtype=acc_dtype)
        w_acc = jnp.asarray(0.0, dtype=acc_dtype)
        mce_acc = jnp.zeros((n_mtp,), dtype=acc_dtype)
        mz_acc = jnp.zeros((n_mtp,), dtype=acc_dtype)
        mden_acc = jnp.zeros((n_mtp,), dtype=acc_dtype)

        use_chunk_ckpt = chunk_t < seq_len
        for s_idx in range(0, seq_len, chunk_t):
            e_idx = min(seq_len, s_idx + chunk_t)
            h_blk = h[:, s_idx:e_idx, :]
            if use_chunk_ckpt:
                c_n, z_n, w_d, mc_n, mz_n, md_d = jax.checkpoint(
                    lambda hb, wt, s=s_idx, e=e_idx: _chunk_acc(hb, wt, s, e)
                )(h_blk, w_pad_t)
            else:
                c_n, z_n, w_d, mc_n, mz_n, md_d = _chunk_acc(h_blk, w_pad_t, s_idx, e_idx)
            ce_acc = ce_acc + c_n
            z_acc = z_acc + z_n
            w_acc = w_acc + w_d
            mce_acc = mce_acc + mc_n
            mz_acc = mz_acc + mz_n
            mden_acc = mden_acc + md_d

        denom = jnp.maximum(w_acc, jnp.asarray(1.0, dtype=acc_dtype))
        ce_loss = ce_acc / denom
        z_loss = z_acc / denom
        total_loss = ce_loss + z_w * z_loss

        mtp_loss = jnp.asarray(0.0, dtype=acc_dtype)
        if n_mtp > 0:
            active_terms: list[jax.Array] = []
            for idx_m in range(n_mtp):
                offset = idx_m + 1
                if offset >= seq_len:
                    continue
                md_den = jnp.maximum(mden_acc[idx_m], jnp.asarray(1.0, dtype=acc_dtype))
                active_terms.append((mce_acc[idx_m] + z_w * mz_acc[idx_m]) / md_den)
            if active_terms:
                mtp_loss = jnp.mean(jnp.stack(active_terms))
                total_loss = total_loss + m_w * mtp_loss

        bits_per_byte = ce_loss / jnp.asarray(math.log(2.0), dtype=acc_dtype)
        return LossOutput(
            total_loss=total_loss,
            ce_loss=ce_loss,
            z_loss=z_loss,
            mtp_loss=mtp_loss,
            valid_tokens=w_acc,
            bits_per_byte=bits_per_byte,
        )

    def compute_loss(
        self,
        input_ids: jax.Array,
        target_ids: jax.Array,
        *,
        source_tags: jax.Array | None = None,
        mode: ModeFlag | int | jax.Array = ModeFlag.FACTUAL,
        reset_mask: jax.Array | None = None,
        z_loss_weight: float = 1e-4,
        mtp_weight: float = 0.1,
    ) -> LossOutput:
        """Compute primary + MTP + Z-Loss with fused chunked projection and strict masking."""
        h, _ = self._run_hidden(
            input_ids,
            cache=None,
            source_tags=source_tags,
            mode=mode,
            reset_mask=reset_mask,
        )
        return self._loss_from_hidden(
            h,
            input_ids,
            target_ids,
            source_tags=source_tags,
            mode=mode,
            reset_mask=reset_mask,
            z_loss_weight=z_loss_weight,
            mtp_weight=mtp_weight,
        )

    def _position_bpb_from_logits(
        self,
        logits: jax.Array,
        target_ids: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        acc_dtype = (
            jnp.dtype(jnp.float64) if logits.dtype == jnp.float64 else jnp.dtype(jnp.float32)
        )
        logits_acc = logits.astype(acc_dtype)
        tgt_i32 = target_ids.astype(jnp.int32)
        lse = jax.scipy.special.logsumexp(logits_acc, axis=-1)
        t_log = jnp.take_along_axis(logits_acc, tgt_i32[..., None], axis=-1)[..., 0]
        bpb_bt = (lse - t_log) / jnp.asarray(math.log(2.0), dtype=acc_dtype)
        valid_bt = (tgt_i32 != int(SpecialByte.PAD)) & (tgt_i32 != int(SpecialByte.BOS))
        return bpb_bt, valid_bt

    def per_position_bpb(
        self,
        input_ids: jax.Array,
        target_ids: jax.Array,
        *,
        reset_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute per-token ``(bpb_bt, valid_mask_bt)`` in ``float32`` for memory utilization."""
        return self._position_bpb_from_logits(self(input_ids, reset_mask=reset_mask), target_ids)

    def eval_loss_and_position_bpb(
        self,
        input_ids: jax.Array,
        target_ids: jax.Array,
        *,
        reset_mask: jax.Array | None = None,
        z_loss_weight: float = 1e-4,
        mtp_weight: float = 0.1,
    ) -> tuple[LossOutput, jax.Array, jax.Array]:
        """Compute ``LossOutput`` and ``(bpb_bt, valid_bt)`` in a single backbone pass."""
        h, _ = self._run_hidden(input_ids, cache=None, mode=ModeFlag.FACTUAL, reset_mask=reset_mask)
        loss_out = self._loss_from_hidden(
            h,
            input_ids,
            target_ids,
            mode=ModeFlag.FACTUAL,
            reset_mask=reset_mask,
            z_loss_weight=z_loss_weight,
            mtp_weight=mtp_weight,
        )
        bpb_bt, valid_bt = self._position_bpb_from_logits(self.lm_head(h), target_ids)
        return loss_out, bpb_bt, valid_bt
