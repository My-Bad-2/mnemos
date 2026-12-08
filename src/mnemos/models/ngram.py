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
from safetensors.numpy import load_file, save_file

from mnemos.io.atomic import atomic_write_via_temp_path
from mnemos.kernels.norms import rms_norm
from mnemos.nn.layers import Linear, SwiGLU

if TYPE_CHECKING:
    from pathlib import Path

    from jax.typing import DTypeLike

    from mnemos.config.phase1 import Phase1ModelConfig
    from mnemos.data.loader import ShardCorpus


class ByteBigram:
    """Model A: exact single-pass vectorized byte bigram baseline (zero gradient training)."""

    def __init__(
        self,
        counts: np.ndarray,
        unigram_counts: np.ndarray,
        *,
        smoothing: float = 1.0,
    ) -> None:
        if counts.ndim != 2 or counts.shape[0] != counts.shape[1]:
            raise ValueError(f"Expected square (V, V) counts, got {counts.shape}")
        self.counts = np.asarray(counts, dtype=np.int64)
        self.unigram_counts = np.asarray(unigram_counts, dtype=np.int64)
        self.vocab_size = int(self.counts.shape[0])
        self.smoothing = float(smoothing)

    @classmethod
    def fit_corpus(
        cls,
        corpus: ShardCorpus,
        *,
        vocab_size: int = 256,
        smoothing: float = 1.0,
        chunk_bytes: int = 4 * 1024 * 1024,
    ) -> ByteBigram:
        """Fit bigram and unigram count tables over ``corpus`` in a single linear pass."""
        counts_flat = np.zeros((vocab_size * vocab_size,), dtype=np.int64)
        unigram_counts = np.zeros((vocab_size,), dtype=np.int64)
        prev_tail: int | None = None

        for chunk in corpus.iter_byte_chunks(chunk_bytes=chunk_bytes):
            if chunk.size == 0:
                continue
            unigram_counts += np.bincount(chunk, minlength=vocab_size)
            if prev_tail is not None:
                counts_flat[prev_tail * vocab_size + int(chunk[0])] += 1
            if chunk.size >= 2:
                prev_u32 = chunk[:-1].astype(np.int64)
                nxt_u32 = chunk[1:].astype(np.int64)
                pairs = prev_u32 * vocab_size + nxt_u32
                counts_flat += np.bincount(pairs, minlength=vocab_size * vocab_size)
            prev_tail = int(chunk[-1])

        return cls(
            counts=counts_flat.reshape((vocab_size, vocab_size)),
            unigram_counts=unigram_counts,
            smoothing=smoothing,
        )

    def log2_probs(self) -> np.ndarray:
        """Compute add-alpha smoothed ``log2 P(next | prev)`` table in ``float64``."""
        counts_f64 = self.counts.astype(np.float64) + self.smoothing
        row_sums = counts_f64.sum(axis=1, keepdims=True)
        return np.log2(counts_f64 / row_sums)

    def evaluate_corpus_bpb(
        self,
        corpus: ShardCorpus,
        *,
        max_bytes: int | None = None,
        chunk_bytes: int = 4 * 1024 * 1024,
    ) -> float:
        """Evaluate exact ``float64`` bigram cross-entropy in bits per byte over ``corpus``."""
        log2_table = self.log2_probs()
        total_nll_bits = 0.0
        total_pairs = 0
        prev_tail: int | None = None

        for chunk in corpus.iter_byte_chunks(chunk_bytes=chunk_bytes):
            if chunk.size == 0:
                continue
            if prev_tail is not None:
                if max_bytes is not None and total_pairs >= max_bytes:
                    break
                total_nll_bits -= float(log2_table[prev_tail, int(chunk[0])])
                total_pairs += 1
            if chunk.size >= 2:
                avail = chunk.size - 1
                if max_bytes is not None:
                    remain = max_bytes - total_pairs
                    if remain <= 0:
                        break
                    take = min(avail, remain)
                else:
                    take = avail
                prev_arr = chunk[:take]
                nxt_arr = chunk[1 : take + 1]
                total_nll_bits -= float(np.sum(log2_table[prev_arr, nxt_arr], dtype=np.float64))
                total_pairs += take
                if max_bytes is not None and total_pairs >= max_bytes:
                    break
            prev_tail = int(chunk[-1])

        if total_pairs == 0:
            raise ValueError("Corpus has fewer than 2 bytes; cannot evaluate bigram BPB.")
        return total_nll_bits / float(total_pairs)

    @staticmethod
    def unigram_entropy_corpus(
        corpus: ShardCorpus,
        *,
        vocab_size: int = 256,
        max_bytes: int | None = None,
        chunk_bytes: int = 4 * 1024 * 1024,
    ) -> float:
        """Compute empirical ``float64`` Shannon unigram entropy (bits/byte) over ``corpus``."""
        counts = np.zeros((vocab_size,), dtype=np.int64)
        seen = 0
        for chunk in corpus.iter_byte_chunks(chunk_bytes=chunk_bytes):
            if max_bytes is not None:
                remain = max_bytes - seen
                if remain <= 0:
                    break
                if chunk.size > remain:
                    chunk = chunk[:remain]
            if chunk.size == 0:
                continue
            counts += np.bincount(chunk, minlength=vocab_size)
            seen += int(chunk.size)
        if seen == 0:
            raise ValueError("Cannot compute unigram entropy on an empty corpus.")
        nz = counts[counts > 0].astype(np.float64)
        probs = nz / float(seen)
        return float(-np.sum(probs * np.log2(probs), dtype=np.float64))

    def save(self, path: Path | str) -> Path:
        """Atomically save bigram counts and smoothing via ``safetensors.numpy``."""
        tensors = {
            "counts": np.ascontiguousarray(self.counts),
            "unigram_counts": np.ascontiguousarray(self.unigram_counts),
            "smoothing": np.asarray([self.smoothing], dtype=np.float64),
        }
        return atomic_write_via_temp_path(path, lambda tmp: save_file(tensors, str(tmp)))

    @classmethod
    def load(cls, path: Path | str) -> ByteBigram:
        """Load a ``ByteBigram`` model from a ``.safetensors`` file."""
        tensors = load_file(str(path))
        return cls(
            counts=tensors["counts"],
            unigram_counts=tensors["unigram_counts"],
            smoothing=float(tensors["smoothing"][0]),
        )


class ByteMLP(eqx.Module):
    """Model B: fixed-context byte-level MLP (positional embeddings, RMSNorm, SwiGLU/GELU)."""

    embed_table: jax.Array
    pos_embed: jax.Array | None
    block_norms: tuple[jax.Array | None, ...]
    swiglu_blocks: tuple[SwiGLU, ...]
    hidden_layers: tuple[Linear, ...]
    final_norm: jax.Array | None
    head: Linear
    cfg: Phase1ModelConfig = eqx.field(static=True)
    vocab_size: int = eqx.field(static=True)
    context_len: int = eqx.field(static=True)
    embed_dim: int = eqx.field(static=True)
    activation: str = eqx.field(static=True)
    use_residual: bool = eqx.field(static=True)
    rms_norm_eps: float = eqx.field(static=True)

    def __init__(
        self,
        cfg: Phase1ModelConfig,
        *,
        key: jax.Array,
        dtype: DTypeLike = jnp.bfloat16,
    ) -> None:
        resolved_dtype = jnp.dtype(dtype)
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.context_len = cfg.context_len
        self.embed_dim = cfg.embed_dim
        self.activation = cfg.activation
        self.use_residual = cfg.use_residual
        self.rms_norm_eps = cfg.rms_norm_eps

        keys = jax.random.split(key, 3 + len(cfg.hidden_dims))
        self.embed_table = (
            jax.random.normal(keys[0], (cfg.vocab_size, cfg.embed_dim), dtype=jnp.float32) * 0.02
        ).astype(resolved_dtype)
        self.pos_embed = (
            (
                jax.random.normal(keys[1], (cfg.context_len, cfg.embed_dim), dtype=jnp.float32)
                * 0.02
            ).astype(resolved_dtype)
            if cfg.use_pos_embed
            else None
        )

        d_in = cfg.context_len * cfg.embed_dim
        res_depth = len(cfg.hidden_dims) if cfg.use_residual else None
        norms: list[jax.Array | None] = []
        swiglu: list[SwiGLU] = []
        linear_layers: list[Linear] = []

        if cfg.activation == "swiglu":
            for idx, h_dim in enumerate(cfg.hidden_dims):
                norms.append(
                    jnp.ones((d_in,), dtype=resolved_dtype) if cfg.use_rms_norm else None
                )
                swiglu.append(
                    SwiGLU(
                        d_in,
                        h_dim,
                        key=keys[2 + idx],
                        residual_depth=res_depth,
                        dtype=resolved_dtype,
                    )
                )
            out_dim = d_in
        else:
            in_dim = d_in
            for idx, h_dim in enumerate(cfg.hidden_dims):
                norms.append(
                    jnp.ones((in_dim,), dtype=resolved_dtype) if cfg.use_rms_norm else None
                )
                linear_layers.append(
                    Linear(
                        in_dim,
                        h_dim,
                        key=keys[2 + idx],
                        use_bias=cfg.use_bias,
                        use_muon=False,
                        residual_depth=res_depth if h_dim == in_dim else None,
                        dtype=resolved_dtype,
                    )
                )
                in_dim = h_dim
            out_dim = in_dim

        self.block_norms = tuple(norms)
        self.swiglu_blocks = tuple(swiglu)
        self.hidden_layers = tuple(linear_layers)
        self.final_norm = jnp.ones((out_dim,), dtype=resolved_dtype) if cfg.use_rms_norm else None

        head = Linear(
            out_dim,
            cfg.vocab_size,
            key=keys[-1],
            use_bias=cfg.use_bias,
            use_muon=False,
            dtype=resolved_dtype,
        )
        if cfg.use_bias and head.bias is not None:
            init_bias = jnp.full(
                (cfg.vocab_size,),
                -math.log(cfg.vocab_size),
                dtype=resolved_dtype,
            )
            head = eqx.tree_at(lambda m: m.bias, head, init_bias)
        self.head = head

    def reset_parameters(self, *, key: jax.Array) -> ByteMLP:
        """Re-initialize all parameters with a fresh PRNG key preserving static config."""
        return ByteMLP(self.cfg, key=key, dtype=self.embed_table.dtype)

    def param_count(self) -> int:
        """Return total number of scalar parameters."""
        leaves = jax.tree.leaves(eqx.filter(self, eqx.is_array))
        return int(sum(leaf.size for leaf in leaves))

    def __call__(self, context: jax.Array) -> jax.Array:
        """Compute next-byte logits ``(B, vocab_size)`` from ``(B, context_len)`` byte IDs."""
        batch_size = context.shape[0]
        one_hot = jax.nn.one_hot(
            context.astype(jnp.int32),
            self.vocab_size,
            dtype=self.embed_table.dtype,
        )
        emb = one_hot @ self.embed_table
        if self.pos_embed is not None:
            acc_dtype = (
                jnp.dtype(jnp.float64)
                if emb.dtype == jnp.float64
                else jnp.dtype(jnp.float32)
            )
            emb = (
                emb.astype(acc_dtype) + self.pos_embed.astype(acc_dtype)[None, :, :]
            ).astype(emb.dtype)
        h = emb.reshape(batch_size, self.context_len * self.embed_dim)

        if self.activation == "swiglu":
            for norm_w, blk in zip(self.block_norms, self.swiglu_blocks, strict=True):
                x_in = rms_norm(h, norm_w, eps=self.rms_norm_eps) if norm_w is not None else h
                out = blk(x_in)
                h = h + out if self.use_residual else out
        else:
            for norm_w, layer in zip(self.block_norms, self.hidden_layers, strict=True):
                x_in = rms_norm(h, norm_w, eps=self.rms_norm_eps) if norm_w is not None else h
                out = jax.nn.gelu(layer(x_in), approximate=True)
                h = h + out if (self.use_residual and out.shape[-1] == h.shape[-1]) else out

        if self.final_norm is not None:
            h = rms_norm(h, self.final_norm, eps=self.rms_norm_eps)
        return self.head(h)

    def compute_loss(
        self,
        context: jax.Array,
        target: jax.Array,
        *,
        z_loss_weight: float = 1e-4,
        mask: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Compute ``(total_loss, ce_loss, z_loss, bpb)`` via single-pass ``logsumexp``."""
        logits = self(context)
        acc_dtype = (
            jnp.dtype(jnp.float64)
            if logits.dtype == jnp.float64
            else jnp.dtype(jnp.float32)
        )
        logits_acc = logits.astype(acc_dtype)
        lse = jax.nn.logsumexp(logits_acc, axis=-1)
        tgt_idx = target.astype(jnp.int32)[:, None]
        target_logits = jnp.take_along_axis(logits_acc, tgt_idx, axis=-1)[:, 0]

        ce_tok = lse - target_logits
        z_tok = jnp.square(lse)

        if mask is None:
            ce_loss = jnp.mean(ce_tok)
            z_loss = jnp.mean(z_tok)
        else:
            w = mask.astype(acc_dtype)
            denom = jnp.maximum(jnp.sum(w), jnp.asarray(1.0, dtype=acc_dtype))
            ce_loss = jnp.sum(ce_tok * w) / denom
            z_loss = jnp.sum(z_tok * w) / denom

        total_loss = ce_loss + jnp.asarray(z_loss_weight, dtype=acc_dtype) * z_loss
        bpb = ce_loss / jnp.asarray(math.log(2.0), dtype=acc_dtype)
        return total_loss, ce_loss, z_loss, bpb
