from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import load_file as load_safetensors_np, save_file as save_safetensors_np
from torch import nn

from mnemos.config import Phase1ModelConfig

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor

    from mnemos.data.loader import ShardCorpus


LN2: float = math.log(2.0)


@dataclass(frozen=True, slots=True)
class ByteMLPLoss:
    """Structured loss output from `ByteMLP.compute_loss`."""

    total_loss: Tensor  # Scalar optimization objective (ce_loss + z_loss_weight * z_loss)
    ce_loss: Tensor  # Scalar cross-entropy in nats
    z_loss: Tensor  # Scalar mean(logsumexp(logits)^2)
    bpb: Tensor  # Scalar bits-per-byte (ce_loss / ln(2))


class ByteBigram:
    """Model A: Single-pass 256x256 byte bigram table with add-alpha smoothing.

    Uses vectorized `np.bincount` over packed `(prev << 8) | next` pairs and stores counts as i64 with zero-pickle
    `safetensors` persistence.
    """

    __slots__ = ("_counts", "_log2_probs", "_smoothing", "_total_transitions", "_vocab_size")

    def __init__(self, *, vocab_size: int = 256, smoothing: float = 1.0) -> None:
        if vocab_size < 256:
            raise ValueError(f"`vocab_size` must be >= 256, got {vocab_size}.")
        if smoothing <= 0.0:
            raise ValueError(f"`smoothing` must be strictly positive, got {smoothing}.")

        self._vocab_size = vocab_size
        self._smoothing = smoothing
        self._counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)
        self._total_transitions = 0
        self._log2_probs: np.ndarray | None = None

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def smoothing(self) -> float:
        return self._smoothing

    @property
    def counts(self) -> np.ndarray:
        return self._counts

    @property
    def total_transitions(self) -> int:
        return self._total_transitions

    def _invalidate_cache(self) -> None:
        self._log2_probs = None

    def update_from_array(self, data: np.ndarray, *, prev_byte: int | None = None) -> int | None:
        """Accumulate bigram counts from a 1-D `uint8` array in a single vectorized pass.

        Pass `prev_byte` from the tail of the previous shard to preserve exact cross-shard counts.
        Returns the last byte of `data` (or `prev_byte` if `data` is empty).
        """
        arr = np.asarray(data, dtype=np.uint8)
        n = arr.shape[0]
        if n == 0:
            return prev_byte

        self._invalidate_cache()
        v = self._vocab_size

        if prev_byte is not None:
            self._counts[prev_byte, int(arr[0])] += 1
            self._total_transitions += 1

        if n > 1:
            prev = arr[:-1].astype(np.int32, copy=False)
            nxt = arr[1:].astype(np.int32, copy=False)
            pairs = prev * v + nxt
            hist = np.bincount(pairs, minlength=v * v).reshape(v, v)
            self._counts += hist
            self._total_transitions += n - 1

        return int(arr[-1])

    def fit_bytes(self, raw: bytes | bytearray | memoryview | np.ndarray) -> ByteBigram:
        """Count all consecutive byte transitions in a contiguous byte buffer."""
        arr = raw if isinstance(raw, np.ndarray) else np.frombuffer(raw, dtype=np.uint8)
        self.update_from_array(arr)
        return self

    def fit_corpus(self, corpus: ShardCorpus) -> ByteBigram:
        """Count all consecutive byte transitions across every shard of `corpus` in one pass."""
        prev_byte: int | None = None
        for shard in corpus.iter_shard_arrays():
            prev_byte = self.update_from_array(shard, prev_byte=prev_byte)
        return self

    @property
    def log2_probs(self) -> np.ndarray:
        """Cached `(V, V)` `float64` matrix of `log2 P(next | prev)` with add-alpha smoothing."""
        if self._log2_probs is None:
            smoothed = self._counts.astype(np.float64) + self._smoothing
            row_sums = smoothed.sum(axis=1, keepdims=True)
            self._log2_probs = np.log2(smoothed) - np.log2(row_sums)
        return self._log2_probs

    def evaluate_bpb_arrays(self, arrays: Iterable[np.ndarray]) -> tuple[float, int]:
        """Compute exact held-out bigram BPB across an iterable of `uint8` arrays.

        Returns `(bpb, num_transitions)`.
        """
        log2_p = self.log2_probs
        total_bits = 0.0
        total_pairs = 0
        prev_byte: int | None = None

        for raw in arrays:
            arr = np.asarray(raw, dtype=np.uint8)
            n = arr.shape[0]
            if n == 0:
                continue
            if prev_byte is not None:
                total_bits -= float(log2_p[prev_byte, int(arr[0])])
                total_pairs += 1
            if n > 1:
                total_bits -= float(log2_p[arr[:-1], arr[1:]].sum(dtype=np.float64))
                total_pairs += n - 1
            prev_byte = int(arr[-1])

        if total_pairs == 0:
            raise ValueError("Cannot evaluate bigram BPB on fewer than 2 total bytes.")
        return total_bits / total_pairs, total_pairs

    def evaluate_corpus_bpb(self, corpus: ShardCorpus) -> tuple[float, int]:
        """Compute exact held-out bigram BPB over all shards of `corpus`."""
        return self.evaluate_bpb_arrays(corpus.iter_shard_arrays())

    @staticmethod
    def unigram_entropy_arrays(
        arrays: Iterable[np.ndarray], *, vocab_size: int = 256
    ) -> tuple[float, int]:
        """Compute empirical unigram Shannon entropy (BPB) of an evaluation split."""
        counts = np.zeros(vocab_size, dtype=np.int64)
        total_bytes = 0
        for raw in arrays:
            arr = np.asarray(raw, dtype=np.uint8)
            if arr.size == 0:
                continue
            counts += np.bincount(arr, minlength=vocab_size)
            total_bytes += arr.size

        if total_bytes == 0:
            raise ValueError("Cannot compute unigram entropy on 0 bytes.")

        nz = counts[counts > 0].astype(np.float64)
        probs = nz / float(total_bytes)
        entropy_bpb = float(-np.sum(probs * np.log2(probs)))
        return entropy_bpb, total_bytes

    @staticmethod
    def unigram_entropy_corpus(corpus: ShardCorpus) -> tuple[float, int]:
        """Compute empirical unigram Shannon entropy (BPB) of `corpus`."""
        return ByteBigram.unigram_entropy_arrays(corpus.iter_shard_arrays())

    def forward_logits(self, context: Tensor) -> Tensor:
        """Return `(B, V)` natural-log probabilities conditioned on `context[:, -1]`."""
        if context.ndim != 2:
            raise ValueError(f"Expected 2-D context (B, T), got {tuple(context.shape)}.")
        log_p_nats = torch.from_numpy(self.log2_probs * LN2).to(
            device=context.device,
            dtype=torch.float32,
        )
        return log_p_nats[context[:, -1]]

    def save(self, path: Path | str) -> Path:
        """Save count table and smoothing hyperparameter to a `safetensors` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_safetensors_np(
            {"counts": np.ascontiguousarray(self._counts, dtype=np.int64)},
            str(out_path),
            metadata={
                "vocab_size": str(self._vocab_size),
                "smoothing": repr(self._smoothing),
                "total_transitions": str(self._total_transitions),
            },
        )
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> ByteBigram:
        """Load a `ByteBigram` from a `safetensors` file."""
        from safetensors import safe_open

        in_path = Path(path)
        with safe_open(str(in_path), framework="numpy") as fh:
            meta = fh.metadata() or {}
        tensors = load_safetensors_np(str(in_path))
        counts = tensors["counts"]
        vocab_size = int(meta.get("vocab_size", counts.shape[0]))
        smoothing = float(meta.get("smoothing", 1.0))

        model = cls(vocab_size=vocab_size, smoothing=smoothing)
        model._counts = counts.astype(np.int64, copy=True)
        model._total_transitions = int(model._counts.sum())
        return model


class ByteMLP(nn.Module):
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
        """Deterministic, fan-in-scaled initialization"""
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        for layer in self.hidden:
            assert isinstance(layer, nn.Linear)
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

        x = self.embed(context).reshape(context.shape[0], -1)
        for layer in self.hidden:
            x = F.gelu(layer(x), approximate="tanh")
        return self.lm_head(x)

    def compute_loss(self, context: Tensor, target: Tensor, *, z_loss_weight: float = 0.0) -> ByteMLPLoss:
        """Compute cross-entropy (nats), optional z-loss, and bits-per-byte (BPB)."""
        logits = self.forward(context)

        logits_acc = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
        log_z = torch.logsumexp(logits_acc, dim=-1)
        target_logits = logits_acc.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
        ce_loss = (log_z - target_logits).mean()
        z_loss = log_z.square().mean()
        total_loss = ce_loss + z_loss_weight * z_loss if z_loss_weight > 0.0 else ce_loss
        bpb = ce_loss / LN2
        return ByteMLPLoss(total_loss=total_loss, ce_loss=ce_loss, z_loss=z_loss, bpb=bpb)
