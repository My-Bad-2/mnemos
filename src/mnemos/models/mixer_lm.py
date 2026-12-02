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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast, overload

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from mnemos.config import ModeFlag, Phase2ModelConfig, SpecialByte
from mnemos.kernels import fused_add_rms_norm, fused_ce_z_loss, require_cuda
from mnemos.models.bigram import LN2
from mnemos.nn.block import FastWeightBlock
from mnemos.nn.layers import Linear
from mnemos.nn.ngram_embed import MnemosByteEmbedding, NGramCache
from mnemos.ops.delta_rule import FlaVarlenMeta, prepare_fla_varlen
from mnemos.ops.losses import _build_mode_weight_matrix
from mnemos.ops.norms import RMSNorm

if TYPE_CHECKING:
    from mnemos.nn.mixer import MixerLayerState
    from mnemos.ops.delta_rule import DeltaRuleMode

_BOS_ID: int = int(SpecialByte.BOS)  # 256
_PAD_ID: int = int(SpecialByte.PAD)  # 258


@dataclass(frozen=True, slots=True)
class MixerCache:
    """Constant O(1)-memory streaming cache for `MnemosMixerLM`."""

    ngram: NGramCache | None
    layers: tuple[MixerLayerState, ...]
    seq_pos: int = 0

    def memory_bytes(self) -> int:
        """Total live tensor memory (in bytes) held by this cache across all streams."""
        total = 0
        if self.ngram is not None:
            total += self.ngram.prev_bytes.numel() * self.ngram.prev_bytes.element_size()
            total += self.ngram.prev_resets.numel() * self.ngram.prev_resets.element_size()
        for layer in self.layers:
            total += layer.conv_state.numel() * layer.conv_state.element_size()
            total += layer.conv_resets.numel() * layer.conv_resets.element_size()
            total += layer.fast_state.numel() * layer.fast_state.element_size()
        return total


@dataclass(frozen=True, slots=True)
class MixerLossOutput:
    """Structured loss output from `MnemosMixerLM.compute_loss` (zero forced GPU-CPU syncs)."""

    total_loss: Tensor  # Scalar optimization objective (ce_loss + z_loss)
    ce_loss: Tensor  # Scalar cross-entropy in nats over valid target positions
    z_loss: Tensor  # Scalar weighted z-loss (z_loss_weight * mean(logsumexp(logits)^2)) over valid targets
    bpb: Tensor  # Scalar bits-per-byte (ce_loss / ln(2))
    active_tokens: Tensor  # 0-D on-device count of valid unmasked target positions

    @property
    def num_tokens(self) -> int:
        """Synchronize `active_tokens` to a Python `int` only when explicitly inspected."""
        return int(self.active_tokens.item())


class MnemosMixerLM(nn.Module):
    """MNEMOS Phase 2+ hybrid fast-weight language model (`byte` + hashed n-gram + delta-rule blocks)."""

    _mode_weight_table: Tensor

    def __init__(self, config: Phase2ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or Phase2ModelConfig()

        self.embed = MnemosByteEmbedding.from_config(self.config)
        self.blocks = nn.ModuleList(
            [FastWeightBlock.from_config(self.config) for _ in range(self.config.n_layers)]
        )
        self.final_norm = RMSNorm(self.config.d_model, eps=self.config.rms_norm_eps)
        self.lm_head = Linear(
            self.config.d_model, self.config.vocab_size, bias=False, use_muon=False
        )
        if self.config.tie_embeddings:
            self.lm_head.weight = cast("nn.Parameter", self.embed.byte_embed.byte_table.weight)
        self.register_buffer("_mode_weight_table", _build_mode_weight_matrix(), persistent=False)

    def reset_parameters(self) -> None:
        """Re-initialize all weights."""
        self.embed.reset_parameters()
        for block in self.blocks:
            assert isinstance(block, FastWeightBlock)
            block.reset_parameters()
        self.final_norm.reset_parameters()
        if not self.config.tie_embeddings:
            self.lm_head.reset_parameters()

    @property
    def num_parameters(self) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
        return total

    @property
    def non_embed_parameters(self) -> int:
        """Parameter count excluding input embedding tables (matches Plan §7.8 19.03M figure)."""
        embed_ids = {id(p) for p in self.embed.parameters()}
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            pid = id(p)
            if pid not in embed_ids and pid not in seen:
                seen.add(pid)
                total += p.numel()
        return total

    def flops_per_byte(self) -> float:
        """Analytical forward FLOPs per byte (~2 * non_embed_params + delta-rule state ops)."""
        c = self.config
        dense_flops = 2.0 * self.non_embed_parameters
        state_flops = c.n_layers * 6.0 * c.n_heads * (c.head_dim**2)
        return dense_flops + state_flops

    @overload
    def forward(
        self,
        input_ids: Tensor,
        *,
        reset_mask: Tensor | None = None,
        source_tags: Tensor | None = None,
        mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
        cache: MixerCache | None = None,
        scan_mode: DeltaRuleMode = "auto",
        return_cache: Literal[False] = False,
        cu_seqlens: Tensor | None = None,
        chunk_indices: Tensor | None = None,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        input_ids: Tensor,
        *,
        reset_mask: Tensor | None = None,
        source_tags: Tensor | None = None,
        mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
        cache: MixerCache | None = None,
        scan_mode: DeltaRuleMode = "auto",
        return_cache: Literal[True],
        cu_seqlens: Tensor | None = None,
        chunk_indices: Tensor | None = None,
    ) -> tuple[Tensor, MixerCache]: ...

    def _encode_hidden(
        self,
        input_ids: Tensor,
        *,
        reset_mask: Tensor | None = None,
        source_tags: Tensor | None = None,
        mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
        cache: MixerCache | None = None,
        scan_mode: DeltaRuleMode = "auto",
        return_cache: bool = False,
        cu_seqlens: Tensor | None = None,
        chunk_indices: Tensor | None = None,
    ) -> tuple[Tensor, NGramCache | None, list[MixerLayerState]]:
        require_cuda(input_ids, "input_ids")
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2-D input_ids (B, T), got {tuple(input_ids.shape)}")

        if cache is not None and len(cache.layers) != len(self.blocks):
            raise ValueError(f"Cache has {len(cache.layers)} layers, expected {len(self.blocks)}.")

        bos_mask = input_ids == _BOS_ID
        eff_reset = (
            bos_mask
            if reset_mask is None
            else (reset_mask.to(device=input_ids.device, dtype=torch.bool) | bos_mask)
        )

        x, next_ngram = self.embed(
            input_ids,
            source_tags=source_tags,
            mode=mode,
            reset_mask=eff_reset,
            cache=cache.ngram if cache is not None else None,
        )

        if torch.is_autocast_enabled("cuda"):
            x = x.to(dtype=torch.get_autocast_dtype("cuda"))

        use_ckpt = (
            self.training
            and self.config.use_full_checkpointing
            and cache is None
            and not return_cache
        )

        fla_varlen: FlaVarlenMeta | None = None
        if (
            cache is None
            and not return_cache
            and self.config.scalar_gates
            and scan_mode in ("auto", "chunkwise")
            and x.dtype != torch.float64
        ):
            if cu_seqlens is not None and chunk_indices is not None:
                fla_varlen = FlaVarlenMeta(
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=None,
                    chunk_indices=chunk_indices,
                )
            else:
                fla_varlen = prepare_fla_varlen(eff_reset, chunk_size=self.config.chunk_size)

        next_layers: list[MixerLayerState] = []

        if use_ckpt:
            for block in self.blocks:
                assert isinstance(block, FastWeightBlock)

                def _run_block(
                    hidden: Tensor,
                    r_mask: Tensor | None,
                    cu_seq: Tensor | None,
                    chunk_idx: Tensor | None,
                    start_idx: Tensor | None,
                    row_end: Tensor | None,
                    blk: FastWeightBlock = block,
                ) -> Tensor:
                    meta = (
                        FlaVarlenMeta(
                            cu_seqlens=cu_seq,
                            cu_seqlens_cpu=None,
                            chunk_indices=chunk_idx,
                            start_idx=start_idx,
                            row_end=row_end,
                        )
                        if cu_seq is not None
                        else None
                    )
                    y_blk, _ = blk(
                        hidden,
                        reset_mask=r_mask,
                        scan_mode=scan_mode,
                        fla_varlen=meta,
                        need_state=False,
                    )
                    return y_blk

                x = cast(
                    "Tensor",
                    grad_checkpoint(
                        _run_block,
                        x,
                        eff_reset,
                        fla_varlen.cu_seqlens if fla_varlen is not None else None,
                        fla_varlen.chunk_indices if fla_varlen is not None else None,
                        fla_varlen.start_idx if fla_varlen is not None else None,
                        fla_varlen.row_end if fla_varlen is not None else None,
                        use_reentrant=False,
                    ),
                )
            return self.final_norm(x), next_ngram, next_layers

        residual: Tensor | None = None
        for idx, block in enumerate(self.blocks):
            assert isinstance(block, FastWeightBlock)
            layer_state = cache.layers[idx] if cache is not None else None
            x, residual, next_st = block.forward_with_residual(
                x,
                residual,
                reset_mask=eff_reset,
                state=layer_state,
                scan_mode=scan_mode,
                fla_varlen=fla_varlen,
                need_state=return_cache,
            )
            if return_cache:
                next_layers.append(next_st)

        if residual is not None:
            normed, _ = fused_add_rms_norm(
                x, residual, self.final_norm.weight, eps=self.final_norm.eps
            )
        else:
            normed = self.final_norm(x)
        return normed, next_ngram, next_layers

    def forward(
        self,
        input_ids: Tensor,
        *,
        reset_mask: Tensor | None = None,
        source_tags: Tensor | None = None,
        mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
        cache: MixerCache | None = None,
        scan_mode: DeltaRuleMode = "auto",
        return_cache: bool = False,
        cu_seqlens: Tensor | None = None,
        chunk_indices: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, MixerCache]:
        """Forward pass mapping `(B, T)` byte/control IDs to `(B, T, vocab_size)` logits."""
        normed_x, next_ngram, next_layers = self._encode_hidden(
            input_ids,
            reset_mask=reset_mask,
            source_tags=source_tags,
            mode=mode,
            cache=cache,
            scan_mode=scan_mode,
            return_cache=return_cache,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        logits = self.lm_head(normed_x)
        if not return_cache:
            return logits

        prev_pos = cache.seq_pos if cache is not None else 0
        next_cache = MixerCache(
            ngram=next_ngram,
            layers=tuple(next_layers),
            seq_pos=prev_pos + int(input_ids.shape[1]),
        )
        return logits, next_cache

    def per_position_bpb(
        self,
        input_ids: Tensor,
        targets: Tensor,
        *,
        reset_mask: Tensor | None = None,
        source_tags: Tensor | None = None,
        mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
        scan_mode: DeltaRuleMode = "auto",
        cu_seqlens: Tensor | None = None,
        chunk_indices: Tensor | None = None,
    ) -> Tensor:
        """Compute `(B, T)` per-position cross-entropy in bits."""
        logits = self.forward(
            input_ids,
            reset_mask=reset_mask,
            source_tags=source_tags,
            mode=mode,
            scan_mode=scan_mode,
            return_cache=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        logits_acc = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
        log_z = torch.logsumexp(logits_acc, dim=-1)
        tgt_logits = logits_acc.gather(dim=-1, index=targets.to(torch.long).unsqueeze(-1)).squeeze(
            -1
        )
        return (log_z - tgt_logits) / LN2

    def _resolve_loss_weights(
        self,
        tgt: Tensor,
        logits_acc: Tensor,
        *,
        source_tags: Tensor | None,
        mode: ModeFlag | int | Tensor,
        ignore_bos_targets: bool,
    ) -> tuple[Tensor, Tensor]:
        """Build `(weights, active_tokens)` combining target validity and provenance masking."""
        valid = (tgt < _BOS_ID) if ignore_bos_targets else tgt.ne(_PAD_ID)
        if source_tags is None:
            weights = valid.to(dtype=logits_acc.dtype)
            return weights, valid.sum()

        if source_tags.shape != tgt.shape:
            raise ValueError(
                f"Expected source_tags shape {tuple(tgt.shape)}, got {tuple(source_tags.shape)}."
            )
        table = self._mode_weight_table.to(device=tgt.device, dtype=logits_acc.dtype)
        tags_long = source_tags.to(device=tgt.device, dtype=torch.long)
        if isinstance(mode, (int, ModeFlag)):
            tag_weights = table[int(ModeFlag(mode))][tags_long]
        else:
            mode_idx = mode.to(device=tgt.device, dtype=torch.long)
            if mode_idx.ndim == 0:
                tag_weights = table[mode_idx][tags_long]
            elif mode_idx.ndim == 1 and mode_idx.shape[0] == tgt.shape[0]:
                tag_weights = table[mode_idx].gather(1, tags_long)
            else:
                raise ValueError(
                    f"Expected scalar or ({tgt.shape[0]},) mode tensor, got {tuple(mode_idx.shape)}."
                )

        weights = torch.where(valid, tag_weights, 0.0)
        return weights, (weights > 0.0).sum()

    def compute_loss(
        self,
        input_ids: Tensor,
        targets: Tensor,
        *,
        reset_mask: Tensor | None = None,
        source_tags: Tensor | None = None,
        mode: ModeFlag | int | Tensor = ModeFlag.FACTUAL,
        z_loss_weight: float = 1e-4,
        ignore_bos_targets: bool = True,
        scan_mode: DeltaRuleMode = "auto",
        cu_seqlens: Tensor | None = None,
        chunk_indices: Tensor | None = None,
    ) -> MixerLossOutput:
        """Compute cross-entropy, z-loss, and BPB with zero host syncs and exact provenance gating."""
        if targets.shape != input_ids.shape:
            raise ValueError(
                f"Expected targets shape {tuple(input_ids.shape)}, got {tuple(targets.shape)}."
            )
        if z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be non-negative, got {z_loss_weight}.")

        logits = self.forward(
            input_ids,
            reset_mask=reset_mask,
            source_tags=source_tags,
            mode=mode,
            scan_mode=scan_mode,
            return_cache=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        tgt = targets.to(torch.long)
        weights, active_tokens = self._resolve_loss_weights(
            tgt,
            logits,
            source_tags=source_tags,
            mode=mode,
            ignore_bos_targets=ignore_bos_targets,
        )
        wt_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        ce_loss, raw_z_loss, _ = fused_ce_z_loss(logits, tgt, weights.to(wt_dtype))
        if z_loss_weight > 0.0:
            z_loss = raw_z_loss * z_loss_weight
            total_loss = ce_loss + z_loss
        else:
            z_loss = ce_loss.new_zeros(())
            total_loss = ce_loss
        return MixerLossOutput(
            total_loss=total_loss,
            ce_loss=ce_loss,
            z_loss=z_loss,
            bpb=ce_loss / LN2,
            active_tokens=active_tokens,
        )
