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
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from mnemos.config import ModeFlag, Phase2ModelConfig, SpecialByte
from mnemos.models.bigram import LN2
from mnemos.nn.layers import Linear
from mnemos.nn.mixer import FastWeightBlock, MixerLayerState
from mnemos.nn.ngram_embed import MnemosByteEmbedding, NGramCache
from mnemos.ops.delta_rule import FlaVarlenMeta, is_fla_available, prepare_fla_varlen
from mnemos.ops.losses import _build_mode_weight_matrix
from mnemos.ops.norms import RMSNorm, rms_norm

if TYPE_CHECKING:
    from collections.abc import Callable

    from mnemos.ops.delta_rule import DeltaRuleMode

_BOS_ID: int = int(SpecialByte.BOS)  # 256
_PAD_ID: int = int(SpecialByte.PAD)  # 258

_COMPILED_LOSS_TAIL_CACHE: dict[
    tuple[bool, float, float], Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]
] = {}


def _loss_tail_core(
    hidden: Tensor,
    final_norm_w: Tensor,
    lm_head_w: Tensor,
    targets: Tensor,
    *,
    ignore_bos_targets: bool,
    z_loss_weight: float,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    logits = F.linear(rms_norm(hidden, final_norm_w, eps), lm_head_w)
    logits_acc = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    tgt = targets.to(torch.long)
    valid = (tgt < _BOS_ID) if ignore_bos_targets else tgt.ne(_PAD_ID)
    safe_tgt = torch.where(valid, tgt, 0)
    log_z = torch.logsumexp(logits_acc, dim=-1)
    tgt_logits = logits_acc.gather(dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
    raw_ce = log_z - tgt_logits

    ce_per_tok = torch.where(valid, raw_ce, 0.0)
    z_per_tok = torch.where(valid, log_z.square(), 0.0)
    active_tokens = valid.sum()
    denom = active_tokens.to(dtype=logits_acc.dtype).clamp_min(1.0)
    ce_loss = ce_per_tok.sum() / denom
    z_loss = z_per_tok.sum() / denom
    total_loss = ce_loss + z_loss_weight * z_loss if z_loss_weight > 0.0 else ce_loss
    bpb = ce_loss / LN2
    return total_loss, ce_loss, z_loss, bpb, active_tokens


def _get_compiled_loss_tail(
    ignore_bos_targets: bool,
    z_loss_weight: float,
    eps: float,
) -> Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
    key = (ignore_bos_targets, z_loss_weight, eps)
    cached = _COMPILED_LOSS_TAIL_CACHE.get(key)
    if cached is not None:
        return cached

    def _fn(
        hidden: Tensor,
        final_norm_w: Tensor,
        lm_head_w: Tensor,
        targets: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return _loss_tail_core(
            hidden,
            final_norm_w,
            lm_head_w,
            targets,
            ignore_bos_targets=ignore_bos_targets,
            z_loss_weight=z_loss_weight,
            eps=eps,
        )

    compiled = torch.compile(_fn, fullgraph=True, dynamic=False)
    _COMPILED_LOSS_TAIL_CACHE[key] = compiled
    return compiled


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

    total_loss: Tensor  # Scalar optimization objective (ce_loss + z_loss_weight * z_loss)
    ce_loss: Tensor  # Scalar cross-entropy in nats over valid target positions
    z_loss: Tensor  # Scalar mean(logsumexp(logits)^2) over valid target positions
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
    ) -> tuple[Tensor, NGramCache | None, list[MixerLayerState]]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2-D input_ids (B, T), got {tuple(input_ids.shape)}")

        if cache is not None and len(cache.layers) != len(self.blocks):
            raise ValueError(f"Cache has {len(cache.layers)} layers, expected {len(self.blocks)}.")

        # Always isolate both n-grams and fast-weight/conv states across BOS boundaries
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

        dev_type = input_ids.device.type
        if dev_type in {"cuda", "tpu"} and torch.is_autocast_enabled(dev_type):
            x = x.to(dtype=torch.get_autocast_dtype(dev_type))

        use_ckpt = (
            self.training and self.config.grad_checkpointing and cache is None and not return_cache
        )

        fla_varlen: FlaVarlenMeta | None = None
        if (
            cache is None
            and not return_cache
            and dev_type == "cuda"
            and x.dtype in (torch.bfloat16, torch.float16)
            and self.config.scalar_gates
            and scan_mode in ("auto", "chunkwise")
            and not torch.compiler.is_dynamo_compiling()
            and is_fla_available()
        ):
            fla_varlen = prepare_fla_varlen(eff_reset)

        next_layers: list[MixerLayerState] = []

        for idx, block in enumerate(self.blocks):
            assert isinstance(block, FastWeightBlock)
            layer_state = cache.layers[idx] if cache is not None else None

            if use_ckpt:

                def _run_block(
                    hidden: Tensor,
                    r_mask: Tensor | None,
                    blk: FastWeightBlock = block,
                ) -> Tensor:
                    y_blk, _ = blk(
                        hidden,
                        reset_mask=r_mask,
                        scan_mode=scan_mode,
                        fla_varlen=fla_varlen,
                        need_state=False,
                    )
                    return y_blk

                x = cast("Tensor", grad_checkpoint(_run_block, x, eff_reset, use_reentrant=False))
            else:
                x, next_st = block(
                    x,
                    reset_mask=eff_reset,
                    state=layer_state,
                    scan_mode=scan_mode,
                    fla_varlen=fla_varlen,
                    need_state=return_cache,
                )

                if return_cache:
                    next_layers.append(next_st)

        return x, next_ngram, next_layers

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
    ) -> Tensor | tuple[Tensor, MixerCache]:
        """Forward pass mapping `(B, T)` byte/control IDs to `(B, T, vocab_size)` logits."""
        x, next_ngram, next_layers = self._encode_hidden(
            input_ids,
            reset_mask=reset_mask,
            source_tags=source_tags,
            mode=mode,
            cache=cache,
            scan_mode=scan_mode,
            return_cache=return_cache,
        )
        logits = self.lm_head(self.final_norm(x))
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
    ) -> Tensor:
        """Compute `(B, T)` per-position cross-entropy in bits."""
        logits = self.forward(
            input_ids,
            reset_mask=reset_mask,
            source_tags=source_tags,
            mode=mode,
            scan_mode=scan_mode,
            return_cache=False,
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
        z_loss_weight: float = 0.0,
        ignore_bos_targets: bool = True,
        scan_mode: DeltaRuleMode = "auto",
    ) -> MixerLossOutput:
        """Compute cross-entropy, z-loss, and BPB with zero host syncs and exact provenance gating."""
        if targets.shape != input_ids.shape:
            raise ValueError(
                f"Expected targets shape {tuple(input_ids.shape)}, got {tuple(targets.shape)}."
            )
        if z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be non-negative, got {z_loss_weight}.")

        if (
            source_tags is None
            and input_ids.device.type == "cuda"
            and not torch.compiler.is_dynamo_compiling()
        ):
            hidden, _, _ = self._encode_hidden(
                input_ids,
                reset_mask=reset_mask,
                source_tags=None,
                mode=mode,
                scan_mode=scan_mode,
                return_cache=False,
            )
            tail_fn = _get_compiled_loss_tail(
                ignore_bos_targets,
                float(z_loss_weight),
                float(self.config.rms_norm_eps),
            )
            total_loss, ce_loss, z_loss, bpb, active_tokens = tail_fn(
                hidden,
                self.final_norm.weight,
                self.lm_head.weight,
                targets,
            )
            return MixerLossOutput(
                total_loss=total_loss,
                ce_loss=ce_loss,
                z_loss=z_loss,
                bpb=bpb,
                active_tokens=active_tokens,
            )

        logits = self.forward(
            input_ids,
            reset_mask=reset_mask,
            source_tags=source_tags,
            mode=mode,
            scan_mode=scan_mode,
            return_cache=False,
        )
        logits_acc = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits

        tgt = targets.to(torch.long)
        safe_tgt = torch.where(tgt.eq(_PAD_ID), 0, tgt)
        log_z = torch.logsumexp(logits_acc, dim=-1)  # (B, T)
        tgt_logits = logits_acc.gather(dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
        raw_ce = log_z - tgt_logits

        weights, active_tokens = self._resolve_loss_weights(
            tgt,
            logits_acc,
            source_tags=source_tags,
            mode=mode,
            ignore_bos_targets=ignore_bos_targets,
        )
        active = weights > 0.0
        ce_per_tok = torch.where(active, raw_ce, 0.0)
        z_per_tok = torch.where(active, log_z.square(), 0.0)

        denom = weights.sum().clamp_min(1.0)
        ce_loss = (ce_per_tok * weights).sum() / denom
        z_loss = (z_per_tok * weights).sum() / denom

        total_loss = ce_loss + z_loss_weight * z_loss if z_loss_weight > 0.0 else ce_loss
        bpb = ce_loss / LN2
        return MixerLossOutput(
            total_loss=total_loss,
            ce_loss=ce_loss,
            z_loss=z_loss,
            bpb=bpb,
            active_tokens=active_tokens,
        )
