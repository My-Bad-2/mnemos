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

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mnemos.kernels import (
    fused_add_rms_norm,
    fused_conv_silu_norm_gates,
    fused_head_rms_gate,
)
from mnemos.nn.ffn import SwiGLU
from mnemos.nn.mixer import FastWeightMixer, MixerLayerState
from mnemos.ops.delta_rule import delta_rule_fla_packed
from mnemos.ops.norms import RMSNorm

if TYPE_CHECKING:
    from mnemos.config import Phase2ModelConfig
    from mnemos.ops.delta_rule import DeltaRuleMode, FlaVarlenMeta


def _aligned_linear(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Pad unaligned output channels (e.g., 396 -> 400) to a multiple of 16 for Tensor Cores."""
    out_dim = weight.shape[0]
    if x.dtype not in (torch.bfloat16, torch.float16) or out_dim % 16 == 0:
        return F.linear(x, weight, bias)
    pad = 16 - (out_dim % 16)
    return F.linear(x, F.pad(weight, (0, 0, 0, pad)), F.pad(bias, (0, pad)))


class FastWeightBlock(nn.Module):
    """Pre-norm block: `x + Mixer(RMSNorm(x))` then `x + SwiGLU(RMSNorm(x))`."""

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 6,
        head_dim: int = 64,
        ffn_hidden: int = 1024,
        *,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        scalar_gates: bool = True,
        decay_bias_init: float = 4.0,
        rms_norm_eps: float = 1e-6,
        residual_depth: int | None = None,
        selective_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.mixer = FastWeightMixer(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            conv_kernel=conv_kernel,
            chunk_size=chunk_size,
            scalar_gates=scalar_gates,
            decay_bias_init=decay_bias_init,
            rms_norm_eps=rms_norm_eps,
            residual_depth=residual_depth,
        )
        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.ffn = SwiGLU(
            d_model,
            ffn_hidden,
            residual_depth=residual_depth,
            selective_checkpoint=selective_checkpoint,
        )

    @classmethod
    def from_config(cls, config: Phase2ModelConfig) -> FastWeightBlock:
        return cls(
            d_model=config.d_model,
            n_heads=config.n_heads,
            head_dim=config.head_dim,
            ffn_hidden=config.ffn_hidden,
            conv_kernel=config.conv_kernel,
            chunk_size=config.chunk_size,
            scalar_gates=config.scalar_gates,
            decay_bias_init=config.decay_bias_init,
            rms_norm_eps=config.rms_norm_eps,
            residual_depth=config.n_layers,
            selective_checkpoint=config.use_selective_checkpointing,
        )

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def reset_parameters(self) -> None:
        self.norm1.reset_parameters()
        self.mixer.reset_parameters()
        self.norm2.reset_parameters()
        self.ffn.reset_parameters()

    def forward_with_residual(
        self,
        x: Tensor,
        residual: Tensor | None = None,
        *,
        reset_mask: Tensor | None = None,
        state: MixerLayerState | None = None,
        surprise: Tensor | None = None,
        scan_mode: DeltaRuleMode = "auto",
        fla_varlen: FlaVarlenMeta | None = None,
        need_state: bool = True,
    ) -> tuple[Tensor, Tensor, MixerLayerState]:
        """Run block, returning unfused `(ffn_out, x_mid, next_state)` so callers fuse next norm add."""
        if residual is None:
            x_in = x
            norm1_x = self.norm1(x_in)
        else:
            norm1_x, x_in = fused_add_rms_norm(x, residual, self.norm1.weight, eps=self.norm1.eps)

        can_fast_stateless = (
            not need_state
            and state is None
            and surprise is None
            and self.mixer.scalar_gates
            and scan_mode in ("auto", "chunkwise")
            and x_in.dtype != torch.float64
        )
        if can_fast_stateless:
            m = self.mixer
            assert m.gate_proj.bias is not None
            qkv_raw = m.qkv_proj(norm1_x)
            gates_raw = _aligned_linear(norm1_x, m.gate_proj.weight, m.gate_proj.bias)
            q_fla, k_fla, v_eff_fla, g_fla, beta_fla = fused_conv_silu_norm_gates(
                qkv_raw,
                m.conv_weight,
                gates_raw,
                reset_mask,
                n_heads=m.n_heads,
                head_dim=m.head_dim,
            )
            o_bthd = delta_rule_fla_packed(
                q_fla,
                k_fla,
                v_eff_fla,
                g_fla,
                beta_fla,
                bsz=x_in.shape[0],
                seq_len=x_in.shape[1],
                chunk_size=m.chunk_size,
                fla_varlen=fla_varlen,
                reset_mask=reset_mask,
            )
            gated = fused_head_rms_gate(
                o_bthd, m.head_norm_weight, m.out_gate(norm1_x), eps=m.rms_norm_eps
            )
            norm2_x, x_mid = fused_add_rms_norm(
                m.out_proj(gated), x_in, self.norm2.weight, eps=self.norm2.eps
            )
            ffn_out = self.ffn(norm2_x)
            empty_state = MixerLayerState(
                conv_state=x_in.new_empty(0),
                conv_resets=x_in.new_empty(0, dtype=torch.bool),
                fast_state=x_in.new_empty((x_in.shape[0], m.n_heads, 0, 0), dtype=torch.float32),
            )
            return ffn_out, x_mid, empty_state

        mix_out, next_state = self.mixer(
            norm1_x,
            reset_mask=reset_mask,
            state=state,
            surprise=surprise,
            scan_mode=scan_mode,
            fla_varlen=fla_varlen,
            need_state=need_state,
        )
        norm2_x, x_mid = fused_add_rms_norm(mix_out, x_in, self.norm2.weight, eps=self.norm2.eps)
        return self.ffn(norm2_x), x_mid, next_state

    def forward(
        self,
        x: Tensor,
        *,
        reset_mask: Tensor | None = None,
        state: MixerLayerState | None = None,
        surprise: Tensor | None = None,
        scan_mode: DeltaRuleMode = "auto",
        fla_varlen: FlaVarlenMeta | None = None,
        need_state: bool = True,
    ) -> tuple[Tensor, MixerLayerState]:
        ffn_out, x_mid, next_state = self.forward_with_residual(
            x,
            None,
            reset_mask=reset_mask,
            state=state,
            surprise=surprise,
            scan_mode=scan_mode,
            fla_varlen=fla_varlen,
            need_state=need_state,
        )
        return x_mid + ffn_out, next_state


__all__ = ["FastWeightBlock"]
