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
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mnemos.nn import Linear
from mnemos.nn.ffn import SwiGLU
from mnemos.ops import RMSNorm, delta_rule

if TYPE_CHECKING:
    from mnemos.config import Phase2ModelConfig
    from mnemos.ops.delta_rule import DeltaRuleMode


@dataclass(frozen=True, slots=True)
class MixerLayerState:
    """Constant-size per-layer streaming state for `FastWeightMixer`."""

    conv_state: Tensor  # (B, 3 * d_model, conv_kernel - 1)
    conv_resets: Tensor  # (B, conv_kernel - 1), torch.bool
    fast_state: Tensor  # (B, n_heads, head_dim, head_dim)


class FastWeightMixer(nn.Module):
    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 6,
        head_dim: int = 64,
        *,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        decay_bias_init: float = 4.0,
        rms_norm_eps: float = 1e-6,
        residual_depth: int | None = None,
    ) -> None:
        super().__init__()
        if d_model != n_heads * head_dim:
            raise ValueError(
                f"d_model ({d_model}) must equal n_heads * head_dim ({n_heads} * {head_dim})."
            )
        if conv_kernel < 1:
            raise ValueError(f"conv_kernel must be >= 1, got {conv_kernel}.")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.decay_bias_init = decay_bias_init
        self.rms_norm_eps = rms_norm_eps

        # 2-D hidden projections -> Muion; gates/conv/norms/scalars -> AdamW
        self.qkv_proj = Linear(d_model, 3 * d_model, bias=False, use_muon=True)
        self.conv_weight = nn.Parameter(torch.empty(3 * d_model, 1, conv_kernel))

        # Fused per-channel a / e / w gate projection (AdamW) + zero-init surprise gains
        self.gate_proj = Linear(d_model, 3 * d_model, bias=True, use_muon=False)
        self.surprise_e_gain = nn.Parameter(torch.zeros(n_heads))
        self.surprise_w_gain = nn.Parameter(torch.zeros(n_heads))

        # Per-head RMSNorm weight (n_heads * head_dim = d_model params)
        self.head_norm_weight = nn.Parameter(torch.ones(d_model))
        self.out_gate = Linear(d_model, d_model, bias=False, use_muon=False)
        self.out_proj = Linear(
            d_model, d_model, bias=False, residual_depth=residual_depth, use_muon=True
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.qkv_proj.reset_parameters()
        bound = 1.0 / math.sqrt(self.conv_kernel)
        nn.init.uniform_(self.conv_weight, -bound, bound)

        self.gate_proj.reset_parameters()
        assert self.gate_proj.bias is not None
        with torch.no_grad():
            # Decay a = exp(-softplus(-z)) = sigmoid(z): bias +4 -> a ~= 0.982 at init
            self.gate_proj.bias[: self.d_model].fill_(self.decay_bias_init)
            self.gate_proj.bias[self.d_model :].zero_()

        nn.init.zeros_(self.surprise_e_gain)
        nn.init.zeros_(self.surprise_w_gain)
        nn.init.ones_(self.head_norm_weight)
        self.out_gate.reset_parameters()
        self.out_proj.reset_parameters()

    def _causal_depthwise_conv(
        self,
        qkv: Tensor,
        *,
        reset_mask: Tensor | None,
        prev_conv: Tensor | None,
        prev_resets: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Causal depthwise Conv1d over `(B, T, 3D)` with exact BOS isolation & streaming parity."""
        bsz, seq_len, channels = qkv.shape
        k = self.conv_kernel
        k_pad = k - 1
        qkv_t = qkv.transpose(1, 2)  # (B, C, T)

        if k_pad == 0:
            w = self.conv_weight[:, 0, 0].to(dtype=qkv.dtype)
            empty_c = qkv_t[:, :, :0]
            empty_r = torch.zeros((bsz, 0), dtype=torch.bool, device=qkv.device)
            return (qkv_t * w[None, :, None]).transpose(1, 2), empty_c, empty_r

        if prev_conv is None:
            conv_prefix = torch.zeros((bsz, channels, k_pad), dtype=qkv.dtype, device=qkv.device)
            reset_prefix = torch.zeros((bsz, k_pad), dtype=torch.bool, device=qkv.device)
        else:
            conv_prefix = prev_conv.to(device=qkv.device, dtype=qkv.dtype)
            reset_prefix = (
                prev_resets.to(device=qkv.device, dtype=torch.bool)
                if prev_resets is not None
                else torch.zeros((bsz, k_pad), dtype=torch.bool, device=qkv.device)
            )

        padded = torch.cat((conv_prefix, qkv_t), dim=2)  # (B, C, T + k - 1)
        next_conv = padded[:, :, -k_pad:].detach()

        cur_resets = (
            reset_mask.to(device=qkv.device, dtype=torch.bool)
            if reset_mask is not None
            else torch.zeros((bsz, seq_len), dtype=torch.bool, device=qkv.device)
        )
        padded_resets = torch.cat((reset_prefix, cur_resets), dim=1)  # (B, T + k - 1)
        next_resets = padded_resets[:, -k_pad:].detach()

        w_conv = self.conv_weight.to(dtype=qkv.dtype)

        # Fast path when no BOS/reset occurs anywhere in the sequence or conv tail
        if reset_mask is None and prev_resets is None:
            y = F.conv1d(padded, w_conv, bias=None, groups=channels)
            return y.transpose(1, 2), next_conv, next_resets

        # Exact BOS-isolated causal conv: tap j only contributes if in the same document segment
        seg_ids = padded_resets.to(torch.long).cumsum(dim=1)  # (B, T + k - 1)
        cur_seg = seg_ids[:, k_pad : k_pad + seq_len]  # (B, T)
        w_2d = w_conv[:, 0, :]  # (C, k), index (k - 1 - lag) matches F.conv1d kernel

        acc = padded[:, :, k_pad : k_pad + seq_len] * w_2d[:, k_pad].view(1, channels, 1)
        for lag in range(1, k):
            start = k_pad - lag
            same_doc = (seg_ids[:, start : start + seq_len] == cur_seg).unsqueeze(1)
            tap = torch.where(same_doc, padded[:, :, start : start + seq_len], 0.0)
            acc = acc + tap * w_2d[:, k_pad - lag].view(1, channels, 1)

        return acc.transpose(1, 2), next_conv, next_resets

    def forward(
        self,
        x: Tensor,
        *,
        reset_mask: Tensor | None = None,
        state: MixerLayerState | None = None,
        surprise: Tensor | None = None,
        scan_mode: DeltaRuleMode = "auto",
    ) -> tuple[Tensor, MixerLayerState]:
        """Run fast-weight mixer on `(B, T, d_model)` -> `(out, next_state)`."""
        bsz, seq_len, _ = x.shape
        h, d = self.n_heads, self.head_dim

        qkv = self.qkv_proj(x)
        qkv, next_conv, next_resets = self._causal_depthwise_conv(
            qkv,
            reset_mask=reset_mask,
            prev_conv=state.conv_state if state is not None else None,
            prev_resets=state.conv_resets if state is not None else None,
        )
        qkv = F.silu(qkv)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape to (B, H, T, D) and L2-normalize q, k per head
        q = F.normalize(q.view(bsz, seq_len, h, d).transpose(1, 2), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.view(bsz, seq_len, h, d).transpose(1, 2), p=2, dim=-1, eps=1e-6)
        v = v.view(bsz, seq_len, h, d).transpose(1, 2)

        # Per-channel gates
        gates = self.gate_proj(x)
        a_raw, e_raw, w_raw = gates.chunk(3, dim=-1)
        a_raw = a_raw.view(bsz, seq_len, h, d).transpose(1, 2)
        e_raw = e_raw.view(bsz, seq_len, h, d).transpose(1, 2)
        w_raw = w_raw.view(bsz, seq_len, h, d).transpose(1, 2)

        if surprise is not None:
            m = surprise.to(device=x.device, dtype=e_raw.dtype)
            if m.ndim == 2:
                m = m[:, None, :, None]
            e_raw = e_raw + m * self.surprise_e_gain.to(dtype=e_raw.dtype)[None, :, None, None]
            w_raw = w_raw + m * self.surprise_w_gain.to(dtype=w_raw.dtype)[None, :, None, None]

        # a = exp(-softplus(-z)) in (0, 1); e in (0, 2); w in (0, 1)
        a = torch.exp(-F.softplus(-a_raw))
        e = 2.0 * torch.sigmoid(e_raw)
        w = torch.sigmoid(w_raw)

        o, next_fast_state = delta_rule(
            q,
            k,
            v,
            a,
            e,
            w,
            initial_state=state.fast_state if state is not None else None,
            reset_mask=reset_mask,
            chunk_size=self.chunk_size,
            mode=scan_mode,
        )

        # Per-head RMSNorm with fp32 variance reduction for fp16 and bf16 stability
        orig_dtype = o.dtype
        if orig_dtype in (torch.float16, torch.bfloat16):
            o_f32 = F.rms_norm(o.float(), (d,), eps=self.rms_norm_eps)
            head_w = self.head_norm_weight.to(dtype=torch.float32).view(1, h, 1, d)
            o_norm = (o_f32 * head_w).to(orig_dtype)
        else:
            o_f = F.rms_norm(o, (d,), eps=self.rms_norm_eps)
            o_norm = o_f * self.head_norm_weight.to(dtype=orig_dtype).view(1, h, 1, d)

        # Merge heads -> SiLU output gate -> out_proj
        o_flat = o_norm.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        gated = o_flat * F.silu(self.out_gate(x))
        out = self.out_proj(gated)

        return out, MixerLayerState(
            conv_state=next_conv, conv_resets=next_resets, fast_state=next_fast_state
        )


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
        decay_bias_init: float = 4.0,
        rms_norm_eps: float = 1e-6,
        residual_depth: int | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.mixer = FastWeightMixer(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            conv_kernel=conv_kernel,
            chunk_size=chunk_size,
            decay_bias_init=decay_bias_init,
            rms_norm_eps=rms_norm_eps,
            residual_depth=residual_depth,
        )
        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.ffn = SwiGLU(d_model, ffn_hidden, residual_depth=residual_depth)

    @classmethod
    def from_config(cls, config: Phase2ModelConfig) -> FastWeightBlock:
        return cls(
            d_model=config.d_model,
            n_heads=config.n_heads,
            head_dim=config.head_dim,
            ffn_hidden=config.ffn_hidden,
            conv_kernel=config.conv_kernel,
            chunk_size=config.chunk_size,
            decay_bias_init=config.decay_bias_init,
            rms_norm_eps=config.rms_norm_eps,
            residual_depth=config.n_layers,
        )

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def reset_parameters(self) -> None:
        self.norm1.reset_parameters()
        self.mixer.reset_parameters()
        self.norm2.reset_parameters()
        self.ffn.reset_parameters()

    def forward(
        self,
        x: Tensor,
        *,
        reset_mask: Tensor | None = None,
        state: MixerLayerState | None = None,
        surprise: Tensor | None = None,
        scan_mode: DeltaRuleMode = "auto",
    ) -> tuple[Tensor, MixerLayerState]:
        mix_out, next_state = self.mixer(
            self.norm1(x),
            reset_mask=reset_mask,
            state=state,
            surprise=surprise,
            scan_mode=scan_mode,
        )
        x = x + mix_out
        x = x + self.ffn(self.norm2(x))
        return x, next_state
