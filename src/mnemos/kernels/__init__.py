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

from mnemos.kernels.conv_gates import ConvState, causal_conv1d_silu, l2_norm
from mnemos.kernels.dispatch import (
    KernelTier,
    ResolvedBackend,
    resolve_backend,
    resolve_kernel_tier,
    triton_compiler_params,
)
from mnemos.kernels.emd_rule import EMDState, emd_rule_chunkwise, emd_rule_recurrent
from mnemos.kernels.loss import fused_ce_z_loss
from mnemos.kernels.norms import add_rms_norm, qk_norm, rms_norm, rms_norm_gated
from mnemos.kernels.window_attn import (
    WindowKVCache,
    apply_rope,
    build_window_sink_mask,
    window_sink_attention,
    window_sink_attention_decode_step,
    window_sink_attention_prefill,
)

__all__ = [
    "ConvState",
    "EMDState",
    "KernelTier",
    "ResolvedBackend",
    "WindowKVCache",
    "add_rms_norm",
    "apply_rope",
    "build_window_sink_mask",
    "causal_conv1d_silu",
    "emd_rule_chunkwise",
    "emd_rule_recurrent",
    "fused_ce_z_loss",
    "l2_norm",
    "qk_norm",
    "resolve_backend",
    "resolve_kernel_tier",
    "rms_norm",
    "rms_norm_gated",
    "triton_compiler_params",
    "window_sink_attention",
    "window_sink_attention_decode_step",
    "window_sink_attention_prefill",
]
