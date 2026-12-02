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

if TYPE_CHECKING:
    from torch import Tensor


def require_cuda(tensor: Tensor, name: str = "tensor") -> None:
    """Fail fast if a tensor passed to a Triton kernel is not on CUDA."""
    if not tensor.is_cuda:
        raise ValueError(f"Expected CUDA tensor for '{name}', got device={tensor.device}.")


from mnemos.kernels.conv_gates import fused_conv_silu_norm_gates  # noqa: E402
from mnemos.kernels.delta_step import fused_delta_rule_step  # noqa: E402
from mnemos.kernels.embed import fused_byte_ngram_embed  # noqa: E402
from mnemos.kernels.fla_delta import fla_chunk_delta_rule  # noqa: E402
from mnemos.kernels.loss import fused_ce_z_loss  # noqa: E402
from mnemos.kernels.muon import fused_muon_post_ns, fused_muon_pre_ns  # noqa: E402
from mnemos.kernels.ngram_hash import fused_ngram_hash  # noqa: E402
from mnemos.kernels.norms import (  # noqa: E402
    fused_add_rms_norm,
    fused_head_rms_gate,
    fused_rms_norm,
)
from mnemos.kernels.swiglu import (  # noqa: E402
    fused_swiglu,
    fused_swiglu_down,
    fused_swiglu_ffn_selective,
)

__all__ = [
    "fla_chunk_delta_rule",
    "fused_add_rms_norm",
    "fused_byte_ngram_embed",
    "fused_ce_z_loss",
    "fused_conv_silu_norm_gates",
    "fused_delta_rule_step",
    "fused_head_rms_gate",
    "fused_muon_post_ns",
    "fused_muon_pre_ns",
    "fused_ngram_hash",
    "fused_rms_norm",
    "fused_swiglu",
    "fused_swiglu_down",
    "fused_swiglu_ffn_selective",
    "require_cuda",
]
