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

import torch.nn.functional as F
from torch import Tensor

from mnemos.kernels import require_cuda


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
) -> Tensor:
    """CUDA Flash / Mem-Efficient SDPA preserving native compute precision."""
    require_cuda(query, "query")
    require_cuda(key, "key")
    require_cuda(value, "value")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            "Expected 4-D (B, H, T, D) tensors for SDPA, got "
            f"query={tuple(query.shape)}, key={tuple(key.shape)}, value={tuple(value.shape)}."
        )
    if key.shape != value.shape:
        raise ValueError(f"Expected key shape == value shape, got {tuple(key.shape)} vs {tuple(value.shape)}.")
    if is_causal and attn_mask is not None:
        raise ValueError("Cannot pass both attn_mask and is_causal=True to scaled_dot_product_attention.")
    if dropout_p < 0.0 or dropout_p >= 1.0:
        raise ValueError(f"dropout_p must be in [0.0, 1.0), got {dropout_p}.")

    head_dim = query.shape[-1]
    eff_scale = (1.0 / math.sqrt(head_dim)) if scale is None else scale
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=eff_scale,
    )


__all__ = ["scaled_dot_product_attention"]
