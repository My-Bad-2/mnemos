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

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def rms_norm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """Fused RMSNorm with fp32 variance reduction for fp16 and bf16 stability."""
    if x.ndim < 1:
        raise ValueError(f"Expected x with at least 1 dimension, got shape {tuple(x.shape)}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    orig_dtype = x.dtype
    norm_shape = (x.shape[-1],)

    if orig_dtype in (torch.float16, torch.bfloat16):
        w_f32 = weight.to(torch.float32) if weight is not None else None
        return F.rms_norm(x.to(torch.float32), norm_shape, w_f32, eps).to(orig_dtype)

    if weight is not None and weight.dtype != orig_dtype:
        weight = weight.to(orig_dtype)
    return F.rms_norm(x, norm_shape, weight, eps)


def add_rms_norm(
    x: Tensor, residual: Tensor | None = None, weight: Tensor | None = None, eps: float = 1e-6
) -> tuple[Tensor, Tensor]:
    """Fusable pre-norm residual step: returns `(rms_norm(x + residual), x + residual)`."""
    updated = x if residual is None else x + residual
    return rms_norm(updated, weight, eps), updated


def qk_norm(q: Tensor, k: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Parameter-free per-head RMSNorm on Q and K before rotary positions."""
    return rms_norm(q, None, eps), rms_norm(k, None, eps)


class RMSNorm(nn.Module):
    """Learned-gain, zero-bias RMSNorm with FSDP2/meta-device `reset_parameters()`."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")

        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"

    def forward(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.weight, self.eps)
