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
from torch import Tensor, nn

from mnemos.kernels import fused_add_rms_norm, fused_rms_norm, require_cuda


def rms_norm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """Fused Triton RMSNorm over the last dimension."""
    return fused_rms_norm(x, weight, eps)


def add_rms_norm(
    x: Tensor, residual: Tensor | None = None, weight: Tensor | None = None, eps: float = 1e-6
) -> tuple[Tensor, Tensor]:
    """Fused residual add + RMSNorm returning `(rms_norm(x + residual), x + residual)`."""
    if residual is None:
        return fused_rms_norm(x, weight, eps), x
    return fused_add_rms_norm(x, residual, weight, eps)


def qk_norm(q: Tensor, k: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Parameter-free per-head Triton RMSNorm on Q and K before rotary positions."""
    require_cuda(q, "q")
    require_cuda(k, "k")
    return fused_rms_norm(q, None, eps), fused_rms_norm(k, None, eps)


class RMSNorm(nn.Module):
    """Learned-gain, zero-bias Triton RMSNorm with FSDP2/meta-device `reset_parameters()`."""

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
        return fused_rms_norm(x, self.weight, self.eps)
