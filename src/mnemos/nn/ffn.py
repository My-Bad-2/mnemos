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

import torch.nn.functional as F
from torch import Tensor, nn

from mnemos.nn.layers import Linear


class SwiGLU(nn.Module):
    """Fused SwiGLU feedforward block: `down(SiLU(a) * b)` with a single `d -> 2*hidden` GEMM."""

    def __init__(self, d_model: int, hidden_dim: int, *, residual_depth: int | None = None) -> None:
        super().__init__()
        if d_model <= 0 or hidden_dim <= 0:
            raise ValueError(
                f"d_model and hidden_dim must be positive, got ({d_model}, {hidden_dim})."
            )

        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.gate_up_proj = Linear(d_model, 2 * hidden_dim, bias=False, use_muon=True)
        self.down_proj = Linear(
            hidden_dim, d_model, bias=False, residual_depth=residual_depth, use_muon=True
        )

    def reset_parameters(self) -> None:
        self.gate_up_proj.reset_parameters()
        self.down_proj.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(a) * b)
