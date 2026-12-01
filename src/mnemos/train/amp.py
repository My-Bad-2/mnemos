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

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor, nn

    from mnemos.optim.muon import MnemosOptim


class AmpGradScaler:
    """Portable mixed-precision loss scaler for `fp16` CUDA (pass-through when disabled).

    Supports both single-optimizer (`AdamW`) and dual-optimizer (`Muon` + `AdamW`) steps.
    """

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self._scaler: torch.amp.GradScaler | None = (
            torch.amp.GradScaler("cuda", enabled=True) if self.enabled else None
        )

    def scale_loss(self, loss: Tensor) -> Tensor:
        if self._scaler is None:
            return loss
        return self._scaler.scale(loss)

    def unscale_and_clip_phase1(
        self,
        optimizer: torch.optim.Optimizer,
        params: Sequence[nn.Parameter],
        max_norm: float,
    ) -> Tensor:
        if self._scaler is not None:
            self._scaler.unscale_(optimizer)
        return torch.nn.utils.clip_grad_norm_(params, max_norm)

    def step_phase1(self, optimizer: torch.optim.Optimizer) -> None:
        if self._scaler is None:
            optimizer.step()
            return
        self._scaler.step(optimizer)
        self._scaler.update()

    def unscale_and_clip_phase2(self, optimizer: MnemosOptim, max_norm: float) -> Tensor:
        if self._scaler is not None:
            if optimizer.muon is not None:
                self._scaler.unscale_(optimizer.muon)
            if optimizer.adamw is not None:
                self._scaler.unscale_(optimizer.adamw)
        return optimizer.clip_gradients(max_norm)

    def step_phase2(self, optimizer: MnemosOptim) -> None:
        if self._scaler is None:
            optimizer.step()
            return
        if optimizer.muon is not None:
            self._scaler.step(optimizer.muon)
        if optimizer.adamw is not None:
            self._scaler.step(optimizer.adamw)
        self._scaler.update()

    def state_dict(self) -> dict[str, Any]:
        if self._scaler is None:
            return {}
        return dict(self._scaler.state_dict())

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        if self._scaler is not None and state:
            self._scaler.load_state_dict(dict(state))


__all__ = ["AmpGradScaler"]
