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
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.optim import AdamW, Muon

from mnemos.kernels import fused_muon_post_ns, fused_muon_pre_ns, require_cuda
from mnemos.nn.layers import Linear

if TYPE_CHECKING:
    from mnemos.config import OptimConfig


@dataclass(frozen=True, slots=True)
class ParameterSplit:
    """Deterministic partition of parameters into Muon, AdamW-decay, and AdamW-no-decay."""

    muon_params: list[nn.Parameter]
    adam_decay_params: list[nn.Parameter]
    adam_no_decay_params: list[nn.Parameter]


def split_parameters(model: nn.Module) -> ParameterSplit:
    """Route 2-D hidden `Linear(use_muon=True)` weights to Muon and everything else to AdamW.

    1-D parameters (RMSNorm gains, biases, scalars) go to `adam_no_decay_params` so weight
    decay never shrinks normalization gains or gate biases.
    """
    muon_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, Linear) and module.use_muon and module.weight.requires_grad:
            muon_ids.add(id(module.weight))

    muon_params: list[nn.Parameter] = []
    adam_decay_params: list[nn.Parameter] = []
    adam_no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for param in model.parameters():
        pid = id(param)
        if not param.requires_grad or pid in seen:
            continue
        seen.add(pid)

        if pid in muon_ids and param.ndim == 2:
            muon_params.append(param)
        elif param.ndim >= 2:
            adam_decay_params.append(param)
        else:
            adam_no_decay_params.append(param)

    return ParameterSplit(
        muon_params=muon_params,
        adam_decay_params=adam_decay_params,
        adam_no_decay_params=adam_no_decay_params,
    )


def _adjust_muon_lr(lr: float, adjust_lr_fn: str | None, param_shape: torch.Size) -> float:
    a, b = int(param_shape[0]), int(param_shape[1])
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1.0, a / b))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(a, b))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(a / b)
    else:
        ratio = 1.0
    return lr * ratio


class BatchedMuon(Muon):
    """Hybrid Triton + batched-thin / addmm-wide Muon optimizer for CUDA parameters."""

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr_raw = group["lr"]
            lr = float(lr_raw.item()) if isinstance(lr_raw, Tensor) else float(lr_raw)
            weight_decay = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            a, b, c = group["ns_coefficients"]
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            adjust_lr_fn = group["adjust_lr_fn"]

            if ns_steps >= 100:
                raise ValueError(
                    "Number of steps must be less than 100 for computational efficiency"
                )

            params_with_grad: list[Tensor] = []
            grads: list[Tensor] = []
            muon_momentum_bufs: list[Tensor] = []
            has_complex = self._init_group(
                group, params_with_grad, grads, muon_momentum_bufs
            )
            if has_complex:
                raise ValueError("Complex parameters are not supported")
            if not params_with_grad:
                continue

            decay_factor = 1.0 - lr * weight_decay
            buckets: dict[tuple[tuple[int, int], torch.dtype, torch.device], list[int]] = defaultdict(list)
            for idx, p in enumerate(params_with_grad):
                require_cuda(p, "muon_param")
                buckets[((int(p.shape[0]), int(p.shape[1])), p.dtype, p.device)].append(idx)

            for (shape, _p_dtype, _dev), indices in buckets.items():
                a_dim, b_dim = shape
                adjusted_lr = _adjust_muon_lr(
                    lr, adjust_lr_fn, params_with_grad[indices[0]].shape
                )
                transposed = a_dim > b_dim

                if min(a_dim, b_dim) < 64 and len(indices) > 1:
                    ogs = [
                        fused_muon_pre_ns(
                            muon_momentum_bufs[i],
                            grads[i],
                            momentum=momentum,
                            nesterov=nesterov,
                            eps=eps,
                        )
                        for i in indices
                    ]
                    stacked = torch.stack(ogs, dim=0)
                    if transposed:
                        stacked = stacked.transpose(-2, -1)
                    for _ in range(ns_steps):
                        gram = torch.bmm(stacked, stacked.transpose(-2, -1))
                        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                        stacked = torch.baddbmm(stacked, gram_update, stacked, beta=a, alpha=1.0)
                    if transposed:
                        stacked = stacked.transpose(-2, -1)
                    for k, idx in enumerate(indices):
                        fused_muon_post_ns(
                            params_with_grad[idx],
                            stacked[k],
                            decay_factor=decay_factor,
                            neg_adj_lr=-adjusted_lr,
                        )
                else:
                    for idx in indices:
                        og = fused_muon_pre_ns(
                            muon_momentum_bufs[idx],
                            grads[idx],
                            momentum=momentum,
                            nesterov=nesterov,
                            eps=eps,
                        )
                        work = og.T if transposed else og
                        for _ in range(ns_steps):
                            gram = work @ work.T
                            gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
                            work = torch.addmm(work, gram_update, work, beta=a)
                        ortho = work.T if transposed else work
                        fused_muon_post_ns(
                            params_with_grad[idx],
                            ortho,
                            decay_factor=decay_factor,
                            neg_adj_lr=-adjusted_lr,
                        )

        return loss


class MnemosOptim:
    """Unified wrapper over batched `Muon` + fused `torch.optim.AdamW`."""

    def __init__(self, model: nn.Module, cfg: OptimConfig) -> None:
        self.cfg = cfg
        self.split = split_parameters(model)
        self.all_params: list[nn.Parameter] = (
            self.split.muon_params + self.split.adam_decay_params + self.split.adam_no_decay_params
        )

        self.muon: Muon | None = (
            BatchedMuon(
                self.split.muon_params,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                momentum=cfg.muon_momentum,
                nesterov=cfg.muon_nesterov,
                ns_coefficients=cfg.muon_ns_coeffs,
                ns_steps=cfg.muon_ns_steps,
                adjust_lr_fn="match_rms_adamw",
            )
            if self.split.muon_params
            else None
        )

        adam_groups: list[dict[str, Any]] = []
        if self.split.adam_decay_params:
            adam_groups.append(
                {"params": self.split.adam_decay_params, "weight_decay": cfg.weight_decay}
            )
        if self.split.adam_no_decay_params:
            adam_groups.append({"params": self.split.adam_no_decay_params, "weight_decay": 0.0})

        self.adamw: AdamW | None = (
            AdamW(
                adam_groups,
                lr=cfg.lr,
                betas=cfg.adam_betas,
                eps=cfg.adam_eps,
                fused=True,
            )
            if adam_groups
            else None
        )

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def clip_gradients(self, max_norm: float | None = None) -> Tensor:
        if not self.all_params:
            return torch.zeros(())
        limit = self.cfg.grad_clip_norm if max_norm is None else max_norm
        if limit < 0.0:
            raise ValueError(f"max_norm must be non-negative, got {limit}.")
        # limit == 0.0 disables clipping while still reporting the global grad norm
        effective_limit = float("inf") if limit == 0.0 else limit
        return torch.nn.utils.clip_grad_norm_(self.all_params, max_norm=effective_limit)

    def set_lr(self, lr: float) -> None:
        if self.muon is not None:
            for g in self.muon.param_groups:
                g["lr"] = lr
        if self.adamw is not None:
            for g in self.adamw.param_groups:
                g["lr"] = lr

    def step(self) -> None:
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()

    def state_dict(self) -> dict[str, Any]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        muon_state = state.get("muon")
        adamw_state = state.get("adamw")
        if (self.muon is not None) != (muon_state is not None):
            raise ValueError("Optimizer state mismatch for 'muon' parameter group.")
        if (self.adamw is not None) != (adamw_state is not None):
            raise ValueError("Optimizer state mismatch for 'adamw' parameter group.")
        if self.muon is not None and muon_state is not None:
            self.muon.load_state_dict(muon_state)
        if self.adamw is not None and adamw_state is not None:
            self.adamw.load_state_dict(adamw_state)


def build_optimizer(model: nn.Module, cfg: OptimConfig) -> MnemosOptim:
    """Factory creating the unified native Muon + AdamW optimizer."""
    return MnemosOptim(model, cfg)


def wsd_lr_multiplier(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int = 0,
    min_ratio: float = 0.0,
) -> float:
    """Warmup-Stable-Decay (or Warmup-Cosine when decay_steps == total_steps - warmup_steps)."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}.")
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}.")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}.")
    if decay_steps < 0:
        raise ValueError(f"decay_steps must be non-negative, got {decay_steps}.")
    if not (0.0 <= min_ratio <= 1.0):
        raise ValueError(f"min_ratio must be in [0, 1], got {min_ratio}.")

    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps

    decay_start = max(warmup_steps, total_steps - decay_steps)
    if decay_steps > 0 and step >= decay_start:
        progress = min(1.0, (step - decay_start) / decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return 1.0
