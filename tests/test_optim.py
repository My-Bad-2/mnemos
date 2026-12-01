from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from mnemos.config import OptimConfig
from mnemos.device import seed_everything
from mnemos.nn import ByteEmbedding, Linear
from mnemos.ops import RMSNorm
from mnemos.optim import build_optimizer, split_parameters, wsd_lr_multiplier


@pytest.mark.eng
def test_split_parameters_routes_muon_vs_adamw_cleanly() -> None:
    class ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = ByteEmbedding(32)
            self.hidden = Linear(32, 64, bias=False, use_muon=True)
            self.gate = Linear(64, 64, bias=True, use_muon=False)
            self.norm = RMSNorm(64)
            self.head = Linear(64, 260, bias=False, use_muon=False)

    model = ToyModel().cuda()
    split = split_parameters(model)

    assert len(split.muon_params) == 1
    assert split.muon_params[0] is model.hidden.weight
    assert len(split.adam_decay_params) == 6
    assert len(split.adam_no_decay_params) == 2

    total = len(split.muon_params) + len(split.adam_decay_params) + len(split.adam_no_decay_params)
    assert total == sum(1 for p in model.parameters() if p.requires_grad)


@pytest.mark.eng
def test_native_muon_uses_match_rms_adamw_scaling() -> None:
    model = Linear(16, 24, bias=False, use_muon=True).cuda()
    opt = build_optimizer(model, OptimConfig(lr=1e-3))
    assert opt.muon is not None
    assert opt.muon.param_groups[0]["adjust_lr_fn"] == "match_rms_adamw"


@pytest.mark.eng
def test_smoke_training_loop_16x16_and_exact_resume() -> None:
    """verification loop: 16 -> 16 Linear trains stably & resumes exactly."""
    seed_everything(7, deterministic=True)
    dev = torch.device("cuda")
    x = torch.randn(32, 16, device=dev)
    target_w = torch.randn(16, 16, device=dev) * 0.5
    y = x @ target_w.T

    model = Linear(16, 16, bias=True, use_muon=True).to(dev)
    cfg = OptimConfig(lr=5e-2, weight_decay=0.0, grad_clip_norm=1.0)
    opt = build_optimizer(model, cfg)

    losses: list[float] = []
    ckpt_model: dict[str, torch.Tensor] | None = None
    ckpt_opt: dict[str, object] | None = None

    for step in range(100):
        opt.zero_grad()
        loss = F.mse_loss(model(x), y)
        loss.backward()
        opt.clip_gradients()
        opt.step()
        losses.append(loss.item())

        if step == 49:
            ckpt_model = copy.deepcopy(model.state_dict())
            ckpt_opt = copy.deepcopy(opt.state_dict())

    assert losses[-1] < losses[0] * 0.1

    assert ckpt_model is not None
    assert ckpt_opt is not None
    resumed_model = Linear(16, 16, bias=True, use_muon=True).to(dev)
    resumed_model.load_state_dict(ckpt_model)
    resumed_opt = build_optimizer(resumed_model, cfg)
    resumed_opt.load_state_dict(ckpt_opt)

    resumed_losses: list[float] = []
    for _ in range(50):
        resumed_opt.zero_grad()
        loss = F.mse_loss(resumed_model(x), y)
        loss.backward()
        resumed_opt.clip_gradients()
        resumed_opt.step()
        resumed_losses.append(loss.item())

    assert resumed_losses == losses[50:]


@pytest.mark.eng
def test_wsd_lr_schedule_boundaries() -> None:
    assert wsd_lr_multiplier(0, total_steps=100, warmup_steps=10, decay_steps=20) == pytest.approx(
        0.1
    )
    assert wsd_lr_multiplier(9, total_steps=100, warmup_steps=10, decay_steps=20) == pytest.approx(
        1.0
    )
    assert wsd_lr_multiplier(50, total_steps=100, warmup_steps=10, decay_steps=20) == pytest.approx(
        1.0
    )
    assert wsd_lr_multiplier(90, total_steps=100, warmup_steps=10, decay_steps=20) == pytest.approx(
        0.5
    )
    assert wsd_lr_multiplier(
        100, total_steps=100, warmup_steps=10, decay_steps=20, min_ratio=0.1
    ) == pytest.approx(0.1)
