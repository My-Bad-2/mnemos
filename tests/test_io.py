from __future__ import annotations

import os
import random
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mnemos.config import EngineConfig, OptimConfig
from mnemos.device import seed_everything
from mnemos.io import (
    load_checkpoint,
    prune_checkpoints,
    read_safetensors_metadata,
    save_checkpoint,
)
from mnemos.nn import Linear
from mnemos.optim import build_optimizer

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.eng
def test_atomic_checkpoint_roundtrip_weights_optim_and_rng(tmp_path: Path) -> None:
    np_rng = seed_everything(99, deterministic=True)
    cfg = EngineConfig(d_model=16, n_heads=2, head_dim=8, optim=OptimConfig(lr=5e-2))

    dev = torch.device("cuda")
    model = Linear(16, 16, bias=True, use_muon=True).to(dev)
    opt = build_optimizer(model, cfg.optim)

    x = torch.randn(8, 16, device=dev)
    y = torch.randn(8, 16, device=dev)
    opt.zero_grad()
    F.mse_loss(model(x), y).backward()
    opt.step()

    ckpt_dir = tmp_path / "step-0001"
    meta = save_checkpoint(
        ckpt_dir,
        model,
        cfg,
        step=1,
        data_manifest_hash="abc123",
        optimizer=opt,
        np_rng=np_rng,
    )

    # Verify standalone safetensors header carries provenance
    header = read_safetensors_metadata(ckpt_dir / "weights.safetensors")
    assert header["config_hash"] == cfg.config_hash()
    assert header["step"] == "1"
    assert header["data_manifest_hash"] == "abc123"

    # Capture expected next-step RNG & training loss
    expected_py = random.random()
    expected_np = np_rng.standard_normal(4)
    expected_t = torch.randn(4)

    opt.zero_grad()
    expected_loss = F.mse_loss(model(x), y)
    expected_loss.backward()
    opt.step()

    # Load into fresh model & optimizer and verify bit-exact resume
    fresh_model = Linear(16, 16, bias=True, use_muon=True).to(dev)
    fresh_opt = build_optimizer(fresh_model, cfg.optim)
    fresh_rng = np.random.default_rng(0)

    bundle = load_checkpoint(
        ckpt_dir,
        fresh_model,
        expected_config=cfg,
        optimizer=fresh_opt,
        np_rng=fresh_rng,
        device=dev,
    )
    assert bundle.meta == meta
    assert random.random() == expected_py
    assert np.array_equal(fresh_rng.standard_normal(4), expected_np)
    assert torch.equal(torch.randn(4), expected_t)

    fresh_opt.zero_grad()
    resumed_loss = F.mse_loss(fresh_model(x), y)
    resumed_loss.backward()
    fresh_opt.step()

    assert resumed_loss.item() == expected_loss.item()
    assert torch.equal(fresh_model.weight, model.weight)


@pytest.mark.eng
def test_load_checkpoint_rejects_mismatched_config_hash(tmp_path: Path) -> None:
    cfg_a = EngineConfig(d_model=16, n_heads=2, head_dim=8)
    cfg_b = EngineConfig(d_model=32, n_heads=4, head_dim=8)

    model = Linear(16, 16)
    ckpt_dir = tmp_path / "step-0001"
    save_checkpoint(ckpt_dir, model, cfg_a, step=1)

    with pytest.raises(ValueError, match="config_hash mismatch"):
        load_checkpoint(ckpt_dir, Linear(16, 16), expected_config=cfg_b)


@pytest.mark.eng
def test_prune_checkpoints_keeps_last_n_and_all_gates(tmp_path: Path) -> None:
    cfg = EngineConfig(d_model=16, n_heads=2, head_dim=8)
    model = Linear(16, 16)

    names = ["step-1", "gate-p0", "step-2", "step-3", "step-4"]
    for idx, name in enumerate(names):
        d = tmp_path / name
        save_checkpoint(d, model, cfg, step=idx)
        os.utime(d, (1000 + idx * 10, 1000 + idx * 10))

    removed = prune_checkpoints(tmp_path, keep_last=2)
    assert {p.name for p in removed} == {"step-1", "step-2"}
    assert (tmp_path / "gate-p0").exists()
    assert (tmp_path / "step-3").exists()
    assert (tmp_path / "step-4").exists()
