from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from mnemos.config import EngineConfig, ModeFlag, OptimConfig, SourceTag
from mnemos.device import seed_everything
from mnemos.nn import ByteEmbedding, Linear
from mnemos.ops import ByteLoss, RMSNorm, delta_rule
from mnemos.optim import build_optimizer


def _run_mini_engine_steps(seed: int) -> tuple[list[float], dict[str, torch.Tensor]]:
    seed_everything(seed, deterministic=True)
    cfg = EngineConfig(d_model=32, n_heads=2, head_dim=16, optim=OptimConfig(lr=1e-2))

    class MiniPhase0Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = ByteEmbedding(cfg.d_model)
            self.norm = RMSNorm(cfg.d_model)
            self.proj = Linear(cfg.d_model, 6 * cfg.d_model, use_muon=True)
            self.head = Linear(cfg.d_model, cfg.vocab_size, use_muon=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            b, t = ids.shape
            x = self.norm(self.emb(ids))
            q, k, v, a_raw, e_raw, w_raw = self.proj(x).chunk(6, dim=-1)
            q = F.normalize(q.view(b, t, cfg.n_heads, cfg.head_dim).transpose(1, 2), dim=-1)
            k = F.normalize(k.view(b, t, cfg.n_heads, cfg.head_dim).transpose(1, 2), dim=-1)
            v = v.view(b, t, cfg.n_heads, cfg.head_dim).transpose(1, 2)
            a = torch.exp(
                -F.softplus(a_raw.view(b, t, cfg.n_heads, cfg.head_dim).transpose(1, 2) - 4.0)
            )
            e = 2.0 * torch.sigmoid(e_raw.view(b, t, cfg.n_heads, cfg.head_dim).transpose(1, 2))
            w = torch.sigmoid(w_raw.view(b, t, cfg.n_heads, cfg.head_dim).transpose(1, 2))
            o, _ = delta_rule(q, k, v, a, e, w, chunk_size=8)
            h = o.transpose(1, 2).reshape(b, t, cfg.d_model)
            return self.head(h)

    dev = torch.device("cuda")
    model = MiniPhase0Model().to(dev)
    loss_fn = ByteLoss(z_loss_weight=cfg.z_loss_weight).to(dev)
    opt = build_optimizer(model, cfg.optim)

    ids = torch.randint(0, 256, (2, 16), device=dev, dtype=torch.long)
    targets = torch.randint(0, 256, (2, 16), device=dev, dtype=torch.long)
    tags = torch.full_like(targets, int(SourceTag.DOCUMENT))

    losses: list[float] = []
    for _ in range(5):
        opt.zero_grad()
        logits = model(ids)
        out = loss_fn(logits, targets, source_tags=tags, mode=ModeFlag.FACTUAL)
        out.total.backward()
        opt.clip_gradients()
        opt.step()
        losses.append(out.total.item())

    return losses, {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.mark.eng
def test_cuda_determinism_is_bit_identical() -> None:
    losses_a, state_a = _run_mini_engine_steps(seed=2026)
    losses_b, state_b = _run_mini_engine_steps(seed=2026)

    assert losses_a == losses_b
    for name in state_a:
        assert torch.equal(state_a[name], state_b[name]), f"Mismatch in parameter '{name}'"
