from __future__ import annotations

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def _init_cuda_cublas_context() -> None:
    if torch.cuda.is_available():
        torch.cuda.init()
        with torch.enable_grad():
            z = torch.ones((1, 1), device="cuda", dtype=torch.float64, requires_grad=True)
            (z @ z).sum().backward()
