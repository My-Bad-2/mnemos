"""
Copyright [2026] [Yash Verms]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mnemos.config import CheckpointMeta, EngineConfig
from mnemos.device import RNGState, capture_rng_state, restore_rng_state

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor, nn

    from mnemos.optim import MnemosOptim


@dataclass(frozen=True, slots=True)
class CheckpointBundle:
    """Loaded checkpoint metadata and optional restored RNG state."""

    meta: CheckpointMeta
    rng_state: RNGState | None


def _prepare_safetensors_dict(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Detach, move to CPU, and break shared storage so safetensors serialization never fails."""
    seen_ptrs: set[int] = set()
    clean: dict[str, Tensor] = {}
    for name, tensor in state_dict.items():
        t = tensor.detach().cpu().contiguous()
        ptr = t.data_ptr()

        if ptr in seen_ptrs:
            t = t.clone()
        else:
            seen_ptrs.add(ptr)
        clean[name] = t

    return clean


def save_checkpoint(
    directory: str | Path,
    model: nn.Module,
    config: EngineConfig,
    *,
    step: int = 0,
    data_manifest_hash: str = "none",
    optimizer: MnemosOptim | None = None,
    np_rng: np.random.Generator | None = None,
    save_rng: bool = True,
) -> CheckpointMeta:
    """Atomically write a MNEMOS checkpoint folder (weights.safetensors + meta.json + optim/rng).

    Writes into a sibling temporary directory and renames into place so a mid-write crash
    never leaves a half-written checkpoint.
    """
    target = Path(directory)
    target.parent.mkdir(parents=True, exist_ok=True)

    meta = CheckpointMeta(
        config_hash=config.config_hash(),
        data_manifest_hash=data_manifest_hash,
        step=step,
        config=config,
    )
    st_metadata = {
        "schema_version": str(meta.schema_version),
        "code_version": meta.code_version,
        "config_hash": meta.config_hash,
        "data_manifest_hash": meta.data_manifest_hash,
        "step": str(meta.step),
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp.", dir=target.parent))
    try:
        tensors = _prepare_safetensors_dict(model.state_dict())
        save_file(tensors, tmp_dir / "weights.safetensors", metadata=st_metadata)
        (tmp_dir / "meta.json").write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")

        if optimizer is not None:
            torch.save(optimizer.state_dict(), tmp_dir / "optim.pt")

        if save_rng:
            rng_snap = capture_rng_state(np_rng)
            torch.save(
                {
                    "python_state": rng_snap.python_state,
                    "numpy_bitgen_state": rng_snap.numpy_bitgen_state,
                    "torch_cpu_state": rng_snap.torch_cpu_state,
                    "torch_cuda_states": rng_snap.torch_cuda_states,
                },
                tmp_dir / "rng.pt",
            )

        # Remove old target only after new directory is completely flushed
        if target.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{target.name}.old.", dir=target.parent))
            backup.rmdir()
            os.replace(target, backup)
            try:
                os.replace(tmp_dir, target)
            except BaseException:
                os.replace(backup, target)
                raise
            shutil.rmtree(backup)
        else:
            os.replace(tmp_dir, target)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return meta


def read_safetensors_metadata(path: str | Path) -> dict[str, str]:
    """Read header metadata from a `weights.safetensors` file without loading any tensors."""
    with safe_open(Path(path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def load_checkpoint(
    directory: str | Path,
    model: nn.Module,
    *,
    expected_config: EngineConfig | None = None,
    optimizer: MnemosOptim | None = None,
    np_rng: np.random.Generator | None = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> CheckpointBundle:
    """Load weights, validate config_hash, and optionally restore optimizer & RNG state."""
    ckpt_dir = Path(directory)
    meta = CheckpointMeta.model_validate_json((ckpt_dir / "meta.json").read_text(encoding="utf-8"))

    if expected_config is not None and meta.config_hash != expected_config.config_hash():
        msg = (
            f"Checkpoint config_hash mismatch: found '{meta.config_hash}', "
            f"expected '{expected_config.config_hash()}'."
        )
        raise ValueError(msg)

    device_str = str(device)
    weights = load_file(ckpt_dir / "weights.safetensors", device=device_str)
    model.load_state_dict(weights, strict=strict)

    if optimizer is not None:
        optim_path = ckpt_dir / "optim.pt"
        if not optim_path.exists():
            msg = f"Optimizer requested, but '{optim_path}' does not exist."
            raise FileNotFoundError(msg)

        opt_state: dict[str, Any] = torch.load(
            optim_path, map_location=device_str, weights_only=False
        )
        optimizer.load_state_dict(opt_state)

    rng_state: RNGState | None = None
    rng_path = ckpt_dir / "rng.pt"
    if rng_path.exists():
        raw_rng: dict[str, Any] = torch.load(rng_path, map_location="cpu", weights_only=False)
        rng_state = RNGState(
            python_state=raw_rng["python_state"],
            numpy_bitgen_state=raw_rng["numpy_bitgen_state"],
            torch_cpu_state=raw_rng["torch_cpu_state"],
            torch_cuda_states=tuple(raw_rng["torch_cuda_states"]),
        )
        if rng_state is not None:
            restore_rng_state(rng_state, np_rng)

    return CheckpointBundle(meta=meta, rng_state=rng_state)


def prune_checkpoints(root: str | Path, *, keep_last: int = 3) -> list[Path]:
    """Delete older step checkpoints while always preserving `gate-*` directories and `keep_last`."""
    base = Path(root)
    if not base.exists() or keep_last < 0:
        return []

    candidates = sorted(
        (
            p
            for p in base.iterdir()
            if p.is_dir() and not p.name.startswith((".", "gate-")) and (p / "meta.json").exists()
        ),
        key=lambda p: p.stat().st_mtime,
    )

    to_remove = candidates[:-keep_last] if keep_last > 0 else candidates
    for path in to_remove:
        shutil.rmtree(path)
    return to_remove
