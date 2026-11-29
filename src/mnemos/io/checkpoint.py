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

import json
import os
import shutil
import tempfile
import time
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


def atomic_swap_dir(tmp_dir: Path, target: Path) -> None:
    """Atomically replace `target` with `tmp_dir`, rolling back cleanly on failure."""
    if not target.exists():
        os.replace(tmp_dir, target)
        return

    backup = target.parent / f".{target.name}.old.{os.getpid()}.{time.monotonic_ns()}"
    os.replace(target, backup)
    try:
        os.replace(tmp_dir, target)
    except BaseException:
        if not target.exists() and backup.exists():
            os.replace(backup, target)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def load_safetensors_to_device(path: str | Path, device: str | torch.device) -> dict[str, Tensor]:
    """Load safetensors weights onto CPU/CUDA directly, or stage through CPU for TorchTPU."""
    dev = torch.device(device)
    if dev.type == "tpu":
        weights = load_file(str(path), device="cpu")
        return {k: v.to(dev) for k, v in weights.items()}
    return load_file(str(path), device=str(dev))


def _encode_json_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return {"__tuple__": [_encode_json_value(item) for item in value]}
    if isinstance(value, list):
        return [_encode_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _encode_json_value(v) for k, v in value.items()}
    return value


def _decode_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        if "__tuple__" in value and len(value) == 1:
            return tuple(_decode_json_value(item) for item in value["__tuple__"])
        return {k: _decode_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_json_value(item) for item in value]
    return value


def _tensor_to_hex(tensor: Tensor) -> str:
    return bytes(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hex()


def _hex_to_tensor(hex_str: str) -> Tensor:
    raw = bytearray.fromhex(hex_str)
    if not raw:
        return torch.empty(0, dtype=torch.uint8)
    return torch.frombuffer(raw, dtype=torch.uint8).clone()


def serialize_rng_state(snap: RNGState) -> dict[str, Any]:
    """Encode an `RNGState` snapshot into pure pickle-free JSON primitives."""
    return {
        "schema_version": 1,
        "python_state": _encode_json_value(snap.python_state),
        "numpy_bitgen_state": _encode_json_value(snap.numpy_bitgen_state),
        "torch_cpu_hex": _tensor_to_hex(snap.torch_cpu_state),
        "torch_cuda_hex": [_tensor_to_hex(t) for t in snap.torch_cuda_states],
        "torch_tpu_hex": [_tensor_to_hex(t) for t in snap.torch_tpu_states],
    }


def deserialize_rng_state(payload: dict[str, Any]) -> RNGState:
    """Decode a JSON-serialized `RNGState` snapshot."""
    return RNGState(
        python_state=_decode_json_value(payload["python_state"]),
        numpy_bitgen_state=_decode_json_value(payload.get("numpy_bitgen_state")),
        torch_cpu_state=_hex_to_tensor(str(payload["torch_cpu_hex"])),
        torch_cuda_states=tuple(_hex_to_tensor(h) for h in payload.get("torch_cuda_hex", ())),
        torch_tpu_states=tuple(_hex_to_tensor(h) for h in payload.get("torch_tpu_hex", ())),
    )


def _move_state_tensors(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_state_tensors(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_state_tensors(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_state_tensors(v, device) for v in obj)
    return obj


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
    """Atomically write a MNEMOS checkpoint folder (weights.safetensors + meta.json + optim/rng)."""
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
        del tensors
        (tmp_dir / "meta.json").write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")

        if optimizer is not None:
            torch.save(optimizer.state_dict(), tmp_dir / "optim.pt")

        if save_rng:
            rng_snap = capture_rng_state(np_rng)
            (tmp_dir / "rng.json").write_text(
                json.dumps(serialize_rng_state(rng_snap), allow_nan=False) + "\n",
                encoding="utf-8",
            )

        atomic_swap_dir(tmp_dir, target)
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
    restore_rng: bool = True,
) -> CheckpointBundle:
    """Load weights, validate schema/config_hash, and optionally restore optimizer & RNG state."""
    ckpt_dir = Path(directory)
    meta = CheckpointMeta.model_validate_json((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.schema_version != 1:
        raise ValueError(f"Unsupported checkpoint schema_version {meta.schema_version}.")

    if expected_config is not None and meta.config_hash != expected_config.config_hash():
        msg = (
            f"Checkpoint config_hash mismatch: found '{meta.config_hash}', "
            f"expected '{expected_config.config_hash()}'."
        )
        raise ValueError(msg)

    dev = torch.device(device)
    weights = load_safetensors_to_device(ckpt_dir / "weights.safetensors", dev)
    model.load_state_dict(weights, strict=strict)

    if optimizer is not None:
        optim_path = ckpt_dir / "optim.pt"
        if not optim_path.exists():
            msg = f"Optimizer requested, but '{optim_path}' does not exist."
            raise FileNotFoundError(msg)

        map_loc = "cpu" if dev.type == "tpu" else str(dev)
        try:
            opt_state: dict[str, Any] = torch.load(
                optim_path, map_location=map_loc, weights_only=True
            )
        except RuntimeError:
            opt_state = torch.load(optim_path, map_location=map_loc, weights_only=False)
        if dev.type == "tpu":
            opt_state = _move_state_tensors(opt_state, dev)
        optimizer.load_state_dict(opt_state)

    rng_state: RNGState | None = None
    rng_json_path = ckpt_dir / "rng.json"
    rng_pt_path = ckpt_dir / "rng.pt"
    if rng_json_path.exists():
        rng_payload = json.loads(rng_json_path.read_text(encoding="utf-8"))
        rng_state = deserialize_rng_state(rng_payload)
    elif rng_pt_path.exists():
        # Legacy pickle-based rng.pt read-only fallback
        raw_rng: dict[str, Any] = torch.load(rng_pt_path, map_location="cpu", weights_only=False)
        rng_state = RNGState(
            python_state=raw_rng["python_state"],
            numpy_bitgen_state=raw_rng["numpy_bitgen_state"],
            torch_cpu_state=raw_rng["torch_cpu_state"],
            torch_cuda_states=tuple(raw_rng.get("torch_cuda_states", ())),
            torch_tpu_states=tuple(raw_rng.get("torch_tpu_states", ())),
        )

    if rng_state is not None and restore_rng:
        restore_rng_state(rng_state, np_rng)

    return CheckpointBundle(meta=meta, rng_state=rng_state)


def _checkpoint_sort_key(path: Path) -> tuple[int, int, str]:
    step = 0
    try:
        raw_meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        step = int(raw_meta.get("step", 0))
    except Exception:
        step = 0
    return (step, path.stat().st_mtime_ns, path.name)


def prune_checkpoints(root: str | Path, *, keep_last: int | None = None) -> list[Path]:
    """Delete older step checkpoints while always preserving `gate-*` dirs and `keep_last` (`None` = keep all)."""
    if keep_last is not None and keep_last < 0:
        raise ValueError(f"keep_last must be non-negative, got {keep_last}.")
    base = Path(root)
    if not base.exists() or keep_last is None:
        return []

    candidates = sorted(
        (
            p
            for p in base.iterdir()
            if p.is_dir() and not p.name.startswith((".", "gate-")) and (p / "meta.json").exists()
        ),
        key=_checkpoint_sort_key,
    )

    to_remove = candidates[:-keep_last] if keep_last > 0 else candidates
    for path in to_remove:
        shutil.rmtree(path)
    return to_remove
