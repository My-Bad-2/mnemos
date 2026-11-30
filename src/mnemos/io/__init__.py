from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.io.checkpoint import (
        CheckpointBundle,
        load_checkpoint,
        prune_checkpoints,
        read_safetensors_metadata,
        save_checkpoint,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "CheckpointBundle": ("mnemos.io.checkpoint", "CheckpointBundle"),
    "load_checkpoint": ("mnemos.io.checkpoint", "load_checkpoint"),
    "prune_checkpoints": ("mnemos.io.checkpoint", "prune_checkpoints"),
    "read_safetensors_metadata": ("mnemos.io.checkpoint", "read_safetensors_metadata"),
    "save_checkpoint": ("mnemos.io.checkpoint", "save_checkpoint"),
}

__all__ = [
    "CheckpointBundle",
    "load_checkpoint",
    "prune_checkpoints",
    "read_safetensors_metadata",
    "save_checkpoint",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
