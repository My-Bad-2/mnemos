from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.infer.adapters import (
        ByteBigramAdapter,
        ByteMLPAdapter,
        IncrementalByteModel,
        MixerLMAdapter,
        load_generation_model,
    )
    from mnemos.infer.sampling import GenerationConfig, resolve_dtype, sample_next_byte
    from mnemos.infer.stream import ByteGenerator, GenerationSession

_EXPORTS: dict[str, tuple[str, str]] = {
    "ByteBigramAdapter": ("mnemos.infer.adapters", "ByteBigramAdapter"),
    "ByteGenerator": ("mnemos.infer.stream", "ByteGenerator"),
    "ByteMLPAdapter": ("mnemos.infer.adapters", "ByteMLPAdapter"),
    "GenerationConfig": ("mnemos.infer.sampling", "GenerationConfig"),
    "GenerationSession": ("mnemos.infer.stream", "GenerationSession"),
    "IncrementalByteModel": ("mnemos.infer.adapters", "IncrementalByteModel"),
    "MixerLMAdapter": ("mnemos.infer.adapters", "MixerLMAdapter"),
    "load_generation_model": ("mnemos.infer.adapters", "load_generation_model"),
    "resolve_dtype": ("mnemos.infer.sampling", "resolve_dtype"),
    "sample_next_byte": ("mnemos.infer.sampling", "sample_next_byte"),
}

__all__ = [
    "ByteBigramAdapter",
    "ByteGenerator",
    "ByteMLPAdapter",
    "GenerationConfig",
    "GenerationSession",
    "IncrementalByteModel",
    "MixerLMAdapter",
    "load_generation_model",
    "resolve_dtype",
    "sample_next_byte",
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
