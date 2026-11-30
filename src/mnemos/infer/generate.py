"""Compatibility re-export shim for incremental MNEMOS byte inference."""

from __future__ import annotations

from mnemos.infer.adapters import (
    ByteBigramAdapter,
    ByteMLPAdapter,
    IncrementalByteModel,
    MixerLMAdapter,
    load_generation_model,
)
from mnemos.infer.sampling import GenerationConfig, resolve_dtype, sample_next_byte
from mnemos.infer.stream import ByteGenerator, GenerationSession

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
