from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.nn.block import FastWeightBlock
    from mnemos.nn.ffn import SwiGLU
    from mnemos.nn.layers import ByteEmbedding, Linear, build_utf8_role_lut, utf8_roles
    from mnemos.nn.mixer import FastWeightMixer, MixerLayerState
    from mnemos.nn.ngram_embed import (
        HashedNGramEmbedding,
        MnemosByteEmbedding,
        NGramCache,
        compute_ngram_bucket_ids,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "ByteEmbedding": ("mnemos.nn.layers", "ByteEmbedding"),
    "FastWeightBlock": ("mnemos.nn.block", "FastWeightBlock"),
    "FastWeightMixer": ("mnemos.nn.mixer", "FastWeightMixer"),
    "HashedNGramEmbedding": ("mnemos.nn.ngram_embed", "HashedNGramEmbedding"),
    "Linear": ("mnemos.nn.layers", "Linear"),
    "MixerLayerState": ("mnemos.nn.mixer", "MixerLayerState"),
    "MnemosByteEmbedding": ("mnemos.nn.ngram_embed", "MnemosByteEmbedding"),
    "NGramCache": ("mnemos.nn.ngram_embed", "NGramCache"),
    "SwiGLU": ("mnemos.nn.ffn", "SwiGLU"),
    "build_utf8_role_lut": ("mnemos.nn.layers", "build_utf8_role_lut"),
    "compute_ngram_bucket_ids": ("mnemos.nn.ngram_embed", "compute_ngram_bucket_ids"),
    "utf8_roles": ("mnemos.nn.layers", "utf8_roles"),
}

__all__ = [
    "ByteEmbedding",
    "FastWeightBlock",
    "FastWeightMixer",
    "HashedNGramEmbedding",
    "Linear",
    "MixerLayerState",
    "MnemosByteEmbedding",
    "NGramCache",
    "SwiGLU",
    "build_utf8_role_lut",
    "compute_ngram_bucket_ids",
    "utf8_roles",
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
