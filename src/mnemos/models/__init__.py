from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.models.bigram import LN2, ByteBigram
    from mnemos.models.mixer_lm import MixerCache, MixerLossOutput, MnemosMixerLM
    from mnemos.models.mlp import ByteMLP, ByteMLPLoss

_EXPORTS: dict[str, tuple[str, str]] = {
    "LN2": ("mnemos.models.bigram", "LN2"),
    "ByteBigram": ("mnemos.models.bigram", "ByteBigram"),
    "ByteMLP": ("mnemos.models.mlp", "ByteMLP"),
    "ByteMLPLoss": ("mnemos.models.mlp", "ByteMLPLoss"),
    "MixerCache": ("mnemos.models.mixer_lm", "MixerCache"),
    "MixerLossOutput": ("mnemos.models.mixer_lm", "MixerLossOutput"),
    "MnemosMixerLM": ("mnemos.models.mixer_lm", "MnemosMixerLM"),
}

__all__ = [
    "LN2",
    "ByteBigram",
    "ByteMLP",
    "ByteMLPLoss",
    "MixerCache",
    "MixerLossOutput",
    "MnemosMixerLM",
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
