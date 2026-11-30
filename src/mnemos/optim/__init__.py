from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.optim.muon import (
        MnemosOptim,
        ParameterSplit,
        build_optimizer,
        split_parameters,
        wsd_lr_multiplier,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "MnemosOptim": ("mnemos.optim.muon", "MnemosOptim"),
    "ParameterSplit": ("mnemos.optim.muon", "ParameterSplit"),
    "build_optimizer": ("mnemos.optim.muon", "build_optimizer"),
    "split_parameters": ("mnemos.optim.muon", "split_parameters"),
    "wsd_lr_multiplier": ("mnemos.optim.muon", "wsd_lr_multiplier"),
}

__all__ = [
    "MnemosOptim",
    "ParameterSplit",
    "build_optimizer",
    "split_parameters",
    "wsd_lr_multiplier",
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
