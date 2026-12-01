from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.ops.attention import scaled_dot_product_attention
    from mnemos.ops.delta_rule import (
        DeltaRuleMode,
        delta_rule,
        delta_rule_chunkwise,
        delta_rule_recurrent,
        delta_rule_step,
    )
    from mnemos.ops.losses import ByteLoss, ByteLossOutput, byte_cross_entropy_with_z_loss
    from mnemos.ops.norms import RMSNorm, add_rms_norm, qk_norm, rms_norm
    from mnemos.ops.quote_automaton import QuoteAutomaton, QuoteCursor

_EXPORTS: dict[str, tuple[str, str]] = {
    "ByteLoss": ("mnemos.ops.losses", "ByteLoss"),
    "ByteLossOutput": ("mnemos.ops.losses", "ByteLossOutput"),
    "DeltaRuleMode": ("mnemos.ops.delta_rule", "DeltaRuleMode"),
    "QuoteAutomaton": ("mnemos.ops.quote_automaton", "QuoteAutomaton"),
    "QuoteCursor": ("mnemos.ops.quote_automaton", "QuoteCursor"),
    "RMSNorm": ("mnemos.ops.norms", "RMSNorm"),
    "add_rms_norm": ("mnemos.ops.norms", "add_rms_norm"),
    "byte_cross_entropy_with_z_loss": ("mnemos.ops.losses", "byte_cross_entropy_with_z_loss"),
    "delta_rule": ("mnemos.ops.delta_rule", "delta_rule"),
    "delta_rule_chunkwise": ("mnemos.ops.delta_rule", "delta_rule_chunkwise"),
    "delta_rule_recurrent": ("mnemos.ops.delta_rule", "delta_rule_recurrent"),
    "delta_rule_step": ("mnemos.ops.delta_rule", "delta_rule_step"),
    "qk_norm": ("mnemos.ops.norms", "qk_norm"),
    "rms_norm": ("mnemos.ops.norms", "rms_norm"),
    "scaled_dot_product_attention": ("mnemos.ops.attention", "scaled_dot_product_attention"),
}

__all__ = [
    "ByteLoss",
    "ByteLossOutput",
    "DeltaRuleMode",
    "QuoteAutomaton",
    "QuoteCursor",
    "RMSNorm",
    "add_rms_norm",
    "byte_cross_entropy_with_z_loss",
    "delta_rule",
    "delta_rule_chunkwise",
    "delta_rule_recurrent",
    "delta_rule_step",
    "qk_norm",
    "rms_norm",
    "scaled_dot_product_attention",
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


# Eagerly bind callable `delta_rule` over the identically named submodule attribute
# so submodule imports (e.g. `from mnemos.ops.delta_rule import ...`) never shadow it.
from mnemos.ops.delta_rule import delta_rule  # noqa: E402, RUF100

