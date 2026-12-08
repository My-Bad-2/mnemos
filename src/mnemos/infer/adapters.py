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
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file

from mnemos.config.constants import SpecialByte
from mnemos.config.engine import CheckpointMeta
from mnemos.config.flat import FlatModelConfig, FlatTrainConfig
from mnemos.config.phase1 import Phase1ModelConfig, Phase1TrainConfig
from mnemos.infer.sampling import _sample_next_byte_impl
from mnemos.io.checkpoint import META_FILENAME, WEIGHTS_FILENAME, _format_tree_path
from mnemos.models.flat_lm import FlatCache, MnemosFlatLM
from mnemos.models.ngram import ByteBigram, ByteMLP
from mnemos.runtime import make_prng_key

if TYPE_CHECKING:
    from collections.abc import Sequence


class IncrementalByteModel(Protocol):
    """Protocol implemented by all phase adapters for ``mnemos-generate``."""

    @property
    def vocab_size(self) -> int: ...

    @property
    def model_kind(self) -> str: ...

    def prefill(
        self,
        prompt_bytes: Sequence[int] | np.ndarray,
        *,
        reset: bool = True,
    ) -> tuple[jax.Array, Any]: ...

    def step(
        self,
        next_byte: int,
        state: Any,
        *,
        reset: bool = False,
    ) -> tuple[jax.Array, Any]: ...

    def state_memory_bytes(self, state: Any) -> int: ...


class FlatLMAdapter:
    """Streaming ``O(1)`` cache adapter for ``MnemosFlatLM``."""

    def __init__(self, model: MnemosFlatLM, *, prefill_chunk_size: int | None = None) -> None:
        self.model = model
        self._chunk_size = (
            model.cfg.chunk_size if prefill_chunk_size is None else max(1, prefill_chunk_size)
        )

        @eqx.filter_jit
        def _step_fn(
            mod: MnemosFlatLM,
            token_2d: jax.Array,
            cache: FlatCache,
            rst_2d: jax.Array,
        ) -> tuple[jax.Array, FlatCache]:
            logits, next_cache = mod.call_with_cache(
                token_2d,
                cache=cache,
                is_fresh_cache=False,
                reset_mask=rst_2d,
            )
            assert next_cache is not None
            return logits[0, 0].astype(jnp.float32), next_cache

        @eqx.filter_jit
        def _chunk_prefill_fn(
            mod: MnemosFlatLM,
            tokens_2d: jax.Array,
            cache: FlatCache,
            rst_2d: jax.Array,
        ) -> tuple[jax.Array, FlatCache]:
            logits, next_cache = mod.call_with_cache(
                tokens_2d,
                cache=cache,
                is_fresh_cache=True,
                reset_mask=rst_2d,
            )
            assert next_cache is not None
            return logits[0, -1].astype(jnp.float32), next_cache

        @eqx.filter_jit
        def _chunk_cont_fn(
            mod: MnemosFlatLM,
            tokens_2d: jax.Array,
            cache: FlatCache,
            rst_2d: jax.Array,
        ) -> tuple[jax.Array, FlatCache]:
            logits, next_cache = mod.call_with_cache(
                tokens_2d,
                cache=cache,
                is_fresh_cache=False,
                reset_mask=rst_2d,
            )
            assert next_cache is not None
            return logits[0, -1].astype(jnp.float32), next_cache

        @eqx.filter_jit
        def _sample_and_step_fn(
            mod: MnemosFlatLM,
            logits_1d: jax.Array,
            cache: FlatCache,
            key: jax.Array,
            recent_bytes: jax.Array,
            recent_valid: jax.Array,
            recent_ptr: jax.Array,
            allowed_mask: jax.Array | None,
            *,
            temperature: float,
            top_k: int,
            top_p: float,
            min_p: float,
            repetition_penalty: float,
        ) -> tuple[
            jax.Array,
            jax.Array,
            FlatCache,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ]:
            next_tok, next_key = _sample_next_byte_impl(
                logits_1d,
                key,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                allowed_mask=allowed_mask,
                recent_bytes=recent_bytes,
                recent_valid=recent_valid,
            )
            tok_2d = next_tok.reshape(1, 1)
            rst_2d = tok_2d == int(SpecialByte.BOS)
            raw_logits, next_cache = mod.call_with_cache(
                tok_2d,
                cache=cache,
                is_fresh_cache=False,
                reset_mask=rst_2d,
            )
            assert next_cache is not None
            next_rb = recent_bytes.at[recent_ptr].set(next_tok)
            next_rv = recent_valid.at[recent_ptr].set(True)
            next_ptr = (recent_ptr + 1) % recent_bytes.shape[0]
            return (
                next_tok,
                raw_logits[0, 0].astype(jnp.float32),
                next_cache,
                next_key,
                next_rb,
                next_rv,
                next_ptr,
            )

        self._step_fn = _step_fn
        self._chunk_prefill_fn = _chunk_prefill_fn
        self._chunk_cont_fn = _chunk_cont_fn
        self._sample_and_step_fn = _sample_and_step_fn

    @property
    def vocab_size(self) -> int:
        return self.model.cfg.vocab_size

    @property
    def model_kind(self) -> str:
        return "flat_lm"

    def prefill(
        self,
        prompt_bytes: Sequence[int] | np.ndarray,
        *,
        reset: bool = True,
    ) -> tuple[jax.Array, FlatCache]:
        """Encode ``prompt_bytes`` via fixed-size chunks + tail steps returning ``(logits, cache)``."""
        tokens = [int(b) for b in prompt_bytes]
        if reset and (not tokens or tokens[0] != int(SpecialByte.BOS)):
            tokens = [int(SpecialByte.BOS), *tokens]
        if not tokens:
            tokens = [int(SpecialByte.BOS)]

        cache = self.model.init_cache(batch_size=1, state_dtype=jnp.float32)
        chunk_len = self._chunk_size
        pos = 0
        last_logits = jnp.zeros((self.vocab_size,), dtype=jnp.float32)
        first_chunk = True

        while pos + chunk_len <= len(tokens):
            arr = jnp.asarray([tokens[pos : pos + chunk_len]], dtype=jnp.int32)
            rst = arr == int(SpecialByte.BOS)
            fn = self._chunk_prefill_fn if first_chunk else self._chunk_cont_fn
            last_logits, cache = fn(self.model, arr, cache, rst)
            first_chunk = False
            pos += chunk_len

        while pos < len(tokens):
            tok = tokens[pos]
            arr = jnp.asarray([[tok]], dtype=jnp.int32)
            rst = jnp.asarray([[tok == int(SpecialByte.BOS)]], dtype=jnp.bool_)
            last_logits, cache = self._step_fn(self.model, arr, cache, rst)
            pos += 1

        return last_logits, cache

    def step(
        self,
        next_byte: int,
        state: FlatCache,
        *,
        reset: bool = False,
    ) -> tuple[jax.Array, FlatCache]:
        """Advance ``FlatCache`` by one token at ``O(1)`` cost."""
        arr = jnp.asarray([[int(next_byte)]], dtype=jnp.int32)
        rst = jnp.asarray([[bool(reset or next_byte == int(SpecialByte.BOS))]], dtype=jnp.bool_)
        return self._step_fn(self.model, arr, state, rst)

    def sample_and_step(
        self,
        logits_1d: jax.Array,
        state: FlatCache,
        key: jax.Array,
        recent_bytes: jax.Array,
        recent_valid: jax.Array,
        recent_ptr: jax.Array,
        *,
        allowed_mask: jax.Array | None = None,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
    ) -> tuple[jax.Array, jax.Array, FlatCache, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Fused single-JIT sample + recent-ring update + ``O(1)`` cache step."""
        return self._sample_and_step_fn(
            self.model,
            logits_1d,
            state,
            key,
            recent_bytes,
            recent_valid,
            recent_ptr,
            allowed_mask,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
        )

    def state_memory_bytes(self, state: FlatCache) -> int:
        return state.memory_bytes()


class ByteMLPAdapter:
    """Sliding-context adapter for Phase 1 ``ByteMLP``."""

    def __init__(self, model: ByteMLP, *, pad_byte: int = 10) -> None:
        self.model = model
        self.context_len = model.context_len
        self.pad_byte = pad_byte

        @eqx.filter_jit
        def _fwd_fn(mod: ByteMLP, ctx_2d: jax.Array) -> jax.Array:
            return mod(ctx_2d)[0].astype(jnp.float32)

        self._fwd_fn = _fwd_fn

    @property
    def vocab_size(self) -> int:
        return self.model.vocab_size

    @property
    def model_kind(self) -> str:
        return "p1_ngram_mlp"

    def prefill(
        self,
        prompt_bytes: Sequence[int] | np.ndarray,
        *,
        reset: bool = True,
    ) -> tuple[jax.Array, np.ndarray]:
        _ = reset
        raw = [int(b) & 0xFF for b in prompt_bytes]
        if len(raw) >= self.context_len:
            ctx = np.asarray(raw[-self.context_len :], dtype=np.int32)
        else:
            pad_len = self.context_len - len(raw)
            ctx = np.asarray(([self.pad_byte] * pad_len) + raw, dtype=np.int32)
        logits = self._fwd_fn(self.model, jnp.asarray(ctx[None, :], dtype=jnp.int32))
        return logits, ctx

    def step(
        self,
        next_byte: int,
        state: np.ndarray,
        *,
        reset: bool = False,
    ) -> tuple[jax.Array, np.ndarray]:
        if reset:
            next_ctx = np.full((self.context_len,), self.pad_byte, dtype=np.int32)
        else:
            next_ctx = np.roll(state, -1)
        next_ctx[-1] = int(next_byte) & 0xFF
        logits = self._fwd_fn(self.model, jnp.asarray(next_ctx[None, :], dtype=jnp.int32))
        return logits, next_ctx

    def state_memory_bytes(self, state: np.ndarray) -> int:
        return int(state.nbytes)


class ByteBigramAdapter:
    """Adapter for Phase 1 count-based ``ByteBigram``."""

    def __init__(self, model: ByteBigram) -> None:
        self.model = model
        ln2 = float(np.log(2.0))
        self._log_table = jnp.asarray(model.log2_probs() * ln2, dtype=jnp.float32)

    @property
    def vocab_size(self) -> int:
        return self.model.vocab_size

    @property
    def model_kind(self) -> str:
        return "bigram"

    def prefill(
        self,
        prompt_bytes: Sequence[int] | np.ndarray,
        *,
        reset: bool = True,
    ) -> tuple[jax.Array, int]:
        _ = reset
        prev = int(prompt_bytes[-1]) & 0xFF if len(prompt_bytes) > 0 else 10
        return self._log_table[prev], prev

    def step(
        self,
        next_byte: int,
        state: int,
        *,
        reset: bool = False,
    ) -> tuple[jax.Array, int]:
        _ = state, reset
        cur = int(next_byte) & 0xFF
        return self._log_table[cur], cur

    def state_memory_bytes(self, state: int) -> int:
        _ = state
        return 8


def _restore_weights_only[TModel](ckpt_dir: Path, model_template: TModel) -> TModel:
    params_tmpl, static_tmpl = eqx.partition(model_template, eqx.is_array)
    tmpl_with_path, treedef = jax.tree_util.tree_flatten_with_path(params_tmpl)
    loaded = load_file(str(ckpt_dir / WEIGHTS_FILENAME))
    expected_keys = {_format_tree_path(kp) for kp, _ in tmpl_with_path}
    actual_keys = set(loaded.keys())
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Checkpoint tensor key mismatch (missing={missing[:5]}, extra={extra[:5]})"
        )
    restored: list[jax.Array] = []
    for kp, leaf in tmpl_with_path:
        key_name = _format_tree_path(kp)
        arr_np = loaded[key_name]
        if tuple(arr_np.shape) != tuple(leaf.shape):
            raise ValueError(
                f"Shape mismatch for {key_name!r}: expected {leaf.shape}, got {arr_np.shape}"
            )
        restored.append(jnp.asarray(arr_np, dtype=leaf.dtype))
    restored_params = jax.tree_util.tree_unflatten(treedef, restored)
    return eqx.combine(restored_params, static_tmpl)


def _find_config_path(ckpt_dir: Path, explicit: Path | str | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    for cand in (
        ckpt_dir / "config.json",
        ckpt_dir.parent / "config.json",
        ckpt_dir.parent.parent / "config.json",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not locate config.json for checkpoint {ckpt_dir}; pass --config explicitly."
    )


def load_generation_model(
    checkpoint: Path | str,
    *,
    config_path: Path | str | None = None,
) -> tuple[IncrementalByteModel, dict[str, Any]]:
    """Auto-detect and load ``MnemosFlatLM``, ``ByteMLP``, or ``ByteBigram`` from disk."""
    ckpt_path = Path(checkpoint)
    if ckpt_path.is_file() and ckpt_path.suffix == ".safetensors":
        bigram = ByteBigram.load(ckpt_path)
        return ByteBigramAdapter(bigram), {"arch": "bigram", "checkpoint": str(ckpt_path)}

    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    cfg_file = _find_config_path(ckpt_path, config_path)
    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    arch = raw.get("arch")

    meta_info: dict[str, Any] = {"arch": arch, "checkpoint": str(ckpt_path), "config": str(cfg_file)}
    meta_file = ckpt_path / META_FILENAME
    ckpt_hash: str | None = None
    if meta_file.is_file():
        meta = CheckpointMeta.from_json(meta_file)
        ckpt_hash = meta.config_hash
        meta_info["step"] = meta.step

    if arch == "flat_lm":
        if "model" in raw:
            train_cfg = FlatTrainConfig.model_validate(raw)
            if ckpt_hash is not None and train_cfg.config_hash() != ckpt_hash:
                raise ValueError(
                    f"Config hash mismatch: {train_cfg.config_hash()!r} != {ckpt_hash!r}"
                )
            model_cfg = train_cfg.model
            dtype = train_cfg.compute_jnp_dtype()
            backend = train_cfg.kernel_backend
            seed = train_cfg.seed
        else:
            model_cfg = FlatModelConfig.model_validate(raw)
            dtype = jnp.dtype(jnp.bfloat16)
            backend = "auto"
            seed = 1337
        tmpl = MnemosFlatLM(model_cfg, key=make_prng_key(seed), dtype=dtype, kernel_backend=backend)
        model = _restore_weights_only(ckpt_path, tmpl)
        meta_info["param_count"] = model.param_count()
        return FlatLMAdapter(model), meta_info

    if arch == "p1_ngram_mlp":
        if "model" in raw:
            train_cfg_p1 = Phase1TrainConfig.model_validate(raw)
            if ckpt_hash is not None and train_cfg_p1.config_hash() != ckpt_hash:
                raise ValueError(
                    f"Config hash mismatch: {train_cfg_p1.config_hash()!r} != {ckpt_hash!r}"
                )
            p1_model_cfg = train_cfg_p1.model
            p1_dtype = train_cfg_p1.compute_jnp_dtype()
            p1_seed = train_cfg_p1.seed
        else:
            p1_model_cfg = Phase1ModelConfig.model_validate(raw)
            p1_dtype = jnp.dtype(jnp.bfloat16)
            p1_seed = 1337
        tmpl_p1 = ByteMLP(p1_model_cfg, key=make_prng_key(p1_seed), dtype=p1_dtype)
        model_p1 = _restore_weights_only(ckpt_path, tmpl_p1)
        meta_info["param_count"] = model_p1.param_count()
        return ByteMLPAdapter(model_p1), meta_info

    raise ValueError(f"Unsupported architecture in {cfg_file}: {arch!r}")
