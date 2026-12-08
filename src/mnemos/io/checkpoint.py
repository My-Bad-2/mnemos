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

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import msgpack
import numpy as np
from safetensors.numpy import load_file, save_file

from mnemos.config.engine import CheckpointMeta
from mnemos.io.atomic import atomic_write_bytes, atomic_write_via_temp_path
from mnemos.runtime import capture_prng_state, restore_prng_state

WEIGHTS_FILENAME = "weights.safetensors"
STATE_FILENAME = "state.msgpack"
META_FILENAME = "meta.json"


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint[TModel]:
    """Container returned by ``load_checkpoint``."""

    model: TModel
    opt_state: Any
    prng_key: jax.Array
    meta: CheckpointMeta
    loader_state: Any


def _path_key_part(part: Any) -> str:
    if hasattr(part, "name"):
        return f"a:{part.name}"
    if hasattr(part, "idx"):
        return f"i:{part.idx}"
    if hasattr(part, "key"):
        return f"k:{part.key!r}"
    return f"r:{part!r}"


def _format_tree_path(key_path: tuple[Any, ...]) -> str:
    if not key_path:
        return "root"
    return "/".join(_path_key_part(part) for part in key_path)


def _encode_leaf(leaf: Any) -> dict[str, Any]:
    if isinstance(leaf, (jax.Array, np.ndarray, np.generic)):
        arr = np.ascontiguousarray(np.asarray(leaf))
        return {
            "kind": "array",
            "dtype": str(arr.dtype),
            "shape": [int(dim) for dim in arr.shape],
            "bytes": arr.tobytes(),
        }
    if isinstance(leaf, bool):
        return {"kind": "bool", "value": leaf}
    if isinstance(leaf, int):
        return {"kind": "int", "value": leaf}
    if isinstance(leaf, float):
        return {"kind": "float", "value": leaf}
    raise TypeError(f"Unsupported optimizer state leaf type for checkpointing: {type(leaf)!r}")


def _decode_leaf(payload: dict[str, Any]) -> Any:
    kind = payload["kind"]
    if kind == "array":
        dtype_name = str(payload["dtype"])
        np_dtype = (
            np.dtype(jnp.bfloat16) if dtype_name == "bfloat16" else np.dtype(dtype_name)
        )
        shape = tuple(int(dim) for dim in payload["shape"])
        arr = np.frombuffer(payload["bytes"], dtype=np_dtype).reshape(shape).copy()
        return jnp.asarray(arr, dtype=arr.dtype)
    if kind in ("bool", "int", "float"):
        return payload["value"]
    raise ValueError(f"Unknown serialized leaf kind: {kind!r}")


def save_checkpoint(
    ckpt_dir: Path | str,
    *,
    model: Any,
    opt_state: Any,
    prng_key: jax.Array,
    meta: CheckpointMeta,
    loader_state: Any = None,
) -> Path:
    """Atomically save ``weights.safetensors``, ``state.msgpack``, and commit ``meta.json``."""
    target_dir = Path(ckpt_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    arrays_tree = eqx.filter(model, eqx.is_array)
    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(arrays_tree)
    tensors: dict[str, np.ndarray] = {}
    for key_path, leaf in leaves_with_path:
        name = _format_tree_path(key_path)
        if name in tensors:
            raise ValueError(f"Duplicate tensor path key during checkpoint save: {name!r}")
        tensors[name] = np.ascontiguousarray(np.asarray(leaf))

    atomic_write_via_temp_path(
        target_dir / WEIGHTS_FILENAME,
        lambda tmp: save_file(tensors, str(tmp)),
    )

    opt_leaves, _ = jax.tree_util.tree_flatten(opt_state)
    state_payload = {
        "format_version": 1,
        "opt_leaves": [_encode_leaf(leaf) for leaf in opt_leaves],
        "prng": capture_prng_state(prng_key),
        "loader_state": loader_state,
    }
    packed_state = msgpack.packb(state_payload, use_bin_type=True)
    if not isinstance(packed_state, bytes):
        raise TypeError("msgpack.packb did not return bytes")
    atomic_write_bytes(target_dir / STATE_FILENAME, packed_state)

    # Write meta.json last as the atomic commit marker.
    meta.to_json(target_dir / META_FILENAME)
    return target_dir


def load_checkpoint[TModel](
    ckpt_dir: Path | str,
    *,
    model_template: TModel,
    opt_state_template: Any,
    expected_config_hash: str | None = None,
) -> LoadedCheckpoint[TModel]:
    """Load and validate an atomic checkpoint against model/optimizer templates."""
    source_dir = Path(ckpt_dir)
    meta = CheckpointMeta.from_json(source_dir / META_FILENAME)
    if expected_config_hash is not None and meta.config_hash != expected_config_hash:
        raise ValueError(
            f"Checkpoint config_hash mismatch: expected {expected_config_hash!r}, "
            f"got {meta.config_hash!r}"
        )

    params_tmpl, static_tmpl = eqx.partition(model_template, eqx.is_array)
    tmpl_with_path, model_treedef = jax.tree_util.tree_flatten_with_path(params_tmpl)
    loaded_tensors = load_file(str(source_dir / WEIGHTS_FILENAME))

    expected_keys = {_format_tree_path(kp) for kp, _ in tmpl_with_path}
    actual_keys = set(loaded_tensors.keys())
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Checkpoint tensor key mismatch (missing={missing[:5]}, extra={extra[:5]})"
        )

    restored_model_leaves: list[jax.Array] = []
    for key_path, tmpl_leaf in tmpl_with_path:
        key_name = _format_tree_path(key_path)
        arr_np = loaded_tensors[key_name]
        if tuple(arr_np.shape) != tuple(tmpl_leaf.shape):
            raise ValueError(
                f"Shape mismatch for tensor {key_name!r}: expected {tmpl_leaf.shape}, "
                f"got {arr_np.shape}"
            )
        restored_model_leaves.append(jnp.asarray(arr_np, dtype=tmpl_leaf.dtype))

    restored_params = jax.tree_util.tree_unflatten(model_treedef, restored_model_leaves)
    restored_model = eqx.combine(restored_params, static_tmpl)

    raw_state = (source_dir / STATE_FILENAME).read_bytes()
    state_payload = msgpack.unpackb(raw_state, raw=False)
    tmpl_opt_leaves, opt_treedef = jax.tree_util.tree_flatten(opt_state_template)
    encoded_opt_leaves = state_payload["opt_leaves"]
    if len(encoded_opt_leaves) != len(tmpl_opt_leaves):
        raise ValueError(
            f"Optimizer state leaf count mismatch: expected {len(tmpl_opt_leaves)}, "
            f"got {len(encoded_opt_leaves)}"
        )

    restored_opt_leaves = [_decode_leaf(item) for item in encoded_opt_leaves]
    restored_opt_state = jax.tree_util.tree_unflatten(opt_treedef, restored_opt_leaves)
    restored_key = restore_prng_state(state_payload["prng"])
    loader_state = state_payload.get("loader_state")

    return LoadedCheckpoint(
        model=restored_model,
        opt_state=restored_opt_state,
        prng_key=restored_key,
        meta=meta,
        loader_state=loader_state,
    )


def prune_checkpoints(root: Path | str, keep_last: int) -> list[Path]:
    """Remove older checkpoints under ``root`` while keeping the latest ``keep_last``."""
    if keep_last < 0:
        raise ValueError(f"keep_last must be >= 0, got {keep_last}")

    root_path = Path(root)
    if not root_path.exists():
        return []

    found: list[tuple[int, str, Path]] = []
    for entry in root_path.iterdir():
        if not entry.is_dir():
            continue
        meta_path = entry / META_FILENAME
        if not meta_path.is_file():
            continue
        meta = CheckpointMeta.from_json(meta_path)
        found.append((meta.step, entry.name, entry))

    found.sort(key=lambda item: (item[0], item[1]))
    to_remove = found if keep_last == 0 else found[:-keep_last]
    removed: list[Path] = []
    for _, _, ckpt_path in to_remove:
        shutil.rmtree(ckpt_path)
        removed.append(ckpt_path)
    return removed
