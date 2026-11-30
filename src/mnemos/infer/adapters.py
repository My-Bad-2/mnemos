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
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from safetensors import safe_open

from mnemos.config import (
    Phase1ModelConfig,
    Phase2ModelConfig,
    Phase2TrainConfig,
    SpecialByte,
    TrainConfig,
)
from mnemos.device import DeviceSpec, compile_step, configure_backend, probe_device
from mnemos.infer.sampling import resolve_dtype
from mnemos.io.checkpoint import load_safetensors_to_device
from mnemos.models.bigram import ByteBigram
from mnemos.models.mixer_lm import MixerCache, MnemosMixerLM
from mnemos.models.mlp import ByteMLP

if TYPE_CHECKING:
    from torch import Tensor


@runtime_checkable
class IncrementalByteModel(Protocol):
    """Protocol for tokenizer-free autoregressive models supporting cached single-byte stepping.

    Both Phase 1 baselines (`ByteMLPAdapter`, `ByteBigramAdapter`) and Phase 2+
    recurrent fast-weight models (`MixerLMAdapter`) satisfy this interface.
    """

    vocab_size: int
    device: torch.device

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, Any]:
        """Consume a 1-D `(L,)` uint8/long tensor of prompt bytes and return `(logits_1d, state)`."""
        ...

    def step(self, next_byte: Tensor, state: Any) -> tuple[Tensor, Any]:
        """Advance cached `state` by one scalar byte tensor and return `(logits_1d, next_state)`."""
        ...


class ByteMLPAdapter:
    """O(1)-step sliding-window adapter around `ByteMLP` with optional `torch.compile`."""

    def __init__(
        self,
        model: ByteMLP,
        *,
        spec: DeviceSpec,
        dtype: torch.dtype,
        compile_model: bool = False,
        pad_byte: int = ord(" "),
    ) -> None:
        self.model = model.to(device=spec.device, dtype=dtype).eval()
        self.device = spec.device
        self.dtype = dtype
        self.context_len = model.config.context_len
        self.vocab_size = model.config.vocab_size
        self.pad_byte = pad_byte

        def _forward_window(window: Tensor) -> Tensor:
            return self.model(window)[0]

        self._forward_fn = compile_step(
            _forward_window,
            spec,
            enable=compile_model,
            fullgraph=True,
            dynamic=False,
        )

    def _window_from_prompt(self, prompt_bytes: Tensor) -> Tensor:
        ids = prompt_bytes.to(device=self.device, dtype=torch.long).reshape(-1)
        length = int(ids.numel())
        if length >= self.context_len:
            return ids[-self.context_len :].reshape(1, self.context_len)
        window = torch.full(
            (1, self.context_len),
            self.pad_byte,
            device=self.device,
            dtype=torch.long,
        )
        if length > 0:
            window[0, self.context_len - length :] = ids
        return window

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, Tensor]:
        with torch.inference_mode():
            window = self._window_from_prompt(prompt_bytes)
            logits = self._forward_fn(window)
            return logits.detach(), window

    def step(self, next_byte: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        with torch.inference_mode():
            next_id = next_byte.to(device=self.device, dtype=torch.long).reshape(1, 1)
            next_window = torch.cat((state[:, 1:], next_id), dim=1)
            logits = self._forward_fn(next_window)
            return logits.detach(), next_window


class ByteBigramAdapter:
    """O(1)-step adapter around `ByteBigram` transition log-probabilities."""

    def __init__(
        self, bigram: ByteBigram, *, device: torch.device, pad_byte: int = ord(" ")
    ) -> None:
        self.bigram = bigram
        self.device = device
        self.vocab_size = bigram.vocab_size
        self.pad_byte = pad_byte

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, Tensor]:
        ids = prompt_bytes.to(device=self.device, dtype=torch.long).reshape(-1)
        if ids.numel() > 0:
            last = ids[-1:].reshape(1, 1)
        else:
            last = torch.tensor([[self.pad_byte]], device=self.device, dtype=torch.long)
        logits = self.bigram.forward_logits(last)[0]
        return logits, last

    def step(self, next_byte: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        _ = state
        last = next_byte.to(device=self.device, dtype=torch.long).reshape(1, 1)
        logits = self.bigram.forward_logits(last)[0]
        return logits, last


class MixerLMAdapter:
    """Chunkwise-prefill + O(1) recurrent-step adapter around `MnemosMixerLM`."""

    def __init__(
        self,
        model: MnemosMixerLM,
        *,
        spec: DeviceSpec,
        dtype: torch.dtype,
        compile_model: bool = False,
        prepend_bos: bool = True,
    ) -> None:
        self.model = model.to(device=spec.device, dtype=dtype).eval()
        self.device = spec.device
        self.dtype = dtype
        self.vocab_size = model.config.vocab_size
        self.prepend_bos = prepend_bos

        def _step_forward(next_id: Tensor, state: MixerCache) -> tuple[Tensor, MixerCache]:
            logits, next_state = self.model(
                next_id,
                cache=state,
                scan_mode="recurrent",
                return_cache=True,
            )
            return logits[0, -1], next_state

        self._step_fn = compile_step(
            _step_forward,
            spec,
            enable=compile_model,
            fullgraph=True,
            dynamic=False,
        )

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, MixerCache]:
        """Prefill prompt in fast chunkwise-parallel mode and return `(logits_1d, MixerCache)`."""
        with torch.inference_mode():
            ids = prompt_bytes.to(device=self.device, dtype=torch.long).reshape(-1)
            if self.prepend_bos or ids.numel() == 0:
                bos = torch.tensor([int(SpecialByte.BOS)], device=self.device, dtype=torch.long)
                ids = torch.cat((bos, ids), dim=0) if ids.numel() > 0 else bos

            seq = ids.unsqueeze(0)  # (1, L)
            logits, cache = self.model(
                seq,
                scan_mode="chunkwise",
                return_cache=True,
            )
            return logits[0, -1].detach(), cache

    def step(self, next_byte: Tensor, state: MixerCache) -> tuple[Tensor, MixerCache]:
        """Advance `MixerCache` by one byte in O(1) time via the recurrent delta-rule step."""
        with torch.inference_mode():
            next_id = next_byte.to(device=self.device, dtype=torch.long).reshape(1, 1)
            logits, next_state = self._step_fn(next_id, state)
            return logits.detach(), next_state


def _load_model_config(
    weights_file: Path, config_path: Path | None, *, is_mixer: bool
) -> Phase1ModelConfig | Phase2ModelConfig:
    candidate = config_path
    if candidate is None:
        sibling = weights_file.with_name("config.json")
        if sibling.exists():
            candidate = sibling
    if candidate is None:
        return Phase2ModelConfig() if is_mixer else Phase1ModelConfig()
    if not candidate.exists():
        raise FileNotFoundError(f"Model config file not found: {candidate}")

    payload = json.loads(candidate.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "model" in payload:
        if is_mixer:
            return Phase2TrainConfig.model_validate(payload).model
        return TrainConfig.model_validate(payload).model
    if is_mixer:
        return Phase2ModelConfig.model_validate(payload)
    return Phase1ModelConfig.model_validate(payload)


def load_generation_model(
    checkpoint: str | Path,
    *,
    config_path: str | Path | None = None,
    device: str | torch.device | None = None,
    dtype: str = "auto",
    compile_model: bool = False,
) -> tuple[IncrementalByteModel, DeviceSpec]:
    """Load a MNEMOS checkpoint (`MnemosMixerLM`, `ByteMLP`, or `ByteBigram`)."""
    spec = probe_device(device)
    configure_backend(spec)
    target_dtype = resolve_dtype(dtype, spec)

    ckpt_path = Path(checkpoint)
    if ckpt_path.is_dir():
        weights_file = ckpt_path / "weights.safetensors"
        if not weights_file.exists():
            bigram_file = ckpt_path / "bigram.safetensors"
            if bigram_file.exists():
                weights_file = bigram_file
            else:
                raise FileNotFoundError(
                    f"No 'weights.safetensors' or 'bigram.safetensors' found in {ckpt_path}."
                )
    elif ckpt_path.is_file():
        weights_file = ckpt_path
    else:
        raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")

    with safe_open(str(weights_file), framework="pt", device="cpu") as fh:
        tensor_keys = set(fh.keys())

    if tensor_keys == {"counts"}:
        bigram = ByteBigram.load(weights_file)
        return ByteBigramAdapter(bigram, device=spec.device), spec

    is_mixer = any(k.startswith("blocks.") for k in tensor_keys)
    cfg_path = Path(config_path) if config_path is not None else None
    model_cfg = _load_model_config(weights_file, cfg_path, is_mixer=is_mixer)
    state_dict = load_safetensors_to_device(weights_file, spec.device)

    if is_mixer:
        assert isinstance(model_cfg, Phase2ModelConfig)
        mixer_model = MnemosMixerLM(model_cfg)
        mixer_model.load_state_dict(state_dict, strict=True)
        return (
            MixerLMAdapter(
                mixer_model,
                spec=spec,
                dtype=target_dtype,
                compile_model=compile_model,
            ),
            spec,
        )

    assert isinstance(model_cfg, Phase1ModelConfig)
    mlp_model = ByteMLP(model_cfg)
    mlp_model.load_state_dict(state_dict, strict=True)
    return ByteMLPAdapter(mlp_model, spec=spec, dtype=target_dtype, compile_model=compile_model), spec
