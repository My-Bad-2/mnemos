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

import argparse
import signal
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.device import get_device
from mnemos.infer.generate import (
    ByteGenerator,
    GenerationConfig,
    GenerationSession,
    load_generation_model,
)
from mnemos.runtime import ResourceScope, SignalInterrupt

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemos-generate",
        description="Autoregressive byte-level UTF-8 text generation for MNEMOS checkpoints.",
        epilog=(
            "Examples:\n"
            "  mnemos-generate --checkpoint runs/p1/checkpoints/final --prompt \"The \" --max-bytes 128\n"
            "  mnemos-generate --checkpoint runs/p1/checkpoints/final --repl --temperature 0.7 --top-p 0.95\n"
            "  printf \"Café \" | mnemos-generate --checkpoint runs/p1/checkpoints/final --temperature 0"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Checkpoint directory or .safetensors weights file (ByteMLP / ByteBigram / MNEMOS).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional model/train config JSON overriding sibling config.json.",
    )
    parser.add_argument("--prompt", default=None, help="UTF-8 prompt text (or read piped stdin if omitted).")
    parser.add_argument("--prompt-file", type=Path, default=None, help="UTF-8 file containing initial prompt.")
    parser.add_argument(
        "--repl",
        action="store_true",
        help="Interactive multi-turn prompt mode (/reset clears state, /quit exits).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Optional max bytes to generate per turn (default: unlimited until --stop, EOS, or Ctrl+C).",
    )
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 = greedy).")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k logit cutoff (0 disables).")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus probability cutoff in (0, 1].")
    parser.add_argument("--min-p", type=float, default=0.0, help="Minimum probability floor in [0, 1].")
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Penalty factor > 0 applied to previously generated/prompt bytes (1.0 disables).",
    )
    parser.add_argument(
        "--stop",
        action="append",
        default=None,
        help="Stop sequence (UTF-8 string; repeatable).",
    )
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for deterministic sampling.")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, tpu, cpu.")
    parser.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Compute dtype (auto uses backend preferred precision).",
    )
    parser.add_argument("--compile", action="store_true", help="Compile incremental byte step.")
    parser.add_argument(
        "--echo-prompt",
        action="store_true",
        help="Print prompt text before streaming generated completion.",
    )
    return parser


def _stream_turn(
    generator: ByteGenerator,
    prompt_bytes: bytes,
    gen_cfg: GenerationConfig,
    scope: ResourceScope,
    *,
    echo_prompt: bool,
    session: GenerationSession | None = None,
) -> None:
    if echo_prompt and prompt_bytes:
        sys.stdout.write(prompt_bytes.decode("utf-8", errors="replace"))
        sys.stdout.flush()

    for chunk in generator.generate_stream(
        prompt_bytes,
        gen_cfg,
        stop_check=scope.stop_requested.is_set,
        session=session,
    ):
        sys.stdout.write(chunk)
        sys.stdout.flush()


def _read_repl_line(scope: ResourceScope, prompt_str: str) -> str | None:
    """Read a line in REPL mode with responsive Ctrl+C handling."""
    can_swap_sigint = threading.current_thread() is threading.main_thread()
    prev_handler = signal.getsignal(signal.SIGINT) if can_swap_sigint else None
    if can_swap_sigint:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return input(prompt_str)
    except EOFError:
        return None
    finally:
        if can_swap_sigint and not scope.stop_requested.is_set() and prev_handler is not None:
            signal.signal(signal.SIGINT, prev_handler)


def _resolve_batch_prompt(args: argparse.Namespace) -> bytes:
    if args.prompt is not None:
        return str(args.prompt).encode("utf-8")
    if args.prompt_file is not None:
        return Path(args.prompt_file).read_bytes()
    if not sys.stdin.isatty():
        return sys.stdin.read().encode("utf-8")
    return b""


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.prompt is not None and args.prompt_file is not None:
        parser.error("--prompt and --prompt-file are mutually exclusive.")
    if args.repl and args.prompt_file is not None:
        parser.error("--repl cannot be combined with --prompt-file.")

    stop_sequences = tuple(s.encode("utf-8") for s in (args.stop or ()))
    gen_cfg = GenerationConfig(
        max_bytes=args.max_bytes,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        stop_sequences=stop_sequences,
        seed=args.seed,
    )

    dev = get_device(None if args.device == "auto" else args.device)
    model = None
    generator = None
    session: GenerationSession | None = None

    try:
        with ResourceScope(device=dev, install_signals=True) as scope:
            try:
                model, _spec = load_generation_model(
                    args.checkpoint,
                    config_path=args.config,
                    device=dev,
                    dtype=args.dtype,
                    compile_model=args.compile,
                )
                generator = ByteGenerator(model)

                if not args.repl:
                    prompt_bytes = _resolve_batch_prompt(args)
                    _stream_turn(
                        generator,
                        prompt_bytes,
                        gen_cfg,
                        scope,
                        echo_prompt=args.echo_prompt,
                    )
                    scope.raise_if_stopped()
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    return 0

                session = GenerationSession()
                if args.prompt is not None:
                    _stream_turn(
                        generator,
                        str(args.prompt).encode("utf-8"),
                        gen_cfg,
                        scope,
                        echo_prompt=args.echo_prompt,
                        session=session,
                    )
                    if scope.stop_requested.is_set():
                        if scope.signal_received == int(signal.SIGTERM):
                            scope.raise_if_stopped()
                        sys.stdout.write("\n[interrupted]\n")
                        sys.stdout.flush()
                        scope.reset_signal_state()
                    else:
                        sys.stdout.write("\n")
                        sys.stdout.flush()

                while not scope.stop_requested.is_set():
                    try:
                        line = _read_repl_line(scope, "mnemos> ")
                    except KeyboardInterrupt:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        continue

                    if line is None:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        break

                    cmd = line.strip()
                    if cmd in {"/quit", "/exit"}:
                        break
                    if cmd == "/reset":
                        session = GenerationSession()
                        sys.stdout.write("[state reset]\n")
                        sys.stdout.flush()
                        continue

                    _stream_turn(
                        generator,
                        line.encode("utf-8"),
                        gen_cfg,
                        scope,
                        echo_prompt=args.echo_prompt,
                        session=session,
                    )
                    if scope.stop_requested.is_set():
                        if scope.signal_received == int(signal.SIGTERM):
                            scope.raise_if_stopped()
                        sys.stdout.write("\n[interrupted]\n")
                        sys.stdout.flush()
                        scope.reset_signal_state()
                    else:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
            finally:
                session = None
                generator = None
                model = None
    except SignalInterrupt as exc:
        print(f"\n[mnemos-generate] interrupted ({exc}); hardware resources released.", file=sys.stderr)
        return 128 + exc.signum
    except KeyboardInterrupt:
        print("\n[mnemos-generate] interrupted; hardware resources released.", file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
