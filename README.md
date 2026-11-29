# MNEMOS

MNEMOS is a tokenizer-free 3-level (`byte` / `chunk` / `thought`) hybrid recurrent-depth language model combining neuromodulated delta-rule fast weights, episodic memory, and wake-sleep consolidation for Latin-script UTF-8 text (English, French, German, code, and math). It is built on Python 3.12+, PyTorch 2.15, `torch.compile`, and TorchTPU without custom CUDA or C++ extensions.

The repository currently ships the Phase 0 engine primitives (`ops`, `nn`, `optim`, `io`, `device`, `runtime`) and the Phase 1 byte-level data, training, evaluation, and telemetry stack (`ByteBigram`, 1.2M-parameter `ByteMLP`, sharding, dataset downloader, and live Matplotlib monitor).

---

## Setup

Install dependencies with [`uv`](https://docs.astral.sh/uv/) using one of the mutually exclusive accelerator extras (`cpu`, `cuda`, or `tpu`):

```bash
# CPU
uv sync --extra cpu --extra data --extra viz --group dev

# NVIDIA CUDA GPU
uv sync --extra cuda --extra data --extra viz --group dev

# TorchTPU
uv sync --extra tpu --extra data --extra viz --group dev
```

Notes:
- Running `uv sync` registers all seven console scripts (`mnemos-download`, `mnemos-shard`, `mnemos-train`, `mnemos-eval`, `mnemos-generate`, `mnemos-monitor`, `mnemos-gate`) in `.venv/bin/`.
- When `.venv` inherits system packages (e.g., Arch/CachyOS system PyTorch linked against `/opt/intel/oneapi/mkl`), invoke commands via `.venv/bin/<tool>` or `.venv/bin/python -m mnemos.cli.<module>`.

---

## Project Layout

```text
mnemos/
├── configs/
│   └── phase0.json            # Engine configuration placeholder
├── datasets/                  # Gitignored; default target root for mnemos-download
├── src/mnemos/
│   ├── cli/                   # argparse entry points (download, shard, train, eval, generate, monitor, gate)
│   ├── data/                  # Dataset downloader, streaming Parquet reader, byte sharding, memmap loader
│   ├── infer/                 # Incremental byte-level UTF-8 decoder, samplers, checkpoint loader
│   ├── io/                    # Atomic safetensors checkpoints and deterministic pruning
│   ├── models/                # ByteBigram and ByteMLP baselines
│   ├── nn/                    # ByteEmbedding, UTF-8 role LUT, Linear
│   ├── ops/                   # Chunkwise/recurrent delta rule, RMSNorm, ByteLoss, QuoteAutomaton
│   ├── optim/                 # Unified Muon + AdamW optimizer and WSD schedule
│   ├── train/                 # Training loop, canonical BPB eval, JSONL logger, live GUI monitor
│   ├── config.py              # Pydantic schemas and enums (SpecialByte, UTF8Role, SourceTag, ModeFlag)
│   ├── device.py              # Backend probing, RNG state, autocast, torch.compile dispatch
│   └── runtime.py             # ResourceScope, SIGINT/SIGTERM handling, accelerator memory cleanup
├── tests/                     # pytest unit, gradcheck, determinism, GUI, and downloader suites
├── pyproject.toml             # Package metadata, scripts, ruff/basedpyright/pytest config
└── LICENSE.md
```

---

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `MNEMOS_DEVICE` | Default accelerator override (`cpu`, `cuda`, `tpu`) when `--device` is omitted or `auto`. |
| `MNEMOS_PROJECT_ROOT` | Override `$project_root` discovery for `mnemos-download` output under `datasets/`. |
| `HF_TOKEN` | Hugging Face access token for gated or private dataset repositories. |
| `KAGGLE_API_TOKEN` | Kaggle Bearer token (takes precedence over username/key). |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | Kaggle Basic Auth credentials; falls back to `$KAGGLE_CONFIG_DIR/kaggle.json` or `~/.kaggle/kaggle.json`. |
| `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` | Persistent TorchTPU compilation cache path (defaults to `/tmp/mnemos_tpu_cache`). |
| `MPLBACKEND` | Matplotlib backend override (set `agg` for headless rendering). |

---

## Running Components

Every CLI tool can be invoked either as a registered console script (`mnemos-<name>`) or directly as a Python module (`python -m mnemos.cli.<name>`).

### 1. Dataset Downloader

Downloads from Hugging Face, Kaggle, or direct HTTP(S) URLs into `$project_root/datasets/<dataset_dir>/` with atomic staging, zip-slip/tar-slip protection, `SIGINT`/`SIGTERM` cleanup, and a SHA-256 `manifest.json`.

```bash
# Equivalent entry points: mnemos-download ...  OR  python -m mnemos.cli.download ...

# Hugging Face: full snapshot or subset/split Parquet export
mnemos-download hf Salesforce/wikitext --subset wikitext-103-raw-v1 --split train
mnemos-download hf owner/dataset --revision main --allow-pattern "*.parquet"

# Kaggle: dataset slug or competition archive/file
mnemos-download kaggle owner/dataset
mnemos-download kaggle titanic --competition --file train.csv --no-extract

# Direct HTTP/HTTPS URL: streamed with retries, redirect resolution, and optional resume
mnemos-download url https://example.org/corpus.tar.gz --resume --overwrite
```

Shared flags across all subcommands: `--name`, `--out-dir` (default: `$project_root/datasets`), `--max-bytes` (default: unlimited), `--max-files` (default: unlimited), `--overwrite`, `--quiet`. Flags on `kaggle` and `url`: `--extract` / `--no-extract` (default: extract), `--retries` (default: unlimited), `--timeout` (default: unlimited).

### 2. Byte Sharding

Converts `.txt`, `.jsonl`, `.jsonl.zst`, or streaming `.parquet` inputs (single files or directories) into NFC-normalized, globally deduplicated uint8 `.bin` + `.idx` shards and `manifest.jsonl`:

```bash
# Equivalent: python -m mnemos.cli.shard ...
mnemos-shard \
  --input datasets/hf__Salesforce__wikitext__wikitext-103-raw-v1__train \
  --output-dir datasets/p1 \
  --bucket english \
  --license cc_by_sa \
  --max-shard-bytes 67108864 \
  --val-frac 0.02 \
  --test-frac 0.02
```

Other flags: `--source`, `--date`, `--text-column` (auto-detects `text`/`content`/`code`/`document`/`body` on Parquet), `--parquet-batch-size` (default: `4096`), `--max-shard-bytes` (default: unlimited single shard per split), `--min-doc-bytes` (default: `1`), `--max-docs`, `--max-bytes`, `--max-files` (all default: unlimited).

### 3. Training

Fits/reuses `ByteBigram`, trains `ByteMLP`, evaluates the Phase 1 BPB gate, writes `metrics.jsonl`, `training_curve.png`, `gate_report.json`, and atomic checkpoints:

```bash
# Auto-detect accelerator (tpu -> cuda -> cpu)
mnemos-train --shard-dir datasets/p1 --output-dir runs/p1

# Explicit device, torch.compile (+ CUDA Graph capture on CUDA), and detached live plot window
mnemos-train --shard-dir datasets/p1 --output-dir runs/p1 --device cuda --compile --live-plot
mnemos-train --shard-dir datasets/p1 --output-dir runs/p1 --device tpu --compile

# Load TrainConfig JSON or resume from checkpoint
mnemos-train --shard-dir datasets/p1 --output-dir runs/p1 --config configs/train.json
mnemos-train --shard-dir datasets/p1 --output-dir runs/p1 --resume runs/p1/checkpoints/step_0005000
```

Defaults: `--total-bytes`, `--epochs`, `--max-steps`, `--keep-last-checkpoints`, and `--max-points` all default to unlimited (`None`); `--batch-size` auto-selects `4096` on CUDA/TPU and `256` on CPU; `--window-chunk-len` auto-selects `64` contiguous bytes unfolded on-device on CUDA/TPU (when `--batch-size >= 256` and divisible by 64) and `1` on CPU; `--context-len` defaults to `8`.

Other flags: `--run-name`, `--total-bytes`, `--epochs`, `--max-steps`, `--context-len`, `--batch-size`, `--window-chunk-len`, `--lr`, `--seed`, `--deterministic`, `--log-every`, `--eval-every`, `--ckpt-every`, `--keep-last-checkpoints`, `--val-split`, `--val-max-bytes`, `--max-points`, `--no-png` (equivalent module: `python -m mnemos.cli.train`).

### 4. Live Plot GUI / Telemetry

- **Attached to training**: pass `--live-plot` to `mnemos-train` (spawns a decoupled child process tailing `metrics.jsonl` so plotting never stalls training).
- **Standalone watcher**:

```bash
# Interactive 2x2 dashboard tailing a live or completed run
mnemos-monitor --log runs/p1/metrics.jsonl --total-bytes 50000000

# Headless one-shot PNG export
mnemos-monitor --log runs/p1/metrics.jsonl --once --no-gui --save-png runs/p1/summary.png
```

Other flags: `--run-name`, `--total-steps`, `--poll-interval`, `--max-points` (default: unlimited) (equivalent module: `python -m mnemos.cli.monitor`).
Interactive keyboard shortcuts: `Space` (pause/resume live-tail), `E` (toggle raw traces), `L` (toggle log Y-scale), `R` (reset zoom).

### 5. Evaluation

Computes exact held-out bits-per-byte (BPB) across unigram, `ByteBigram`, and `ByteMLP` (automatically reading sibling `config.json` next to `--mlp-weights` when `--mlp-config` is omitted):

```bash
# Full Phase 1 gate evaluation
mnemos-eval \
  --shard-dir datasets/p1 \
  --split val \
  --bigram runs/p1/bigram.safetensors \
  --mlp-weights runs/p1/checkpoints/final/weights.safetensors \
  --device auto \
  --autocast \
  --out runs/p1/eval_val.json
```

Other flags: `--mlp-config`, `--batch-size`, `--max-bytes` (equivalent module: `python -m mnemos.cli.eval`).

### 6. Text Generation

Streams tokenizer-free UTF-8 completions incrementally from a trained checkpoint directory, `.safetensors` weights, or `bigram.safetensors`:

```bash
# Single prompt (stdout streaming with multi-byte UTF-8 boundary safety)
mnemos-generate \
  --checkpoint runs/p1/checkpoints/final \
  --prompt "The " \
  --max-bytes 128 \
  --temperature 0.8 \
  --top-p 0.95 \
  --device auto

# Piped stdin, greedy decoding, and interactive REPL (/reset, /quit)
printf "Café " | mnemos-generate --checkpoint runs/p1/checkpoints/final --temperature 0 --echo-prompt
mnemos-generate --checkpoint runs/p1/checkpoints/final --repl --stop $'\n\n'
```

Other flags: `--config`, `--prompt-file`, `--max-bytes` (default: unlimited until `--stop`, `EOS`, or Ctrl+C), `--top-k`, `--min-p`, `--repetition-penalty`, `--seed`, `--dtype` (`auto|bf16|fp16|fp32`), `--compile`, `--echo-prompt` (equivalent module: `python -m mnemos.cli.generate`).

### 7. Verification Gate & Tests

```bash
# Phase 0 engine & hallucination-masking gate
mnemos-gate
mnemos-gate -m "eng or halu" --device cpu

# Full pytest suite
.venv/bin/pytest -v

# Targeted marker & module suites
.venv/bin/pytest -v -m eng
.venv/bin/pytest -v -m halu
.venv/bin/pytest -v -m bpb
MPLBACKEND=agg .venv/bin/pytest -v -m viz
.venv/bin/pytest -v tests/test_download.py
.venv/bin/pytest -v tests/test_hardening.py

# Lint & type checks
.venv/bin/ruff check src tests
.venv/bin/basedpyright
```

Equivalent gate module: `python -m mnemos.cli.gate`.
