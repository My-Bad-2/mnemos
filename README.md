# MNEMOS

MNEMOS is a tokenizer-free 3-level (`byte` / `chunk` / `thought`) hybrid recurrent-depth language model combining neuromodulated delta-rule fast weights, episodic memory, and wake-sleep consolidation for Latin-script UTF-8 text (English, French, German, code, and math). It runs natively on Python 3.12+, PyTorch 2.15, CUDA, `torch.compile`, and direct Triton kernels (registered via `torch.library.custom_op` with zero non-CUDA or CPU fallbacks).

The repository ships:
- **Phase 0**: Engine primitives (`ops`, `kernels`, `nn`, `optim`, `io`, `device`, `runtime`) and provenance-gated loss masking.
- **Phase 1**: Byte baselines (`ByteBigram`, 1.2M `ByteMLP`), Hugging Face / Kaggle / HTTP downloader, streaming Parquet/text byte sharder, live Matplotlib telemetry monitor, and autoregressive UTF-8 streaming generator.
- **Phase 2**: 23.1M-parameter 8-layer `MnemosMixerLM` (`FastWeightMixer` with Gated DeltaNet scalar decay/erase + `FastWeightBlock` + `SwiGLU`), pinned async `PackedSequenceLoader`, Muon + fused AdamW dual optimizer, direct Triton + `fla-core[cuda]` kernels, and long-horizon memory / provenance probes.

---

## Setup

Install dependencies with [`uv`](https://docs.astral.sh/uv/) for CUDA + Triton:

```bash
uv sync --extra cuda --extra data --extra viz --group dev
```

Notes:
- Running `uv sync` registers all nine console scripts (`mnemos-download`, `mnemos-shard`, `mnemos-train`, `mnemos-eval`, `mnemos-train-p2`, `mnemos-eval-p2`, `mnemos-generate`, `mnemos-monitor`, `mnemos-gate`) in `.venv/bin/`.
- When `.venv` inherits system packages (e.g., Arch/CachyOS system PyTorch), invoke commands via `.venv/bin/<tool>` or `.venv/bin/python -m mnemos.cli.<module>`.
- CUDA is required at runtime; any non-CUDA device selection or missing CUDA runtime fails fast.

### Google Colab

For hosted GPUs (`T4`, `L4`, `A100`, `H100`), open [`notebooks/mnemos_colab.ipynb`](notebooks/mnemos_colab.ipynb). It installs `-e .[data,viz]` and `fla-core` (`--no-deps`) without overwriting Colab's CUDA PyTorch wheel, reads byte shards from local `/content` SSD during training, persists shard backups and auto-resuming checkpoints to Google Drive (`/content/drive/MyDrive/mnemos`), and runs headlessly (`MPLBACKEND=agg`) with `SIGINT`/`try...finally` Drive sync cleanup.

---

## Project Layout

```text
mnemos/
├── configs/
│   ├── phase0.json            # Default Phase 0 EngineConfig
│   ├── phase1.json            # Default Phase 1 TrainConfig
│   └── phase2.json            # Reference Phase 2 (23.1M MnemosMixerLM) TrainConfig
├── datasets/                  # Gitignored; default target root for mnemos-download
├── notebooks/
│   └── mnemos_colab.ipynb     # Google Colab GPU workflow (Drive checkpoints + shard backup)
├── src/mnemos/
│   ├── cli/                   # argparse entry points (download, shard, train, eval, train_p2, eval_p2, generate, monitor, gate)
│   ├── config/                # Pydantic schemas and enums (constants, engine, phase1, phase2)
│   ├── data/                  # Downloader, streaming Parquet reader, byte sharding, memmap + pinned sequence loaders
│   ├── infer/                 # Sampling, model state adapters, and incremental UTF-8 streaming generator
│   ├── io/                    # Atomic safetensors checkpoints and deterministic pruning
│   ├── kernels/               # Autotuned Triton custom_ops (conv+gates, add+RMSNorm, head gate, SwiGLU, delta step, ngram hash, CE+Z-loss, FLA wrapper)
│   ├── models/                # ByteBigram, ByteMLP (Phase 1), MnemosMixerLM (Phase 2)
│   ├── nn/                    # ByteEmbedding, hashed n-gram LUT, FastWeightMixer, FastWeightBlock, SwiGLU, Linear
│   ├── ops/                   # Chunked delta rule, SDPA, RMSNorm, ByteLoss, QuoteAutomaton
│   ├── optim/                 # Unified Muon + fused CUDA AdamW optimizer and WSD schedule
│   ├── runtime/               # ResourceScope signal/memory teardown, cgroup quota limits, NCCL DDP context
│   ├── train/                 # Phase 1 & Phase 2 loops, AMP GradScaler, canonical BPB eval, memory & provenance probes
│   ├── viz/                   # Decoupled JSONL telemetry logger and live Matplotlib/Qt dashboard
│   └── device.py              # CUDA capability probing (bf16/fp16/TF32/SDPA), RNG state, autocast, static torch.compile
├── tests/                     # pytest unit, gradcheck, determinism, GUI, Phase 1/2, kernel parity, and downloader suites
├── pyproject.toml             # Package metadata, scripts, ruff/basedpyright/pytest config
└── LICENSE.md
```

---

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `MNEMOS_DEVICE` | Default CUDA device override (e.g. `cuda`, `cuda:0`) when `--device` is omitted or `auto`. |
| `MNEMOS_PROJECT_ROOT` | Override `$project_root` discovery for `mnemos-download` output under `datasets/`. |
| `RANK`, `WORLD_SIZE`, `LOCAL_RANK` | Standard PyTorch DDP env vars for single- or multi-GPU distributed training (`torchrun`). |
| `HF_TOKEN` | Hugging Face access token for gated or private dataset repositories. |
| `KAGGLE_API_TOKEN` | Kaggle Bearer token (takes precedence over username/key). |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | Kaggle Basic Auth credentials; falls back to `$KAGGLE_CONFIG_DIR/kaggle.json` or `~/.kaggle/kaggle.json`. |
| `MPLBACKEND` | Matplotlib backend override (set `agg` for headless rendering). |

---

## Running Components

Every CLI tool can be invoked either as a registered console script (`mnemos-<name>`) or directly as a Python module (`python -m mnemos.cli.<name>`). All operational limits (step count, byte budget, epoch budget, shard/row/file counts, generation length, checkpoint retention, monitor history points, and download retries/timeouts) default to **unlimited (`None`)** unless bounded explicitly via CLI/config flags.

### 1. Dataset Downloader

Downloads from Hugging Face, Kaggle, or direct HTTP(S) URLs into `$project_root/datasets/<dataset_dir>/` with atomic staging, zip-slip/tar-slip protection, `SIGINT`/`SIGTERM` cleanup, and a SHA-256 `manifest.json`.

```bash
# Hugging Face: full snapshot or subset/split Parquet export
mnemos-download hf Salesforce/wikitext --subset wikitext-103-raw-v1 --split train
mnemos-download hf owner/dataset --revision main --allow-pattern "*.parquet"

# Kaggle: dataset slug or competition archive/file
mnemos-download kaggle owner/dataset
mnemos-download kaggle titanic --competition --file train.csv --no-extract

# Direct HTTP/HTTPS URL: streamed with retries, redirect resolution, and optional resume
mnemos-download url https://example.org/corpus.tar.gz --resume --overwrite
```

Shared flags: `--name`, `--out-dir`, `--max-bytes`, `--max-files`, `--overwrite`, `--quiet`, plus `--extract`/`--no-extract`, `--retries`, `--timeout` on `kaggle` and `url`.

### 2. Byte Sharding

Converts `.txt`, `.jsonl`, `.jsonl.zst`, or streaming `.parquet` inputs into NFC-normalized, globally deduplicated uint8 `.bin` + `.idx` shards and `manifest.jsonl`:

```bash
mnemos-shard \
  --input datasets/hf__Salesforce__wikitext__wikitext-103-raw-v1__train \
  --output-dir datasets/p1 \
  --bucket english \
  --license cc_by_sa \
  --max-shard-bytes 67108864 \
  --val-frac 0.02 \
  --test-frac 0.02
```

Other flags: `--source`, `--date`, `--text-column`, `--parquet-batch-size` (default: `4096`), `--min-doc-bytes` (default: `1`), `--max-docs`, `--max-bytes`, `--max-files` (all default: unlimited).

### 3. Training & Evaluation

#### Phase 1 (`ByteBigram` + `ByteMLP`)

```bash
mnemos-train --shard-dir datasets/p1 --output-dir runs/p1 --device cuda --compile --live-plot
mnemos-eval --shard-dir datasets/p1 --split val --bigram runs/p1/bigram.safetensors --mlp-weights runs/p1/checkpoints/final/weights.safetensors --device auto --autocast
```

#### Phase 2 (`MnemosMixerLM` 23.1M)

```bash
# Unlimited by default; bound via --config configs/phase2.json, --total-bytes, --epochs, or --max-steps
mnemos-train-p2 --shard-dir datasets/minipile-out --output-dir runs/p2 --device cuda --batch-size 8 --grad-accum 8 --compile --live-plot
# Optional activation checkpointing for tight-VRAM GPUs: add --grad-checkpoint
mnemos-eval-p2 --shard-dir datasets/minipile-out --checkpoint runs/p2/checkpoints/final --split val --device auto --autocast
```

### 4. Live Plot GUI / Telemetry

```bash
mnemos-monitor --log runs/p2/metrics.jsonl
mnemos-monitor --log runs/p2/metrics.jsonl --once --no-gui --save-png runs/p2/summary.png
```

Interactive keyboard shortcuts: `Space` (pause/resume live-tail), `E` (toggle raw traces), `L` (toggle log Y-scale), `R` (reset zoom).

### 5. Text Generation

Streams tokenizer-free UTF-8 completions incrementally from Phase 1 or Phase 2 checkpoint directories, `.safetensors` weights, or `bigram.safetensors`:

```bash
mnemos-generate --checkpoint runs/p2/checkpoints/final --prompt "The " --max-bytes 128 --temperature 0.8 --top-p 0.95 --device auto
printf "Café " | mnemos-generate --checkpoint runs/p1/checkpoints/final --temperature 0 --echo-prompt
mnemos-generate --checkpoint runs/p2/checkpoints/final --repl --stop $'\n\n'
```

### 6. Verification Gate, Lint, Typecheck & Tests

```bash
mnemos-gate
.venv/bin/ruff check src tests
.venv/bin/basedpyright
.venv/bin/pytest -v
```
