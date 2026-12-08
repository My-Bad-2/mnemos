# MNEMOS v4

Byte-level hybrid sequence modeling engine built in **JAX + Pallas + Equinox + Optax**, targeting CUDA GPUs (Ada/Ampere Triton + Hopper Mosaic GPU + XLA/cuDNN fallback) and TPUs.

## Unified CLIs

- `mnemos-download`: Download datasets from Hugging Face Hub, Kaggle, or HTTP/HTTPS URLs into `datasets/`.
- `mnemos-shard`: Build `np.memmap`-backed `.bin`/`.idx` streaming byte shards with automatic split detection.
- `mnemos-train`: Unified training CLI across phases (`p0-smoke`, `p1`, `p2`, `p3`) and `--benchmark-steps N`.
- `mnemos-eval`: Evaluate `train`/`val`/`test` BPB and Phase 2/3 probes (`STATE` parity, `CHAR`, sample word validity).
- `mnemos-monitor`: Render live or headless (`--once --headless`) PNG curves from `metrics.jsonl`.
- `mnemos-generate`: Stateful `O(1)` streaming UTF-8 byte generation CLI.
- `mnemos-gate`: Phase 0 verification harness.

## Google Colab Training

Use [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb) to run the full download, shard, train, evaluate, and generate pipeline on Colab GPU or TPU runtimes without Drive FUSE stalls or lost progress on disconnects:

1. **Local SSD Hot / Drive Cold Shards**: Canonical shards are backed up under Google Drive (`/content/drive/MyDrive/mnemos/data/<dataset>`), while active `np.memmap` reads run exclusively on Colab's fast local SSD (`/content/data/<dataset>`).
2. **Non-Blocking Async Checkpoint Sync**: `mnemos-train` writes checkpoints and `metrics.jsonl` to `/content/runs/<run_name>` on local SSD. A background daemon thread periodically mirrors logs, `config.json`, plots, and only atomic-committed checkpoints (`weights.safetensors` + `state.msgpack` + `meta.json`, excluding `*.tmp`) to Google Drive every `SYNC_INTERVAL_SEC` seconds, plus a guaranteed flush in a `finally:` block.
3. **Automatic Resume Across Sessions**: Before training starts, the notebook restores existing run history from Drive to local SSD, detects the newest valid checkpoint, and passes `--resume <latest_ckpt>` automatically.
