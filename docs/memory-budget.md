# Memory budget

The cap is about 45 GB resident for the full server stack. Measure with every model loaded and update this file whenever a model is added or swapped.

| Component | Model | Resident | Measured |
|---|---|---|---|
| Brain, **fast** profile (`mlx_vlm.server`) | gemma-4-26B-A4B-it-heretic-4bit | 15.5–15.8 GB RSS, including the in-memory prefix cache | 2026-09-24 |
| Brain, **dense** profile | gemma-4-31B-it-qat-uncensored-heretic-mlx-vlm-4Bit + MTP drafter | 19.4 GB RSS | 2026-09-24 |
| Voice process: STT | parakeet-tdt-0.6b-v3 | 1.2 GB (MLX active) | 2026-09-24 |
| Voice process: TTS | Qwen3-TTS-12Hz-1.7B-Base-bf16 | 4.3 GB (MLX active) | 2026-09-24 |
| **Total, fast brain** | | **~21 GB** | |
| **Total, dense brain** | | **~25 GB** | |

Notes:
- RSS under-reports MLX's Metal buffers. For in-process models, read `mx.get_active_memory()` on the MLX thread.
- The prefix cache's SSD tier is `data/kv-cache/`, capped at 4 GB by `brain.prefix_cache_disk_gb`. It holds conversation KV state, so it's private and gets wiped along with `data/`.
- The GPU wired limit is the macOS default (`iogpu.wired_limit_mb = 0`). MLX reports a 51.8 GB maximum recommended working set.
