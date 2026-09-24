# Memory budget

The cap is about 45 GB resident for the full server stack. Measure with every model loaded and update this file whenever a model is added or swapped.

| Component | Model | Resident | Measured |
|---|---|---|---|
| Brain (`mlx_vlm.server`) | gemma-4-26B-A4B-it-heretic-4bit | 15.5 GB RSS, including the in-memory prefix cache (about 0.6 GB after the persona check) | 2026-09-24 |
| Brain, dense alternative (not in use) | gemma-4-31B-it-qat-uncensored-heretic-mlx-vlm-4Bit + MTP drafter | ~19 GB of weights (18.4 + 0.3) | 2026-09-24 |
| **Total so far** | | **~15.5 GB** | |

Notes:
- The prefix cache's SSD tier is `data/kv-cache/`, capped at 4 GB by `brain.prefix_cache_disk_gb`. It holds conversation KV state, so it's private and gets wiped along with `data/`.
- The GPU wired limit is the macOS default (`iogpu.wired_limit_mb = 0`). MLX reports a 51.8 GB maximum recommended working set.
