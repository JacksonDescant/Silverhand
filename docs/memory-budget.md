# Memory budget

The cap is about 45 GB resident for the full server stack. Measure with every model loaded and update this file whenever a model is added or swapped.

| Component | Model | Resident | Measured |
|---|---|---|---|
| Brain, **fast** profile (`mlx_vlm.server`) | gemma-4-26B-A4B-it-heretic-4bit | 15.5–15.8 GB RSS, including the in-memory prefix cache | 2026-10-16 |
| Brain, **dense** profile | gemma-4-31B-it-qat-uncensored-heretic-mlx-vlm-4Bit + MTP drafter | 19.4 GB RSS | 2026-09-24 |
| Voice process: her voice | MiniCPM-o-4_5-mlx-8bit + StepAudio2 token2wav + S3 tokenizer | 11.1 GB active; 12.7 GB peak while speaking | 2026-10-17 |
| Voice process: hearing | parakeet-tdt-0.6b-v2 (parakeet-mlx) | +1.2 GB active | 2026-10-17 |
| Voice process: MLX buffer cache | capped by `senses.mlx_cache_gb` | 2 GB (uncapped it reached 50 GB in one session) | 2026-10-17 |
| Voice process: tone of voice (CPU) | w2v2-L-robust-12 ONNX (audeering) | ~1 GB RSS | 2026-10-16 |
| (alternative) MiniCPM-o 4-bit | MiniCPM-o-4_5-mlx-4bit | ~9.4 GB peak (MLX) | 2026-10-16 |
| Headset transport (`make livekit`) | livekit-server 1.13.10 (native, Homebrew) | 64 MB RSS | 2026-10-16 |
| Voice process: her lips (CPU) | wav2vec2-ljspeech-gruut ONNX (onnxruntime) | ~1.0 GB RSS (fp32; int8 would be ~0.25 GB) | 2026-10-22 |
| (experiment, not running) generated gestures | StreamTalk all-speaker + WavLM-Large, PyTorch on MPS (`make gesture-spike`) | 3.8 GB held on the GPU while generating; 5.8 GB peak RSS at start-up (loading its pose index). On the CPU: 7.5 GB peak | 2026-10-22 |
| **Total, fast brain** | | **~29 GB** | 2026-10-16 |
| **Total, dense brain** | | **~33 GB** | estimate |

Notes:
- RSS under-reports MLX's Metal buffers. For in-process models, read `mx.get_active_memory()` on the MLX thread.
- The prefix cache's SSD tier is `data/kv-cache/`, capped at 4 GB by `brain.prefix_cache_disk_gb`. It holds conversation KV state, so it's private and gets wiped along with `data/`.
- The GPU wired limit is the macOS default (`iogpu.wired_limit_mb = 0`). MLX reports a 51.8 GB maximum recommended working set.
