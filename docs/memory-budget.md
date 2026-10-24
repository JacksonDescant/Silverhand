# Memory budget

The cap is about 45 GB resident for the full server stack. Measure with every model loaded and update this file whenever a model is added or swapped.

| Component | Model | Resident | Measured |
|---|---|---|---|
| Voice process, `omni.model: qwen` (default) | Qwen3-Omni-30B-A3B-Instruct-4bit (thinker + talker + code2wav), code predictor at 8 bits | 23.1–23.2 GB peak (MLX) while speaking, persona cache included | 2026-10-23 |
| Voice process, `omni.model: minicpm` | MiniCPM-o-4_5-mlx-8bit + StepAudio2 token2wav + S3 tokenizer | 14.1–15.6 GB peak (MLX) while speaking | 2026-10-23 |
| Voice process: transcript | parakeet-tdt-0.6b-v2 (parakeet-mlx) | +1.2 GB active | 2026-10-17 |
| Voice process: MLX buffer cache | capped by `senses.mlx_cache_gb` | 2 GB (uncapped it reached 50 GB in one session) | 2026-10-17 |
| Headset transport (`make livekit`) | livekit-server 1.13.10 (native, Homebrew) | 64 MB RSS | 2026-10-16 |
| Voice process: her lips (CPU) | wav2vec2-ljspeech-gruut ONNX (onnxruntime) | ~1.0 GB RSS (fp32; int8 would be ~0.25 GB) | 2026-10-22 |
| (experiment, not running) generated gestures | StreamTalk all-speaker + WavLM-Large, PyTorch on MPS (`make gesture-spike`) | 3.8 GB held on the GPU while generating; 5.8 GB peak RSS at start-up (loading its pose index). On the CPU: 7.5 GB peak | 2026-10-22 |
| **Total, qwen** | | **~25 GB** (one process, plus LiveKit) | 2026-10-23 |
| **Total, minicpm** | | **~17 GB** | 2026-10-23 |

Until 2026-10-23 a separate Gemma 4 brain server ran beside the voice process (15.5 GB fast, 19.4 GB dense; ~29-33 GB
in all), with a tone-of-voice model (~1 GB). Both were removed (decisions row 33).

Notes:
- RSS under-reports MLX's Metal buffers. For in-process models, read `mx.get_active_memory()` on the MLX thread.
- The persona's prefix cache lives in memory only (`server/voice/omni.py` PrefixKV), a few hundred MB.
- The GPU wired limit is the macOS default (`iogpu.wired_limit_mb = 0`). MLX reports a 51.8 GB maximum recommended working set.
