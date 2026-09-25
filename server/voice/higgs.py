"""Higgs TTS 3 (bosonai/higgs-tts-3-4b) on mlx-audio, streamed.

The user picked Higgs in a blind listen (2026-09-24) because it "speaks, not just reads". mlx-audio 0.5.5
generates the whole utterance and then decodes it in one go. At ~0.8x real time that leaves a gap mid-reply,
so this module streams:
- It runs the same sampling loop (using mlx-audio's model internals).
- As codes arrive, it decodes them in rolling windows: some frames of left context for continuity, a few frames
  held back as lookahead because the decoder's convolutions look ahead too, and a short crossfade at every join.

The codec runs at 25 frames/s, 960 samples per frame at 24 kHz. Everything here must run on the MLX thread.

Pinned to mlx-audio 0.5.5 internals (see uv.lock). Re-check after upgrading:
- _normalize_references, _build_prompt_embeddings, _audio_logits, _embed_audio_codes
- the step/HiggsSamplerState sampling helpers
"""

from collections.abc import Iterator
from pathlib import Path

import mlx.core as mx
import numpy as np

SAMPLES_PER_FRAME = 960


def _load_codec_without_torch() -> None:
    """mlx-audio 0.5.5 reads Higgs's bf16 codec tensors through PyTorch, because safetensors' numpy path can't
    hold bf16. mx.load reads bf16 safetensors natively, so this answers the loader's PyTorch fallback with MLX
    arrays, and torch never has to be installed."""
    import safetensors

    if getattr(safetensors.safe_open, "_silverhand_shim", False):
        return
    real_safe_open = safetensors.safe_open

    class Tensor:  # the torch methods the loader calls: .float().cpu().numpy()
        def __init__(self, array):
            self._array = array

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.array(self._array.astype(mx.float32))

    class MLXFile:
        def __init__(self, path):
            self._arrays = mx.load(str(path))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def keys(self):
            return self._arrays.keys()

        def get_tensor(self, key):
            return Tensor(self._arrays[key])

    def safe_open(path, framework="pt", **kwargs):
        return MLXFile(path) if framework == "pt" else real_safe_open(path, framework=framework, **kwargs)

    safe_open._silverhand_shim = True
    safetensors.safe_open = safe_open


def load_higgs(model_dir: Path):
    """Call on the MLX thread."""
    from mlx_audio.tts.utils import load_model

    _load_codec_without_torch()
    # mlx-audio 0.5.5 matches local folders by name and ignores its own alias for the renamed repo
    return load_model(model_dir, model_type="higgs_audio_v3")


class StreamingDecoder:
    """Turns delayed code rows into audio chunk by chunk, matching a one-shot decode.

    The decoder is purely convolutional (DAC-style), so a window decode matches a one-shot decode once it has
    enough context on both sides. Measured on a 10 s line (streamed vs one-shot SNR):
    - lookahead 3 frames: 28 dB
    - lookahead 8 frames: 60 dB, effectively identical, with 0.4 dB mel distance
    - lookahead 16 frames: 86–105 dB
    Left context beyond 16 frames made no difference. Each frame of lookahead delays the first audio by 40 ms.
    """

    def __init__(self, model, *, chunk_frames: int = 8, left_context: int = 16, lookahead: int = 8, crossfade: int = 480):
        self._model = model
        self._n = model.config.audio_num_codebooks
        self._chunk, self._left, self._ahead, self._xfade = chunk_frames, left_context, lookahead, crossfade
        self._emitted = 0  # raw frames whose audio has been emitted (apart from the held tail)
        self._tail: np.ndarray | None = None  # last `crossfade` samples, held back to blend with the next chunk
        self._started = False

    def push(self, rows: list[mx.array], done: bool) -> np.ndarray | None:
        from mlx_audio.tts.models.higgs_audio_v3.generation import reverse_delay_pattern

        available = len(rows) - self._n + 1
        ready = available if done else available - self._ahead
        if ready <= self._emitted or (not done and ready - self._emitted < self._chunk):
            return None
        # Decode everything available (the lookahead frames are right-hand context for the frames being emitted),
        # but emit only up to `ready`.
        raw = reverse_delay_pattern(mx.stack(rows[: available + self._n - 1], axis=0).astype(mx.int32))
        start = max(0, self._emitted - self._left)
        wav = np.array(self._model._codec.decode(raw[start:available]).astype(mx.float32)).reshape(-1)
        wav = wav[: (ready - start) * SAMPLES_PER_FRAME]
        offset = (self._emitted - start) * SAMPLES_PER_FRAME  # where the not-yet-emitted audio begins
        if self._tail is not None and offset >= len(self._tail):
            fresh = wav[offset - len(self._tail) :]
            ramp = np.linspace(0.0, 1.0, len(self._tail), dtype=np.float32)
            fresh[: len(self._tail)] = self._tail * (1 - ramp) + fresh[: len(self._tail)] * ramp
        else:
            fresh = wav[offset:]
        if not self._started:  # the 30 ms fade-in mlx-audio applies to a whole utterance
            n = min(len(fresh), 720)
            fresh[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
            self._started = True
        self._emitted = ready
        if done:
            n = min(len(fresh), 360)  # 15 ms fade-out
            fresh[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
            self._tail = None
            return fresh
        self._tail = fresh[-self._xfade :].copy()
        return fresh[: -self._xfade]


def stream_speech(model, text: str, *, ref_codes: mx.array, ref_text: str, temperature: float = 1.0,
                  top_p: float | None = None, top_k: int | None = None, rows_out: list | None = None,
                  **decoder_args) -> Iterator[np.ndarray]:
    """Yield float32 audio chunks (24 kHz) as they're generated. Mirrors mlx-audio's Higgs generate() loop.

    rows_out, if given, receives the generated code rows, so tests can compare against a one-shot decode.
    """
    from mlx_audio.lm.models.cache import make_prompt_cache
    from mlx_audio.tts.models.higgs_audio_v3.generation import HiggsSamplerState, step

    references = model._normalize_references(
        ref_audio=None, ref_text=ref_text, references=None, ref_audios=None, ref_texts=None,
        ref_audio_codes=ref_codes, ref_audio_codes_list=None,
    )
    prompt_embeds, _ = model._build_prompt_embeddings(text, references)
    cache = make_prompt_cache(model)
    hidden = model.backbone(mx.zeros((1, prompt_embeds.shape[1]), dtype=mx.int32), cache=cache, input_embeddings=prompt_embeds)
    last_hidden = hidden[:, -1, :]
    state = HiggsSamplerState(num_codebooks=model.config.audio_num_codebooks)
    decoder = StreamingDecoder(model, **decoder_args)
    rows: list[mx.array] = rows_out if rows_out is not None else []
    limit = model._resolve_generation_limit(max_new_tokens=None, max_new_frames=None, max_tokens=None)
    for _ in range(int(limit)):
        codes = step(model._audio_logits(last_hidden)[0], state, temperature=float(temperature), top_p=top_p,
                     top_k=top_k, boc_id=model.config.audio_boc_token_id, eoc_id=model.config.audio_eoc_token_id)
        rows.append(codes)
        done = state.generation_done
        if not done:
            hidden = model.backbone(mx.zeros((1, 1), dtype=mx.int32), cache=cache, input_embeddings=model._embed_audio_codes(codes)[None])
            last_hidden = hidden[:, -1, :]
        if (chunk := decoder.push(rows, done)) is not None and len(chunk):
            yield chunk
        if done:
            return
    if (chunk := decoder.push(rows, True)) is not None and len(chunk):  # hit the length limit
        yield chunk
