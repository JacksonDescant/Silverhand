"""Hearing them, as a Pipecat STT service.

Pipecat's SegmentedSTTService buffers audio between VAD start and stop, then hands over the whole utterance as
16 kHz mono PCM. Who transcribes it is `senses.hearing.engine`:
- parakeet (the default since 2026-10-17): Parakeet-TDT v2 on MLX, ~20 ms per utterance, English only.
- minicpm: MiniCPM-o (server/voice/minicpm.py), ~0.5 s. It can also listen for a laugh, sigh or cry
  (~0.3 s more, `senses.hearing.minicpm.listen_for_sounds`); sounds become inline cues ("(laughing) no way").
MiniCPM-o voices her either way. Meanwhile the CPU measures their tone of voice against their usual
(server/voice/tone.py); that becomes a note the brain drains each turn into the `their voice` field of its
context, only when something stood out.

When the transcriber isn't confident, the transcript gets UNCLEAR_MARKER in front. The brain processor strips the
marker and tells Gemma it may have misheard, so she can say "sorry, what?" instead of answering garbage. Both
engines score confidence the same way: the geometric mean of the transcript's token probabilities.
"""

import asyncio
from collections.abc import AsyncGenerator, Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
from loguru import logger
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from server.voice import minicpm, mlx_thread
from server.voice.tone import Reading, Tone

UNCLEAR_MARKER = "⁇ "  # DOUBLE QUESTION MARK, which never occurs in real transcripts

# Audio (float32, 16 kHz) -> (what they said, a sound they made or None). Called on the MLX thread.
Ears = Callable[[np.ndarray], tuple[minicpm.Heard, str | None]]


def minicpm_ears(model, processor, listen_for_sounds: bool) -> Ears:
    def hear(audio: np.ndarray) -> tuple[minicpm.Heard, str | None]:
        heard = minicpm.hear(model, processor, audio)
        sound = minicpm.listen(model, processor, audio) if listen_for_sounds and heard.text else None
        return heard, sound

    return hear


@lru_cache(maxsize=1)
def load_parakeet(model_dir: Path):
    """Loaded once per process and shared by every session."""
    from parakeet_mlx import from_pretrained

    return mlx_thread.run_sync(from_pretrained, str(model_dir))


def parakeet_ears(model) -> Ears:
    import mlx.core as mx
    from parakeet_mlx.audio import get_logmel

    def hear(audio: np.ndarray) -> tuple[minicpm.Heard, str | None]:
        result = model.generate(get_logmel(mx.array(audio), model.preprocessor_config))[0]
        confidence = min((s.confidence for s in result.sentences), default=1.0)
        return minicpm.Heard(result.text.strip(), confidence), None

    return hear


class Hearing(SegmentedSTTService):
    def __init__(self, *, ears: Ears, engine: str, unclear_below: float, tone: Tone | None = None, **kwargs):
        settings = STTSettings(model=engine, language=Language.EN)
        super().__init__(sample_rate=minicpm.HEARING_RATE, ttfs_p99_latency=1.0, settings=settings, **kwargs)
        self._ears = ears
        self._unclear_below = unclear_below
        self._tone = tone
        self._readings: list[Reading] = []  # since the brain last took them

    @property
    def wants_wav_segments(self) -> bool:
        return False

    def take_readings(self) -> list[Reading]:
        """How they sounded in each utterance of the turn the brain is about to answer."""
        readings, self._readings = self._readings, []
        return readings

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        await self.start_processing_metrics()
        x = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        measuring = asyncio.create_task(asyncio.to_thread(self._tone.measure, x)) if self._tone else None
        heard, sound = await mlx_thread.run(self._ears, x)
        measured = await measuring if measuring else None
        await self.stop_processing_metrics()
        if not heard.text:
            return
        reading = self._tone.read(measured, len(heard.text.split()), sound) if self._tone else \
            Reading([f"({sound})"] if sound else [], [], words=len(heard.text.split()))
        self._readings.append(reading)
        logger.debug(f"heard ({heard.confidence:.2f}): {heard.text}  [{' '.join(reading.cues)} {reading.note}]")
        text = " ".join(reading.cues + [heard.text])
        if heard.confidence < self._unclear_below:
            text = UNCLEAR_MARKER + text
        yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), Language.EN, result=heard)
