"""MiniCPM-o hearing as a Pipecat STT service.

Pipecat's SegmentedSTTService buffers audio between VAD start and stop, then hands over the whole utterance as
16 kHz mono PCM. MiniCPM transcribes it in ~0.5 s (server/voice/minicpm.py), then listens for a laugh, sigh or
cry (~0.3 s). Meanwhile the CPU measures their tone of voice against their usual (server/voice/tone.py).
Sounds become inline cues ("(laughing) no way"). The rest becomes a note the brain drains each turn into the
`their voice` field of its context, only when something stood out.

When MiniCPM isn't confident, the transcript gets UNCLEAR_MARKER in front. The brain processor strips the marker
and tells Gemma it may have misheard, so she can say "sorry, what?" instead of answering garbage.
"""

import asyncio
from collections.abc import AsyncGenerator

import numpy as np
from loguru import logger
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from server.voice import minicpm, mlx_thread
from server.voice.tone import Reading, Tone

UNCLEAR_MARKER = "\u2047 "  # DOUBLE QUESTION MARK, which never occurs in real transcripts


def _hear(model, processor, audio: np.ndarray, listen: bool) -> tuple[minicpm.Heard, str | None]:
    heard = minicpm.hear(model, processor, audio)
    return heard, minicpm.listen(model, processor, audio) if listen and heard.text else None


class MiniCPMHearing(SegmentedSTTService):
    def __init__(self, *, model, processor, unclear_below: float, tone: Tone | None = None,
                 listen_for_sounds: bool = True, **kwargs):
        settings = STTSettings(model="MiniCPM-o-4_5", language=Language.EN)
        super().__init__(sample_rate=minicpm.HEARING_RATE, ttfs_p99_latency=1.0, settings=settings, **kwargs)
        self._model, self._processor = model, processor
        self._unclear_below = unclear_below
        self._tone, self._listen = tone, listen_for_sounds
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
        heard, sound = await mlx_thread.run(_hear, self._model, self._processor, x, self._listen)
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
