"""MiniCPM-o hearing as a Pipecat STT service.

Pipecat's SegmentedSTTService buffers audio between VAD start and stop, then hands over the whole utterance as
16 kHz mono PCM. MiniCPM transcribes it in ~0.5 s (server/voice/minicpm.py).

When MiniCPM isn't confident, the transcript gets UNCLEAR_MARKER in front. The brain processor strips the marker
and tells Gemma it may have misheard, so she can say "sorry, what?" instead of answering garbage.
"""

from collections.abc import AsyncGenerator

import numpy as np
from loguru import logger
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from server.voice import minicpm, mlx_thread

UNCLEAR_MARKER = "⁇ "  # DOUBLE QUESTION MARK, which never occurs in real transcripts


def _hear(model, processor, pcm16: bytes) -> minicpm.Heard:
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    return minicpm.hear(model, processor, audio)


class MiniCPMHearing(SegmentedSTTService):
    def __init__(self, *, model, processor, unclear_below: float, **kwargs):
        settings = STTSettings(model="MiniCPM-o-4_5", language=Language.EN)
        super().__init__(sample_rate=minicpm.HEARING_RATE, ttfs_p99_latency=0.8, settings=settings, **kwargs)
        self._model, self._processor = model, processor
        self._unclear_below = unclear_below

    @property
    def wants_wav_segments(self) -> bool:
        return False

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        await self.start_processing_metrics()
        heard = await mlx_thread.run(_hear, self._model, self._processor, audio)
        await self.stop_processing_metrics()
        if not heard.text:
            return
        logger.debug(f"heard ({heard.confidence:.2f}): {heard.text}")
        text = heard.text if heard.confidence >= self._unclear_below else UNCLEAR_MARKER + heard.text
        yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), Language.EN, result=heard)
