"""Parakeet-TDT (parakeet-mlx) as a Pipecat STT service.

It transcribes each whole utterance: Pipecat's SegmentedSTTService buffers audio between VAD start and stop,
then hands it over as 16 kHz mono PCM. Parakeet does ~25 s of audio in ~150 ms on an M5 Pro, so batch
transcription at segment end costs little compared with streaming.

When the model isn't confident, the transcript gets UNCLEAR_MARKER in front. The brain processor strips the
marker and tells the model it may have misheard, so it can say "sorry, what?" instead of answering garbage.
"""

from collections.abc import AsyncGenerator
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np
from loguru import logger
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from server.voice import mlx_thread

UNCLEAR_MARKER = "\u2047 "  # DOUBLE QUESTION MARK, which never occurs in real transcripts


@lru_cache(maxsize=1)
def load_parakeet(model_dir: Path):
    """Loaded once per process and shared by every session."""
    from parakeet_mlx import from_pretrained

    return mlx_thread.run_sync(from_pretrained, str(model_dir))


def transcribe(model, pcm16: bytes):
    """16 kHz mono 16-bit PCM -> parakeet AlignedResult. Call on the MLX thread."""
    from parakeet_mlx.audio import get_logmel

    audio = mx.array(np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0)
    return model.generate(get_logmel(audio, model.preprocessor_config))[0]


class ParakeetSTTService(SegmentedSTTService):
    def __init__(self, *, model_dir: Path, unclear_below: float, **kwargs):
        settings = STTSettings(model=model_dir.name, language=Language.EN)
        super().__init__(sample_rate=16000, ttfs_p99_latency=0.3, settings=settings, **kwargs)
        self._model = load_parakeet(model_dir)
        self._unclear_below = unclear_below

    @property
    def wants_wav_segments(self) -> bool:
        return False

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        await self.start_processing_metrics()
        result = await mlx_thread.run(transcribe, self._model, audio)
        await self.stop_processing_metrics()
        text = result.text.strip()
        if not text:
            return
        confidence = min((s.confidence for s in result.sentences), default=1.0)
        logger.debug(f"heard ({confidence:.2f}): {text}")
        if confidence < self._unclear_below:
            text = UNCLEAR_MARKER + text
        yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), Language.EN, result=result)
