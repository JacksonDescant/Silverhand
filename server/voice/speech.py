"""Her voice: MiniCPM-o speaking Gemma's words (server/voice/minicpm.py), as a Pipecat TTS service.

A reply arrives in chunks (aggregation.py). Each chunk is voiced with two pieces of context, so her prosody
follows the conversation rather than reading lines cold:
- what they just said;
- what she has already said in this reply.
"""

from collections.abc import AsyncGenerator, AsyncIterator, Callable

import numpy as np
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from server.voice import minicpm, mlx_thread
from server.voice.aggregation import GrowingChunkAggregator
from server.voice.pacing import stretch


def _pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


class MiniCPMSpeech(TTSService):
    def __init__(self, *, voice: minicpm.Voice, heard: Callable[[], str], chunk_growth: float = 3.0, speed: float = 1.0,
                 **kwargs):
        settings = TTSSettings(model="MiniCPM-o-4_5", voice="reference", language=Language.EN)
        super().__init__(push_start_frame=True, push_stop_frames=True, sample_rate=minicpm.SAMPLE_RATE,
                         settings=settings, **kwargs)
        self._text_aggregator = GrowingChunkAggregator(growth=chunk_growth)
        self._voice = voice
        self._heard = heard  # what the reply in progress answers
        self._speed = speed  # her speaking rate, applied to the audio (pacing.py)
        self._said: dict[str, str] = {}  # context_id -> what she has said of that reply so far

    def can_generate_metrics(self) -> bool:
        return True

    async def _audio(self, text: str, context_id: str) -> AsyncIterator[bytes]:
        said_before = self._said.get(context_id, "")
        self._said = {context_id: f"{said_before} {text}".strip()}
        audio = await mlx_thread.run(lambda: _pcm16(stretch(
            self._voice.speak(text, heard=self._heard(), said_before=said_before), self._speed)))
        yield audio

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        if not text.strip():
            return
        logger.debug(f"speaking: {text}")
        try:
            await self.start_tts_usage_metrics(text)
            async for frame in self._stream_audio_frames_from_iterator(
                self._audio(text, context_id), in_sample_rate=minicpm.SAMPLE_RATE, context_id=context_id
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as e:
            logger.error(f"{self} speech failed: {e}")
            yield ErrorFrame(error=f"speech failed: {e}")
        finally:
            await self.stop_ttfb_metrics()
