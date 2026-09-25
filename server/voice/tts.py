"""Qwen3-TTS (mlx-audio), cloning the reference voice, as a streaming Pipecat TTS service.

Measured on an M5 Pro with nothing else running: ~150 ms to the first audio chunk, ~2.5x faster than
real time. Emotion via the reference-clip bank comes in M3; for now every line uses the neutral reference.
"""

from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from server.voice import mlx_thread
from server.voice.aggregation import FirstSentenceThenRestAggregator


def _next_pcm16(stream: Iterator) -> bytes | None:
    """Advance the generator on the MLX thread and convert the chunk to 16-bit PCM there, where it's evaluated."""
    try:
        result = next(stream)
    except StopIteration:
        return None
    audio = np.clip(np.array(result.audio, dtype=np.float32), -1.0, 1.0)
    return (audio * 32767).astype(np.int16).tobytes()


@lru_cache(maxsize=1)
def load_tts(model_dir: Path):
    """Loaded once per process and shared by every session."""
    from mlx_audio.tts.utils import load_model

    return mlx_thread.run_sync(load_model, model_dir)


@lru_cache(maxsize=4)
def load_reference(reference_wav: Path, sample_rate: int):
    from mlx_audio.utils import load_audio

    return mlx_thread.run_sync(load_audio, str(reference_wav), sample_rate)


class CloneTTSService(TTSService):
    def __init__(
        self,
        *,
        model_dir: Path,
        reference_wav: Path,
        reference_text: str,
        streaming_interval: float,
        first_sentence_then_rest: bool = True,
        **kwargs,
    ):
        settings = TTSSettings(model=model_dir.name, voice=reference_wav.stem, language=Language.EN)
        super().__init__(push_start_frame=True, push_stop_frames=True, sample_rate=24000, settings=settings, **kwargs)
        if first_sentence_then_rest:  # see aggregation.py: fewer intonation resets than one TTS call per sentence
            self._text_aggregator = FirstSentenceThenRestAggregator()
        self._model = load_tts(model_dir)
        self._ref_audio = load_reference(reference_wav, self._model.sample_rate)
        self._ref_text = reference_text
        self._interval = streaming_interval

    def can_generate_metrics(self) -> bool:
        return True

    def _start_stream(self, text: str) -> Iterator:
        return self._model.generate(
            text=text, ref_audio=self._ref_audio, ref_text=self._ref_text, stream=True, streaming_interval=self._interval
        )

    async def _pcm_chunks(self, text: str) -> AsyncIterator[bytes]:
        stream = await mlx_thread.run(self._start_stream, text)
        try:
            while (chunk := await mlx_thread.run(_next_pcm16, stream)) is not None:
                yield chunk
        finally:
            await mlx_thread.run(stream.close)  # interrupted mid-sentence: release the generator on its own thread

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        try:
            await self.start_tts_usage_metrics(text)
            async for frame in self._stream_audio_frames_from_iterator(
                self._pcm_chunks(text), in_sample_rate=self._model.sample_rate, context_id=context_id
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as e:
            logger.error(f"{self} TTS failed: {e}")
            yield ErrorFrame(error=f"TTS failed: {e}")
        finally:
            await self.stop_ttfb_metrics()
