"""Hearing them, as a Pipecat STT service.

Pipecat's SegmentedSTTService buffers audio between VAD start and stop, then hands over the whole utterance as
16 kHz mono PCM. The model hears that audio itself (server/voice/brain.py takes it each turn, how they said it
included). Parakeet-TDT v2 on MLX (~20 ms per utterance, English only) also transcribes it: the transcript drives
the turn (Smart Turn and the user aggregator), the conversation history and the session log.
"""

from collections.abc import AsyncGenerator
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


@lru_cache(maxsize=1)
def load_parakeet(model_dir: Path):
    """Loaded once per process and shared by every session."""
    from parakeet_mlx import from_pretrained

    return mlx_thread.run_sync(from_pretrained, str(model_dir))


def parakeet_ears(model):
    import mlx.core as mx
    from parakeet_mlx.audio import get_logmel

    def hear(audio: np.ndarray) -> minicpm.Heard:
        result = model.generate(get_logmel(mx.array(audio), model.preprocessor_config))[0]
        confidence = min((s.confidence for s in result.sentences), default=1.0)
        return minicpm.Heard(result.text.strip(), confidence)

    return hear


def parakeet_words(model):
    """Audio (float32, 16 kHz) -> [(word, where it ends in seconds)]. Qwen's voice listens back with it (omni.py)."""
    import mlx.core as mx
    from parakeet_mlx.audio import get_logmel

    def words(audio: np.ndarray) -> list[tuple[str, float]]:
        result = model.generate(get_logmel(mx.array(audio), model.preprocessor_config))[0]
        found: list[list] = []
        for sentence in result.sentences:
            for token in sentence.tokens:
                if token.text.startswith(" ") or not found:
                    found.append([token.text.strip(), token.end])
                else:
                    found[-1][0] += token.text
                    found[-1][1] = token.end
        return [(word, end) for word, end in found if word]

    return words


class Hearing(SegmentedSTTService):
    def __init__(self, *, ears, engine: str, **kwargs):
        """`ears`: audio (float32, 16 kHz) -> what they said (minicpm.Heard), called on the MLX thread."""
        settings = STTSettings(model=engine, language=Language.EN)
        super().__init__(sample_rate=minicpm.HEARING_RATE, ttfs_p99_latency=1.0, settings=settings, **kwargs)
        self._ears = ears
        self._audio: list[np.ndarray] = []  # since the brain last took it

    @property
    def wants_wav_segments(self) -> bool:
        return False

    def take_audio(self) -> np.ndarray | None:
        """Their audio since the model last answered (a turn can span several utterances)."""
        audio, self._audio = self._audio, []
        return np.concatenate(audio) if audio else None

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        await self.start_processing_metrics()
        x = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        heard = await mlx_thread.run(self._ears, x)
        await self.stop_processing_metrics()
        if not heard.text:  # no words in it (a cough, noise): no turn either, so it mustn't ride along with the next
            return
        self._audio.append(x)
        logger.debug(f"heard ({heard.confidence:.2f}): {heard.text}")
        yield TranscriptionFrame(heard.text, self._user_id, time_now_iso8601(), Language.EN, result=heard)
