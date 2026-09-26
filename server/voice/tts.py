"""Streaming TTS in her cloned voice, as a Pipecat service, with swappable engines (`tts.engine` in config.yaml).

Engines, both measured on an M5 Pro:
- **higgs-tts-3** (default): picked by the user in a blind listen for sounding like speech, not reading. It
  performs her markup: emotion, laughs, sighs, pauses, and a pace per emotion (tts.engines.higgs-tts-3.pace). Streamed by server/voice/higgs.py: ~0.8x real time,
  first audio ~0.6–0.8 s into a line.
- **qwen3-tts**: fast (~150 ms first audio, ~0.4x real time) but neutral; markup is stripped.

Every engine clones persona/voice/reference.wav. All MLX work runs on the shared MLX thread.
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
from server.voice.markup import higgs_speed, leading_delivery, strip_markup, to_higgs


@lru_cache(maxsize=2)
def load_engine_model(engine: str, model_dir: Path):
    """Loaded once per process (on the MLX thread) and shared by every session."""
    if engine == "higgs-tts-3":
        from server.voice.higgs import load_higgs

        return mlx_thread.run_sync(load_higgs, model_dir)
    from mlx_audio.tts.utils import load_model

    return mlx_thread.run_sync(load_model, model_dir)


class QwenEngine:
    renders_markup = False

    def __init__(self, model, reference_wav: Path, reference_text: str, streaming_interval: float = 0.32, **_):
        from mlx_audio.utils import load_audio

        self._model = model
        self.sample_rate = model.sample_rate
        self._ref_audio = mlx_thread.run_sync(load_audio, str(reference_wav), model.sample_rate)
        self._ref_text = reference_text
        self._interval = streaming_interval

    def prepare(self, text: str, context_id: str) -> str:
        return strip_markup(text)

    def stream(self, text: str) -> Iterator[np.ndarray]:
        for result in self._model.generate(text=text, ref_audio=self._ref_audio, ref_text=self._ref_text,
                                           stream=True, streaming_interval=self._interval):
            yield np.array(result.audio, dtype=np.float32)


class HiggsEngine:
    renders_markup = True

    def __init__(self, model, reference_wav: Path, reference_text: str, temperature: float = 1.0,
                 lookahead_frames: int = 8, pace: dict | None = None, **_):
        self._model = model
        self.sample_rate = model.sample_rate
        self._ref_codes = mlx_thread.run_sync(model.encode_reference_audio, str(reference_wav))  # encode once
        self._ref_text = reference_text
        self._temperature = temperature
        self._lookahead = lookahead_frames
        self._pace = pace or {}
        self._delivery: dict[str, str] = {}  # context_id -> the reply's current emotion and speed tokens

    def prepare(self, text: str, context_id: str) -> str:
        """Translate her markup. A reply is voiced in two chunks (aggregation.py), and Higgs wants delivery tokens
        at the start of each one, so the reply's emotion and pace are carried into chunks that don't open with
        their own. A reply with no emotion is spoken at her default pace."""
        higgs = to_higgs(text, self._pace)
        if delivery := leading_delivery(higgs):
            self._delivery = {context_id: delivery}
        elif carried := self._delivery.get(context_id):
            higgs = carried + higgs
        else:
            higgs = higgs_speed(None, self._pace) + higgs
        return higgs

    def stream(self, text: str) -> Iterator[np.ndarray]:
        from server.voice.higgs import stream_speech

        yield from stream_speech(self._model, text, ref_codes=self._ref_codes, ref_text=self._ref_text,
                                 temperature=self._temperature, lookahead=self._lookahead)


ENGINES = {"higgs-tts-3": HiggsEngine, "qwen3-tts": QwenEngine}


def make_engine(name: str, settings: dict, reference_wav: Path, reference_text: str):
    from server.config import local_model_path

    options = {k: v for k, v in settings.items() if k != "model"}  # "model" is the repo id, loaded here
    return ENGINES[name](load_engine_model(name, local_model_path(settings["model"])), reference_wav, reference_text, **options)


def _next_pcm16(stream: Iterator[np.ndarray]) -> bytes | None:
    """Advance the engine's generator on the MLX thread and convert to 16-bit PCM there."""
    try:
        audio = next(stream)
    except StopIteration:
        return None
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


class CloneTTSService(TTSService):
    def __init__(self, *, engine_name: str, engine, first_sentence_then_rest: bool = True, **kwargs):
        settings = TTSSettings(model=engine_name, voice="reference", language=Language.EN)
        super().__init__(push_start_frame=True, push_stop_frames=True, sample_rate=24000, settings=settings, **kwargs)
        if first_sentence_then_rest:  # see aggregation.py: fewer intonation resets than one TTS call per sentence
            self._text_aggregator = FirstSentenceThenRestAggregator()
        self._engine = engine

    @property
    def renders_markup(self) -> bool:
        return self._engine.renders_markup

    def can_generate_metrics(self) -> bool:
        return True

    async def _pcm_chunks(self, text: str) -> AsyncIterator[bytes]:
        stream = await mlx_thread.run(self._engine.stream, text)
        try:
            while (chunk := await mlx_thread.run(_next_pcm16, stream)) is not None:
                yield chunk
        finally:
            await mlx_thread.run(stream.close)  # interrupted mid-sentence: release the generator on its own thread

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        spoken = self._engine.prepare(text, context_id)
        if not spoken.strip():
            return
        logger.debug(f"speaking: {spoken}")
        try:
            await self.start_tts_usage_metrics(text)
            async for frame in self._stream_audio_frames_from_iterator(
                self._pcm_chunks(spoken), in_sample_rate=self._engine.sample_rate, context_id=context_id
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as e:
            logger.error(f"{self} TTS failed: {e}")
            yield ErrorFrame(error=f"TTS failed: {e}")
        finally:
            await self.stop_ttfb_metrics()
