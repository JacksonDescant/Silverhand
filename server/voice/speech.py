"""Her voice: MiniCPM-o speaking Gemma's words (server/voice/minicpm.py), as a Pipecat TTS service.

A reply arrives in chunks (aggregation.py). Each chunk is voiced with two pieces of context, so her prosody
follows the conversation rather than reading lines cold:
- what they just said;
- what she has already said in this reply.

Her body cues (SpeechCueFrame, from server/voice/body.py) are timed to her voice. Each is sent between the audio
frames of the chunk it falls in, at its character-proportional place in that chunk's audio. Pipecat's output
transport sends messages in order with the audio it plays, so a shrug lands within about a word of where she
wrote it. Cues after her last word go out once her last audio has.
"""

from collections.abc import AsyncGenerator, AsyncIterator, Callable

import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    OutputTransportMessageFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from server.voice import minicpm, mlx_thread
from server.voice.aggregation import GrowingChunkAggregator
from server.voice.body import SpeechCueFrame
from server.voice.pacing import stretch


def _pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def interleave_cues(pcm: bytes, start: int, length: int, cues: list[SpeechCueFrame]) -> list[bytes | dict]:
    """A chunk's 16-bit audio split at each cue's place in the chunk's text, with the cue messages in between.

    `start` is where the chunk begins in the reply's text and `length` how long its text is. A cue before the
    chunk (it arrived late) goes first; one past its end goes last.
    """
    samples = len(pcm) // 2
    parts: list[bytes | dict] = []
    cut = 0
    for cue in sorted(cues, key=lambda c: c.offset):
        share = min(max((cue.offset - start) / length, 0.0), 1.0) if length else 1.0
        at = round(share * samples) * 2
        if at > cut:
            parts.append(pcm[cut:at])
            cut = at
        parts.append(cue.message)
    if cut < len(pcm):
        parts.append(pcm[cut:])
    return parts


class MiniCPMSpeech(TTSService):
    def __init__(self, *, voice: minicpm.Voice, heard: Callable[[], str], chunk_growth: float = 3.0,
                 first_chunk_min: int = 15, speed: float = 1.0, **kwargs):
        settings = TTSSettings(model="MiniCPM-o-4_5", voice="reference", language=Language.EN)
        super().__init__(push_start_frame=True, push_stop_frames=True, sample_rate=minicpm.SAMPLE_RATE,
                         settings=settings, **kwargs)
        self._text_aggregator = GrowingChunkAggregator(growth=chunk_growth, first_min=first_chunk_min)
        self._voice = voice
        self._heard = heard  # what the reply in progress answers
        self._speed = speed  # her speaking rate, applied to the audio (pacing.py)
        self._said: dict[str, str] = {}  # context_id -> what she has said of that reply so far
        self._cues: list[SpeechCueFrame] = []  # body cues of the reply in progress, not yet sent
        self._voiced = 0  # characters of the reply's text handed to her voice so far
        self._last_chunk = False  # the chunk being voiced is the reply's last

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, SpeechCueFrame):
            self._cues.append(frame)
            return
        if isinstance(frame, (LLMFullResponseStartFrame, InterruptionFrame)):
            self._cues, self._voiced = [], 0
        if not isinstance(frame, LLMFullResponseEndFrame):
            await super().process_frame(frame, direction)
            return
        self._last_chunk = True  # the base class voices whatever text is left now
        try:
            await super().process_frame(frame, direction)
        finally:
            self._last_chunk = False
        for cue in self._cues:  # the reply ended with tags after a chunk was already voiced: after its audio
            await super().process_frame(OutputTransportMessageFrame(message=cue.message), direction)
        self._cues = []

    def _take_cues(self, length: int) -> tuple[int, list[SpeechCueFrame]]:
        """(where this chunk starts in the reply, the cues that fall in it)."""
        start = self._voiced
        self._voiced += length + 1  # chunks are joined by a space
        end = start + length
        mine = self._cues if self._last_chunk else [c for c in self._cues if c.offset < end]
        self._cues = [c for c in self._cues if c not in mine]
        return start, mine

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
        start, cues = self._take_cues(len(text.strip()))
        try:
            await self.start_tts_usage_metrics(text)
            pcm = b"".join([audio async for audio in self._audio(text, context_id)])
            for part in interleave_cues(pcm, start, len(text.strip()), cues):
                if isinstance(part, dict):
                    yield OutputTransportMessageFrame(message=part)
                    continue
                async for frame in self._stream_audio_frames_from_iterator(
                    _once(part), in_sample_rate=minicpm.SAMPLE_RATE, context_id=context_id
                ):
                    await self.stop_ttfb_metrics()
                    yield frame
        except Exception as e:
            logger.error(f"{self} speech failed: {e}")
            yield ErrorFrame(error=f"speech failed: {e}")
        finally:
            await self.stop_ttfb_metrics()


async def _once(data: bytes) -> AsyncIterator[bytes]:
    yield data
