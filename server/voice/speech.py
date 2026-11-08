"""Her voice when `omni.model` is minicpm: MiniCPM-o speaking its own words (server/voice/minicpm.py), as a Pipecat
TTS service. (Qwen speaks in the brain stage; SpokenCues, at the end, times its body cues.)

A reply arrives in chunks (aggregation.py). Each chunk is voiced with two pieces of context, so her prosody
follows the conversation rather than reading lines cold:
- what they just said;
- what she has already said in this reply.

A chunk's audio streams out as MiniCPM makes it (minicpm.Voice.stream), a second of speech at a time, so her first
sound doesn't wait for the whole chunk. Her speaking rate (`speed`) is applied in the codec's mel domain
(`pace: mel`, token2wav.MelPace) or, the older way, by WSOLA on the audio (`pace: wsola`, pacing.py).

Chunks are voiced separately, and MiniCPM leaves only 10-30 ms of silence at either end of one, so back to back two
sentences could run together ("...late.Or maybe..."), where inside one call it pauses 0.15-0.6 s between them. A
later chunk of a reply is held back until the gap is at least `sentence_gap`.

Her body cues (SpeechCueFrame, from server/voice/body.py) are timed to her voice. Each is sent between the audio
frames of the chunk it falls in, at its character-proportional place in that chunk's audio. Pipecat's output
transport sends messages in order with the audio it plays, so a shrug lands within about a word of where she
wrote it. The chunk's length is estimated from its text until MiniCPM's last speech token, then known exactly.
Cues after her last word go out once her last audio has.

Her lips (server/voice/mouth.py): while a chunk's audio is being made, the sounds in what's settled of it become
`mouth` sections (LipSections), sent at once, mostly before the headset plays that far. With the first goes the pause
put in before the chunk, so the headset can place it right after the chunk before, and the rest follow on; it
re-syncs to the chunk's sounds as they play.
"""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing

import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from server.protocol.messages import Mouth, to_wire
from server.voice import minicpm, mlx_thread, mouth
from server.voice.aggregation import GrowingChunkAggregator
from server.voice.body import SpeechCueFrame
from server.voice.pacing import Stretch


def _pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def quiet_edge(pcm: bytes, from_end: bool = False) -> int:
    """Samples of near-silence at the start (or the end) of 16-bit audio: 10 ms frames 30 dB under its loudest."""
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    frame = minicpm.SAMPLE_RATE // 100
    n = len(x) // frame
    if n == 0:
        return len(x)
    rms = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    loud = rms > max(rms.max() * 10 ** (-30 / 20), 1.0)
    if not loud.any():
        return len(x)
    if from_end:
        return int(np.argmax(loud[::-1])) * frame + len(x) - n * frame
    return int(np.argmax(loud)) * frame


class CueTimer:
    """Places a chunk's body cues in its audio as the audio streams out.

    `start` is where the chunk begins in the reply's text and `length` how long its text is. Each cue goes at its
    share of the text, as a share of the chunk's audio. A cue with a lead (a gesture's preparation) goes that many
    seconds earlier, as far back as the chunk's start, and carries the lead it got as "lead", so the headset can
    land the stroke on the word. A cue before the chunk (it arrived late) goes first; one past its end goes last.
    """

    def __init__(self, start: int, length: int, cues: list[SpeechCueFrame], sample_rate: int = minicpm.SAMPLE_RATE):
        self._start, self._length = start, length
        self._rate = sample_rate
        # (share of the chunk, lead in samples, message), soonest first
        self._waiting = sorted(((self._share(cue), round(cue.lead * sample_rate), cue.message) for cue in cues),
                               key=lambda c: c[0])
        self._played = 0  # samples of the chunk's audio already placed

    def _share(self, cue: SpeechCueFrame) -> float:
        return min(max((cue.offset - self._start) / self._length, 0.0), 1.0) if self._length else 1.0

    def place(self, pcm: bytes, total: int) -> list[bytes | dict]:
        """The next 16-bit audio, split where cues fall in it, with their messages in between. `total` is the
        chunk's whole length in samples, as best known now."""

        def due(cue) -> int:  # where it goes in the chunk: its word, less its lead
            return round(cue[0] * total) - cue[1]

        samples = len(pcm) // 2
        parts: list[bytes | dict] = []
        cut = 0
        self._waiting.sort(key=due)  # a better length estimate can reorder cues with different leads
        while self._waiting and due(self._waiting[0]) < self._played + samples:
            cue = self._waiting.pop(0)
            at = max(due(cue) - self._played, 0)
            if at > cut:
                parts.append(pcm[cut * 2 : at * 2])
                cut = at
            message = cue[2]
            if cue[1]:
                got = max(round(cue[0] * total) - self._played - cut, 0)
                message = {**message, "lead": round(got / self._rate, 3)}
            parts.append(message)
        if cut < samples:
            parts.append(pcm[cut * 2 :])
        self._played += samples
        return parts

    def add(self, cue: SpeechCueFrame) -> None:
        """A cue that arrived after the chunk started (Qwen writes ahead of its voice, so its cues come one by one)."""
        self._waiting.append((self._share(cue), round(cue.lead * self._rate), cue.message))

    def rest(self) -> list[dict]:
        """Cues the audio didn't reach: those after her last word."""
        rest, self._waiting = [message for _, _, message in self._waiting], []
        return rest


def interleave_cues(pcm: bytes, start: int, length: int, cues: list[SpeechCueFrame]) -> list[bytes | dict]:
    """CueTimer on a whole chunk's audio at once."""
    timer = CueTimer(start, length, cues)
    return timer.place(pcm, len(pcm) // 2) + timer.rest()


class MiniCPMSpeech(TTSService):
    def __init__(self, *, voice: minicpm.Voice, heard: Callable[[], str], chunk_growth: float = 3.0,
                 first_chunk_min: int = 15, speed: float = 1.0, pace: str = "mel", sentence_gap: float = 0.2,
                 lips: mouth.Recogniser | None = None, lips_fps: float = 50.0, lips_lead: float = 0.04, **kwargs):
        settings = TTSSettings(model="MiniCPM-o-4_5", voice="reference", language=Language.EN)
        super().__init__(push_start_frame=True, push_stop_frames=True, sample_rate=minicpm.SAMPLE_RATE,
                         settings=settings, **kwargs)
        self._text_aggregator = GrowingChunkAggregator(growth=chunk_growth, first_min=first_chunk_min)
        self._voice = voice
        self._heard = heard  # what the reply in progress answers
        if pace not in ("mel", "wsola"):
            raise ValueError(f"senses.speech.pace {pace!r}: mel or wsola")
        self._speed, self._pace = speed, pace  # her speaking rate, and where it's applied
        self._gap = round(sentence_gap * minicpm.SAMPLE_RATE)  # least silence between two chunks' sentences
        self._said: dict[str, str] = {}  # context_id -> what she has said of that reply so far
        self._trail: dict[str, int] = {}  # context_id -> samples of silence the reply's last chunk ended with
        self._cues: list[SpeechCueFrame] = []  # body cues of the reply in progress, not yet sent
        self._voiced = 0  # characters of the reply's text handed to her voice so far
        self._last_chunk = False  # the chunk being voiced is the reply's last
        self._lips, self._lips_fps, self._lips_lead = lips, lips_fps, lips_lead  # her mouth tracks; None: no lip-sync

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

    def _lip_sections(self) -> "LipSections | None":
        return LipSections(self._lips, self._lips_fps, self._lips_lead) if self._lips is not None else None

    def _take_cues(self, length: int) -> tuple[int, int, list[SpeechCueFrame]]:
        """(where this chunk starts in the reply, its length, the cues that fall in it)."""
        start = self._voiced
        self._voiced += length + 1  # chunks are joined by a space
        end = start + length
        mine = self._cues if self._last_chunk else [c for c in self._cues if c.offset < end]
        self._cues = [c for c in self._cues if c not in mine]
        return start, length, mine

    async def _audio(self, text: str, context_id: str) -> AsyncIterator[tuple[bytes, int | None]]:
        """Her voice for a chunk as it's made: (16-bit audio, the chunk's whole length in samples as best known).
        A pause put in before a later chunk comes with None for the length. MiniCPM and the speed-up run on the
        MLX thread, a window at a time."""
        said_before = self._said.get(context_id, "")
        self._said = {context_id: f"{said_before} {text}".strip()}
        trail = self._trail.pop(context_id, None) if said_before else None
        mel_speed, wsola_speed = (self._speed, 1.0) if self._pace == "mel" else (1.0, self._speed)
        voice = self._voice.stream(text, heard=self._heard(), said_before=said_before, speed=mel_speed)
        wsola = Stretch(wsola_speed)

        def next_piece() -> tuple[bytes, int] | None:
            spoken = next(voice, None)
            if spoken is None:
                return None
            return _pcm16(wsola.push(spoken.audio)), round(spoken.length / wsola_speed)

        total, tail = 0, b""
        try:
            while (piece := await mlx_thread.run(next_piece)) is not None:
                pcm, total = piece
                if trail is not None and pcm:
                    pause = self._gap - trail - quiet_edge(pcm)
                    if pause > 0:
                        yield bytes(2 * pause), None
                    trail = None
                tail = (tail + pcm)[-2 * minicpm.SAMPLE_RATE :]
                yield pcm, total
            pcm = await mlx_thread.run(lambda: _pcm16(wsola.flush()))
            tail = (tail + pcm)[-2 * minicpm.SAMPLE_RATE :]
            self._trail = {context_id: quiet_edge(tail, from_end=True)}
            yield pcm, total
        finally:
            mlx_thread.executor().submit(voice.close)  # stopped early (interrupted): after the window in progress

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        if not text.strip():
            return
        logger.debug(f"speaking: {text}")
        cues = CueTimer(*self._take_cues(len(text.strip())))
        voiced = bytearray()  # the chunk's own audio, without a pause put in before it
        later = bool(self._said.get(context_id))  # not the reply's first chunk
        paused = 0  # bytes of silence put in before it
        lips = self._lip_sections()
        try:
            await self.start_tts_usage_metrics(text)
            async with aclosing(self._audio(text, context_id)) as audio:
                async for pcm, total in audio:
                    if total is not None:
                        if not voiced and lips:
                            lips.gap = paused / 2 / minicpm.SAMPLE_RATE if later else -1.0
                        voiced += pcm
                    elif not voiced:
                        paused += len(pcm)
                    if lips:
                        lips.made(voiced)
                        for message in lips.ready():
                            yield OutputTransportMessageUrgentFrame(message=message)
                    for part in [pcm] if total is None else cues.place(pcm, total):
                        if isinstance(part, dict):
                            yield OutputTransportMessageFrame(message=part)
                            continue
                        async for frame in self._stream_audio_frames_from_iterator(
                            _once(part), in_sample_rate=minicpm.SAMPLE_RATE, context_id=context_id
                        ):
                            await self.stop_ttfb_metrics()
                            yield frame
            for message in await lips.finish(voiced) if lips else []:
                yield OutputTransportMessageUrgentFrame(message=message)
            for message in cues.rest():
                yield OutputTransportMessageFrame(message=message)
        except Exception as e:
            logger.error(f"{self} speech failed: {e}")
            yield ErrorFrame(error=f"speech failed: {e}")
        finally:
            if lips:
                await lips.close()
            await self.stop_ttfb_metrics()


class LipSections:
    """Incremental mouth sections with bounded scheduling delay and two seconds of recognition left context.

    Doubling recognition intervals left long replies' lips waiting many seconds. Check again after 0.6 s of new
    generated audio, coalescing while one CPU job is running. The first section carries `gap`; later ones do not.
    """

    INTERVAL = 0.6
    LEFT_CONTEXT = 2.0

    def __init__(self, recogniser: mouth.Recogniser, fps: float, lead: float):
        self._recogniser, self._fps, self._lead = recogniser, fps, lead
        self.gap = -1.0  # before the chunk's first section: set once the chunk's audio starts
        self._sent = 0  # frames sent
        self._at = 0.0  # seconds of audio the last section was worked out from
        self._count = 0
        self._last: np.ndarray | None = None  # the last frame sent
        self._task: asyncio.Task | None = None
        self._closed = False

    def made(self, voiced: bytearray) -> None:
        """The chunk's audio so far: starts working out the next section if it's due and none is underway."""
        made = len(voiced) / 2 / minicpm.SAMPLE_RATE
        if not self._closed and self._task is None and made >= max(mouth.FIRST_SECTION, self._at + self.INTERVAL) and \
                made - mouth.SETTLE > self._sent / self._fps:
            self._at = made
            self._task = asyncio.create_task(self._section(bytes(voiced), final=False))

    def ready(self) -> list[dict]:
        """The section just worked out, if there is one."""
        if self._closed or self._task is None or not self._task.done():
            return []
        task, self._task = self._task, None
        return [m] if (m := task.result()) is not None else []

    async def finish(self, voiced: bytearray) -> list[dict]:
        """The chunk's audio is complete: the section underway, then the rest."""
        messages = []
        if self._closed:
            return messages
        if self._task is not None:
            task, self._task = self._task, None
            if (m := await task) is not None:
                messages.append(m)
        if voiced and (m := await self._section(bytes(voiced), final=True)) is not None:
            messages.append(m)
        return messages

    async def close(self) -> None:
        """Discard an interrupted reply's pending result. An already-running CPU call may finish in its thread."""
        self._closed = True
        if self._task is not None:
            task, self._task = self._task, None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _section(self, pcm: bytes, final: bool) -> dict | None:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
        offset = max(0, self._sent - round(self.LEFT_CONTEXT * self._fps))
        start = round(offset / self._fps * minicpm.SAMPLE_RATE)
        found = await asyncio.to_thread(mouth.section, self._recogniser, audio[start:], minicpm.SAMPLE_RATE, self._sent - offset,
                                        self._fps, self._lead, final)
        if found is None:
            return None
        track, end = found
        if self._closed:
            return None
        self._sent = offset + end
        weights = track.weights if self._last is None else mouth.ease_in(track.weights, self._last)
        self._last = weights[-1]
        message = to_wire(Mouth(fps=track.fps, onsets=track.onsets, shapes=mouth.SHAPES,
                                frames=mouth.encode(weights), gap=round(self.gap, 4) if self._count == 0 else 0.0,
                                section=self._count))
        self._count += 1
        return message


class SpokenCues(FrameProcessor):
    """Qwen's body cues, timed to its voice. Qwen speaks in the brain stage, so its SpeechCueFrames (from the body
    stage) and its audio both pass here: each cue goes between her audio frames where her voice reaches its word,
    with a gesture's lead as with MiniCPM (CueTimer). Where that is comes from the text: her replies came out at
    ~1 character per 80 ms frame (omni.CHARS_PER_FRAME). Cues after her last word go out once her last audio has."""

    WHOLE = 1_000_000  # a reply as one chunk "this many characters long", so a cue goes at offset x samples per char

    def __init__(self, sample_rate: int = minicpm.SAMPLE_RATE, chars_per_second: float = 12.5, **kwargs):
        super().__init__(**kwargs)
        self._rate = sample_rate
        self._total = round(self.WHOLE * sample_rate / chars_per_second)
        self._timer = CueTimer(0, self.WHOLE, [], sample_rate)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, SpeechCueFrame):
            self._timer.add(frame)
            return
        if isinstance(frame, (LLMFullResponseStartFrame, InterruptionFrame)):
            self._timer = CueTimer(0, self.WHOLE, [], self._rate)
        if isinstance(frame, TTSAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            for part in self._timer.place(frame.audio, self._total):
                if isinstance(part, dict):
                    await self.push_frame(OutputTransportMessageFrame(message=part))
                elif part:
                    await self.push_frame(TTSAudioRawFrame(audio=part, sample_rate=frame.sample_rate,
                                                           num_channels=frame.num_channels, context_id=frame.context_id))
            return
        if isinstance(frame, LLMFullResponseEndFrame):
            for message in self._timer.rest():
                await self.push_frame(OutputTransportMessageFrame(message=message))
        await self.push_frame(frame, direction)


async def _once(data: bytes) -> AsyncIterator[bytes]:
    yield data
