"""The brain stage of the voice pipeline: one model hears them, writes her reply and (qwen) says it. It stands in
for Pipecat's LLM service. The model is `omni.model` (server/voice/omni.py): qwen (default) or minicpm.

It keeps the M1 conversation design instead of Pipecat's own context:
- the byte-identical stable prefix (persona + standing rules), cached once per session,
- a context block only when something changed,
- history exactly as sent.

Each turn the model gets the conversation so far as text and their latest turn as audio (hearing.py keeps it), so
it hears how they said it. The transcript also drives local memory retrieval and background learning.

Tags are parsed out of what she writes (server/brain/tags.py), so her voice gets clean speech. Body, emotion and
sound tags go on as TagCueFrame, marked with where they fall in her speech, for the body (server/voice/body.py).
Qwen's talker never reads them either (omni.Reading).

Input: LLMContextFrame from the user aggregator (only the last user message is used), or GreetFrame when
someone connects, so she speaks first like a person who notices you walk in.
Output, minicpm: LLMFullResponseStartFrame, LLMTextFrame (clean speech), TagCueFrame, LLMFullResponseEndFrame;
MiniCPMSpeech voices the text and times the cues into her audio.
Output, qwen: the same brackets and TagCueFrames around TTSStartedFrame, TTSAudioRawFrame + TTSTextFrame (her voice
and its words), her lips (mouth messages, as MiniCPMSpeech sends them), TTSStoppedFrame; speech.SpokenCues times the
cues into her audio.

History records what she actually said:
- A reply that finishes normally is committed raw, with tags, so the model keeps seeing its own markup.
- If she's cut off, the committed text is the part that was spoken plus a dash. This comes from the
  assistant aggregator, via assistant_turn_stopped(), so she knows she was interrupted and where.
- If she's cut off before saying anything, the user was only pausing mid-thought ("I'm thinking about getting
  a cat." ... "but my apartment's small"). Her reply is dropped and the two halves become one user message, and
  she hears both halves' audio.

Every turn is written to the session log (server/voice/session_log.py). With persistent memory enabled, completed
turns also queue a background write; relevant notes enter the next reply's dynamic context.
"""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    DataFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.text.base_text_aggregator import AggregationType

from loguru import logger

from server.brain.prompt import NO_MEMORIES, ChangedContext, Conversation, describe_time, part_of_day
from server.brain.tags import Dropped, Event, TagParser, Text, describe, parse_all
from server.voice import mlx_thread, omni
from server.voice.body import TagCueFrame
from server.voice.hearing import Hearing
from server.voice.session_log import SessionLog, Turn
from server.memory.session import MemorySession
from server.memory.learning import forget_request
from server.protocol.messages import to_wire

ARRIVAL_NOTE = "they just got here"


@dataclass
class GreetFrame(DataFrame):
    """Queued when a client connects: she reacts to them arriving instead of waiting to be spoken to."""


def last_user_text(context) -> str:
    for message in reversed(context.get_messages()):
        if message.get("role") == "user":
            content = message.get("content") or ""
            if isinstance(content, list):
                content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
            return content.strip()
    return ""


class BrainProcessor(FrameProcessor):
    def __init__(self, *, omni, hearing: Hearing, stable_prefix: str, keep_gpu_warm: bool = False,
                 body_context: Callable[[], tuple[dict[str, str], dict[str, str]]] | None = None,
                 lips: Callable[[], object] | None = None, memory: MemorySession | None = None,
                 conversation_config: dict | None = None, body_control: Callable | None = None, **kwargs):
        super().__init__(**kwargs)
        self._omni, self._hearing = omni, hearing
        self._body_context = body_context  # room, where she is, where they are (server/body/world.py)
        self._body_control = body_control
        self._lips = lips  # makes a speech.LipSections per reply, when the brain speaks for itself (qwen)
        self._memory = memory
        self._convo = Conversation(stable_prefix, **(conversation_config or {}))
        self._context = ChangedContext()
        self._keep_gpu_warm = keep_gpu_warm
        self._warmth: asyncio.Event | None = None
        self._reply: list[str] = []  # what she wrote this reply, tags and all
        self._reply_chars = 0  # clean speech so far in the current reply: where her tags fall
        self._pending = False  # a reply was generated but isn't in history yet
        self._spoken: str | None = None
        self._interrupted = False
        self._reply_audible = False  # some of the current reply reached the speaker
        self._pending_user: tuple[str, dict[str, str]] | None = None  # (text, context fields) of the open turn
        self._carry: tuple[str, dict[str, str]] | None = None  # a turn she never answered, merged into the next
        self._turn_audio: np.ndarray | None = None  # what the open turn sounded like
        self._turn = Turn()  # timings of the turn in progress
        self._replying: Turn | None = None  # the turn her current reply belongs to
        self.replying_to = ""  # what her current reply answers; MiniCPM's voice uses it for prosody
        self.session = SessionLog()
        self.stats_log: list[dict] = []  # every turn's model stats, for scripts/voice_smoke.py

    def can_generate_metrics(self) -> bool:
        return True

    async def warm_up(self) -> bool:
        """Read the persona into its cache and compile the kernels before anyone talks (omni.warm)."""
        await mlx_thread.run(omni.warm, self._omni, self._convo.stable_prefix)
        return True

    def assistant_turn_stopped(self, spoken: str, interrupted: bool) -> None:
        self._spoken = spoken
        self._interrupted = self._interrupted or interrupted
        if self._replying:
            if self._memory:
                self._memory.submit(self._replying.heard, spoken, interrupted)
            self.session.write(self._replying, spoken, interrupted)
            self._replying = None

    async def close_memory(self) -> None:
        if self._memory:
            await self._memory.flush()

    def _commit_pending(self) -> None:
        if not self._pending:
            return
        raw = "".join(self._reply)
        if self._interrupted and not self._reply_audible:
            self._convo.discard()
            self._carry = self._pending_user
        else:
            if self._interrupted:
                said = (self._spoken or parse_all(raw)[0]).strip()
                raw = f"{said}—"  # the dash tells her she was cut off here
            self._convo.commit(raw)
        self._pending, self._reply, self._spoken, self._interrupted, self._reply_audible = False, [], None, False, False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            await self._respond(last_user_text(frame.context))
            return
        if isinstance(frame, GreetFrame):
            await self._respond("", {"event": ARRIVAL_NOTE})
            return

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._turn.user_stopped = frame.timestamp - frame.stop_secs
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._turn = Turn()
            if self._keep_gpu_warm and not self._warmth:
                self._warmth = asyncio.Event()
                self.create_task(mlx_thread.keep_gpu_warm(self._warmth), "keep_gpu_warm")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._turn.released = time.time()
            if self._warmth:
                self._warmth.set()
                self._warmth = None
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._reply_audible = self._reply_audible or self._pending
            if self._replying and not self._replying.bot_started:
                self._replying.bot_started = time.time()
        await self.push_frame(frame, direction)

    async def _push_events(self, events: list[Event], text: bool) -> None:
        """Her tags as cues for the body, at the clean speech before them; and, with `text`, the clean speech for
        MiniCPMSpeech (Qwen's words come with its voice instead)."""
        for event in events:
            if isinstance(event, Text):
                self._reply_chars += len(event.text)
                if text:
                    await self.push_frame(LLMTextFrame(event.text))
                continue
            logger.debug(f"tag {describe(event)}")
            if not isinstance(event, Dropped):
                await self.push_frame(TagCueFrame(event=event, offset=self._reply_chars))

    async def _next_event(self, replies, lips):
        """The model's next event. Her lips are worked out off the event loop meanwhile; each section goes out as
        soon as it's ready, not with the next stretch of her voice: those come ~1-2 s apart, and the first section
        reached the headset 1.3 s after her voice started (0.1-0.2 s with MiniCPM's voice)."""
        step = asyncio.ensure_future(mlx_thread.run(next, replies, None))
        try:
            while lips and not step.done():
                await asyncio.wait({step}, timeout=0.05)
                await self._send_lips(lips)
            return await step
        except BaseException:
            step.cancel()
            raise

    async def _send_lips(self, lips) -> None:
        for message in lips.ready():
            await self.push_frame(OutputTransportMessageUrgentFrame(message=message))

    async def _respond(self, text: str, extra_fields: dict[str, str] | None = None) -> None:
        audio = self._hearing.take_audio() if text else None
        if not text and not extra_fields:
            return
        self._commit_pending()
        if self._memory and self._convo.needs_compaction():
            if await self._memory.flush():
                removed = self._convo.compact(archive_confirmed=True)
                if removed:
                    self._context.reset()  # Resend room/time/facts: their original blocks may have been evicted.
                    logger.info("compacted {} archived turns; retained {} recent turns", removed, len(self._convo.history) // 2)
        if self._carry and self._turn_audio is not None:  # a turn she never answered: she hears both halves
            audio = self._turn_audio if audio is None else np.concatenate([self._turn_audio, audio])
        self._turn_audio = audio

        now = datetime.now()
        memories = await self._memory.context(text) if self._memory else NO_MEMORIES
        if self._memory and forget_request(text) is not None:
            # Removed memory must not survive in earlier dynamic context blocks of this session.
            self._convo.reset()
            self._context.reset()
            self._carry = None
        body_fields, body_keys = self._body_context() if self._body_context else ({}, {})
        fields = self._context({"time": describe_time(now), "memories": memories,
                                "earlier_dialogue": self._convo.reminder(), **body_fields},
                               keys={"time": part_of_day(now), **body_keys})
        fields.update(extra_fields or {})
        if self._carry:
            carried_text, carried_fields = self._carry
            text, fields, self._carry = f"{carried_text} {text}".strip(), {**carried_fields, **fields}, None
        control = self._body_control(text) if self._body_control else None
        if control and control.plan:
            await self.push_frame(OutputTransportMessageUrgentFrame(message=to_wire(control.plan)))
        self._pending_user = (text, fields)
        messages = self._convo.prepare(text, fields)
        factual = control is not None or (self._memory is not None and self._memory.prefer_factual_sampling)
        if audio is not None and not factual:  # factual turns retain exact recognized words alongside the audio
            messages[-1] = {**messages[-1], "content": messages[-1]["content"].removesuffix(text).rstrip()}
        self._pending, self._reply = True, []
        turn, self._turn = self._turn, Turn()
        turn.memory_search_ms = self._memory.last_search_ms if self._memory else None
        turn.heard, turn.llm_start = text or f"({fields.get('event', '')})", time.time()
        self.replying_to = turn.heard
        self._replying = turn

        voiced = isinstance(self._omni, omni.QwenOmni)
        sampling = {}
        if voiced and factual and self._memory:
            sampling["temperature"] = self._memory.factual_temperature
        confirmation = control.text if control else None
        if self._memory and forget_request(text) is not None:
            confirmation = ("Okay, I've cleared those saved memories." if self._memory.deletion_completed else
                            "I couldn't delete that memory. Please try again.")
        if voiced and confirmation is not None:
            sampling["response_text"] = confirmation
        if confirmation is not None and not voiced:
            replies = iter([omni.Said(confirmation)])
        else:
            replies = self._omni.reply(messages, audio, **sampling)
        lips = self._lips() if voiced and self._lips else None
        parser, self._reply_chars = TagParser(), 0
        said = bytearray()  # her voice so far this reply, for her lips
        await self.push_frame(LLMFullResponseStartFrame())
        await self.start_ttfb_metrics()
        if voiced:
            await self.push_frame(TTSStartedFrame())
        try:
            while (event := await self._next_event(replies, lips)) is not None:
                if not self._reply:
                    turn.llm_first_token = time.time()
                    await self.stop_ttfb_metrics()
                if isinstance(event, omni.Said):
                    self._reply.append(event.text)
                    await self._push_events(parser.feed(event.text), text=not voiced)
                    continue
                pcm = (np.clip(event.audio, -1, 1) * 32767).astype(np.int16).tobytes()
                await self.push_frame(TTSAudioRawFrame(audio=pcm, sample_rate=omni.QWEN_RATE, num_channels=1))
                if event.text.strip():  # joined with spaces by the assistant aggregator
                    await self.push_frame(TTSTextFrame(event.text.strip(), aggregated_by=AggregationType.WORD))
                if lips:
                    said += pcm
                    lips.made(said)
                    await self._send_lips(lips)
            await self._push_events(parser.flush(), text=not voiced)
            if lips:
                for message in await lips.finish(said):
                    await self.push_frame(OutputTransportMessageUrgentFrame(message=message))
            turn.brain = {"brain": self._omni.name, **self._omni.stats,
                          "history_turns": len(self._convo.history) // 2, "history_compactions": self._convo.compactions}
            self.stats_log.append({"llm_ttft_ms": self._omni.stats.get("prefill_ms", 0), **turn.brain})
        except BaseException:
            self._interrupted = True
            mlx_thread.executor().submit(replies.close)  # after the step in progress
            raise
        finally:
            if lips:
                await lips.close()
            if voiced:
                await self.push_frame(TTSStoppedFrame())
            await self.push_frame(LLMFullResponseEndFrame())
