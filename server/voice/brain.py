"""The brain stage of the voice pipeline. It stands in for Pipecat's LLM service.

It keeps the M1 conversation design instead of Pipecat's own context:
- the byte-identical stable prefix,
- a context block only when something changed,
- history exactly as sent, so the MLX prefix cache hits every turn.

Tags are parsed out of the stream, so her voice gets clean speech. Body, emotion and sound tags go on as
TagCueFrame, marked with where they fall in her speech, for the body (server/voice/body.py).

Input: LLMContextFrame from the user aggregator (only the last user message is used), or GreetFrame when
someone connects, so she speaks first like a person who notices you walk in.
Output: LLMFullResponseStartFrame, LLMTextFrame (clean speech), TagCueFrame, LLMFullResponseEndFrame.

History records what she actually said:
- A reply that finishes normally is committed raw, with tags, so the model keeps seeing its own markup.
- If she's cut off, the committed text is the part that was spoken plus a dash. This comes from the
  assistant aggregator, via assistant_turn_stopped(), so she knows she was interrupted and where.
- If she's cut off before saying anything, the user was only pausing mid-thought ("I'm thinking about getting
  a cat." ... "but my apartment's small"). Her reply is dropped and the two halves become one user message.

Every turn is written to the session log (server/voice/session_log.py).
"""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    DataFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from server.brain.client import BrainClient
from server.brain.prompt import NO_MEMORIES, ChangedContext, Conversation, describe_time, part_of_day
from server.brain.tags import Dropped, Event, TagParser, Text, describe, parse_all
from server.voice import mlx_thread
from server.voice.body import TagCueFrame
from server.voice.hearing import UNCLEAR_MARKER
from server.voice.session_log import SessionLog, Turn
from server.voice.tone import Reading, voice_note

UNCLEAR_NOTE = "their last words were hard to make out; you may have misheard them"
ARRIVAL_NOTE = "they just got here"


@dataclass
class GreetFrame(DataFrame):
    """Queued when a client connects: she reacts to them arriving instead of waiting to be spoken to."""


def split_unclear(text: str) -> tuple[str, bool]:
    """Strip hearing's unclear markers (the aggregator may have joined several transcripts). Returns (text, unclear)."""
    return text.replace(UNCLEAR_MARKER, "").strip(), UNCLEAR_MARKER in text


def last_user_text(context) -> str:
    for message in reversed(context.get_messages()):
        if message.get("role") == "user":
            content = message.get("content") or ""
            if isinstance(content, list):
                content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
            return content.strip()
    return ""


class BrainProcessor(FrameProcessor):
    def __init__(self, *, client: BrainClient, stable_prefix: str, keep_gpu_warm: bool,
                 take_readings: Callable[[], list[Reading]] | None = None,
                 body_context: Callable[[], tuple[dict[str, str], dict[str, str]]] | None = None, **kwargs):
        super().__init__(**kwargs)
        self._client = client
        self._take_readings = take_readings  # how they sounded (hearing.py), per turn
        self._body_context = body_context  # room, where she is, where they are (server/body/world.py)
        self._reply_chars = 0  # clean speech so far in the current reply: where her tags fall
        self._convo = Conversation(stable_prefix)
        self._context = ChangedContext()
        self._keep_gpu_warm = keep_gpu_warm
        self._warmth: asyncio.Event | None = None
        self._reply: list[str] = []
        self._pending = False  # a reply was generated but isn't in history yet
        self._spoken: str | None = None
        self._interrupted = False
        self._reply_audible = False  # some of the current reply reached the speaker
        self._pending_user: tuple[str, dict[str, str]] | None = None  # (text, context fields) of the open turn
        self._carry: tuple[str, dict[str, str]] | None = None  # a turn she never answered, merged into the next
        self._turn = Turn()  # timings of the turn in progress
        self._replying: Turn | None = None  # the turn her current reply belongs to
        self.replying_to = ""  # what her current reply answers; her voice uses it for prosody
        self.session = SessionLog()
        self.stats_log: list[dict] = []  # every turn's brain stats, for scripts/voice_smoke.py

    def can_generate_metrics(self) -> bool:
        return True

    async def warm_up(self, wait_s: float = 120) -> bool:
        """Prefill the stable prefix once, so its cache checkpoints exist before the first real turn.

        Waits for the brain server if it isn't up yet. A skipped warm-up made one real first reply
        fully cold (0 of 2,340 tokens cached, 2.1 s to first token).
        """
        deadline = time.monotonic() + wait_s
        while not (model := await self._client.aloaded_model()):
            if time.monotonic() > deadline:
                logger.error("brain server isn't running; start it with `make server`")
                return False
            logger.warning("waiting for the brain server (`make server`)…")
            await asyncio.sleep(2)
        messages = [{"role": "system", "content": self._convo.stable_prefix}, {"role": "user", "content": "(warming up)"}]
        await self._client.acomplete(messages, model, max_tokens=1)
        logger.info(f"brain warm: {model.rsplit('/', 1)[-1]}")
        return True

    def assistant_turn_stopped(self, spoken: str, interrupted: bool) -> None:
        self._spoken = spoken
        self._interrupted = self._interrupted or interrupted
        if self._replying:
            self.session.write(self._replying, spoken, interrupted)
            self._replying = None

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

    async def _push_events(self, events: list[Event]) -> None:
        for event in events:
            if isinstance(event, Text):
                self._reply_chars += len(event.text)
                await self.push_frame(LLMTextFrame(event.text))
                continue
            logger.debug(f"tag {describe(event)}")
            if not isinstance(event, Dropped):
                await self.push_frame(TagCueFrame(event=event, offset=self._reply_chars))

    async def _respond(self, text: str, extra_fields: dict[str, str] | None = None) -> None:
        text, unclear = split_unclear(text)
        if not text and not extra_fields:
            return
        self._commit_pending()
        model = await self._client.aloaded_model()
        if not model:
            logger.error("brain server isn't running; start it with `make server`")
            return

        now = datetime.now()
        body_fields, body_keys = self._body_context() if self._body_context else ({}, {})
        fields = self._context({"time": describe_time(now), "memories": NO_MEMORIES, **body_fields},
                               keys={"time": part_of_day(now), **body_keys})
        fields.update(extra_fields or {})
        if unclear:
            fields["hearing"] = UNCLEAR_NOTE
        readings = self._take_readings() if self._take_readings else []
        if voice := voice_note(readings):
            fields["their voice"] = voice
        if self._carry:
            carried_text, carried_fields = self._carry
            text, fields, self._carry = f"{carried_text} {text}".strip(), {**carried_fields, **fields}, None
        self._pending_user = (text, fields)
        messages = self._convo.prepare(text, fields)
        self._pending, self._reply = True, []
        turn, self._turn = self._turn, Turn()
        turn.heard, turn.llm_start = text or f"({fields.get('event', '')})", time.time()
        turn.voice, turn.tone = voice, (readings[-1].values if readings else {})
        self.replying_to = turn.heard
        self._replying = turn
        parser = TagParser()
        self._reply_chars = 0

        await self.push_frame(LLMFullResponseStartFrame())
        await self.start_ttfb_metrics()
        try:
            async for delta in self._client.astream(messages, model):
                if not self._reply:
                    turn.llm_first_token = time.time()
                    await self.stop_ttfb_metrics()
                self._reply.append(delta)
                await self._push_events(parser.feed(delta))
            await self._push_events(parser.flush())
            stats = self._client.last_stats
            turn.brain = {
                "brain": model.rsplit("/", 1)[-1],
                "prompt_tokens": stats.prompt_tokens,
                "cached_tokens": stats.cached_tokens,
                "tokens_per_s": round(stats.tokens_per_s, 1),
            }
            self.stats_log.append({"llm_ttft_ms": round(stats.ttft_ms, 1), **turn.brain})
        except asyncio.CancelledError:
            self._interrupted = True
            raise
        finally:
            await self.push_frame(LLMFullResponseEndFrame())
