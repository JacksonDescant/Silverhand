"""The brain stage of the voice pipeline. It stands in for Pipecat's LLM service.

It keeps the M1 conversation design instead of Pipecat's own context:
- the byte-identical stable prefix,
- a context block only when something changed,
- history exactly as sent, so the MLX prefix cache hits every turn.

Tags are parsed out of the stream before TTS.

Input: LLMContextFrame from the user aggregator; only the last user message is used.
Output: LLMFullResponseStartFrame, LLMTextFrame (clean speech), LLMFullResponseEndFrame.

History records what she actually said:
- A reply that finishes normally is committed raw, with tags, so the model keeps seeing its own markup.
- If she's cut off, the committed text is the part that was spoken plus a dash. This comes from the
  assistant aggregator, via assistant_turn_stopped(), so she knows she was interrupted and where.
"""

import asyncio
from datetime import datetime

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from server.brain.client import BrainClient
from server.brain.prompt import NO_MEMORIES, ChangedContext, Conversation, describe_time, part_of_day
from server.brain.tags import Event, TagParser, Text, describe, parse_all
from server.voice import mlx_thread
from server.voice.stt import UNCLEAR_MARKER

UNCLEAR_NOTE = "their last words were hard to make out; you may have misheard them"


def split_unclear(text: str) -> tuple[str, bool]:
    """Strip STT's unclear markers (the aggregator may have joined several transcripts). Returns (text, unclear)."""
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
    def __init__(self, *, client: BrainClient, stable_prefix: str, keep_gpu_warm: bool, **kwargs):
        super().__init__(**kwargs)
        self._client = client
        self._convo = Conversation(stable_prefix)
        self._context = ChangedContext()
        self._keep_gpu_warm = keep_gpu_warm
        self._warmth: asyncio.Event | None = None
        self._reply: list[str] = []
        self._pending = False  # a reply was generated but isn't in history yet
        self._spoken: str | None = None
        self._interrupted = False
        self.turn_stats: dict = {}  # the latest turn's timing, read by the latency recorder
        self.stats_log: list[dict] = []  # every turn's timing, for scripts/voice_smoke.py

    def can_generate_metrics(self) -> bool:
        return True

    async def warm_up(self) -> None:
        """Prefill the stable prefix once, so its cache checkpoints exist before the first real turn."""
        model = await self._client.aloaded_model()
        if not model:
            logger.error("brain server isn't running; start it with `make server`")
            return
        messages = [{"role": "system", "content": self._convo.stable_prefix}, {"role": "user", "content": "(warming up)"}]
        await self._client.acomplete(messages, model, max_tokens=1)
        logger.info(f"brain warm: {model.rsplit('/', 1)[-1]}")

    def assistant_turn_stopped(self, spoken: str, interrupted: bool) -> None:
        self._spoken = spoken
        self._interrupted = self._interrupted or interrupted

    def _commit_pending(self) -> None:
        if not self._pending:
            return
        raw = "".join(self._reply)
        if self._interrupted:
            said = (self._spoken or parse_all(raw)[0]).strip()
            raw = f"{said}—"  # the dash tells her she was cut off here
        self._convo.commit(raw)
        self._pending, self._reply, self._spoken, self._interrupted = False, [], None, False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            await self._respond(last_user_text(frame.context))
            return
        if isinstance(frame, UserStartedSpeakingFrame) and self._keep_gpu_warm and not self._warmth:
            self._warmth = asyncio.Event()
            self.create_task(mlx_thread.keep_gpu_warm(self._warmth), "keep_gpu_warm")
        elif isinstance(frame, UserStoppedSpeakingFrame) and self._warmth:
            self._warmth.set()
            self._warmth = None
        await self.push_frame(frame, direction)

    async def _push_events(self, events: list[Event]) -> None:
        for event in events:
            if isinstance(event, Text):
                await self.push_frame(LLMTextFrame(event.text))
            else:
                logger.debug(f"tag {describe(event)}")  # M3 turns these into TTS emotion and body intents

    async def _respond(self, text: str) -> None:
        if not text:
            return
        self._commit_pending()
        model = await self._client.aloaded_model()
        if not model:
            logger.error("brain server isn't running; start it with `make server`")
            return

        now = datetime.now()
        fields = self._context({"time": describe_time(now), "memories": NO_MEMORIES}, keys={"time": part_of_day(now)})
        text, unclear = split_unclear(text)
        if unclear:
            fields["hearing"] = UNCLEAR_NOTE
        messages = self._convo.prepare(text, fields)
        self._pending, self._reply = True, []
        parser = TagParser()

        await self.push_frame(LLMFullResponseStartFrame())
        await self.start_ttfb_metrics()
        try:
            async for delta in self._client.astream(messages, model):
                if not self._reply:
                    await self.stop_ttfb_metrics()
                self._reply.append(delta)
                await self._push_events(parser.feed(delta))
            await self._push_events(parser.flush())
            stats = self._client.last_stats
            self.turn_stats = {
                "brain": model.rsplit("/", 1)[-1],
                "llm_ttft_ms": round(stats.ttft_ms, 1),
                "prompt_tokens": stats.prompt_tokens,
                "cached_tokens": stats.cached_tokens,
                "tokens_per_s": round(stats.tokens_per_s, 1),
            }
            self.stats_log.append(self.turn_stats)
        except asyncio.CancelledError:
            self._interrupted = True
            raise
        finally:
            await self.push_frame(LLMFullResponseEndFrame())
