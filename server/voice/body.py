"""Her body in the voice pipeline. It sits between the brain and her voice.

- Her tags arrive as TagCueFrame (from BrainProcessor). Valid ones become intents and emotions
  (server/body/intents.py) and go on to her voice as SpeechCueFrame, which sends each one between her audio
  frames where she wrote it, a gesture a little earlier so its stroke lands there (speech.py).
- The conversation frames (they start, pause, stop; she starts, stops, is cut off) drive the director
  (server/body/director.py). Its intents go out at once.
- `speaking_state` brackets her voice for the headset.
- Messages from the headset (the transport's `on_app_message`) update the WorldState.

Nothing is sent until a body client says hello, so the browser client sees no difference. Every intent and
every dropped tag goes to data/sessions/<session>.body.jsonl for tuning.
"""

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    DataFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    OutputTransportMessageUrgentFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pydantic import BaseModel, ValidationError

from server.body.director import BodyDirector
from server.body.intents import from_tag
from server.body.motions import find_motion
from server.body.world import WorldState
from server.brain.tags import Body, Emotion, Vocal
from server.protocol.messages import Hello, Intent, IntentStatus, SpeakingState, parse_client, to_wire


@dataclass
class TagCueFrame(DataFrame):
    """A tag in her reply, and how many characters of clean speech came before it in that reply."""

    event: Body | Emotion | Vocal
    offset: int


@dataclass
class SpeechCueFrame(DataFrame):
    """A message for the body, to be sent when her voice reaches `offset` characters into the reply, or `lead`
    seconds before that: a gesture's preparation, so its stroke lands on the word (protocol/motions.yaml)."""

    message: dict
    offset: int
    lead: float = 0.0


class BodyBridge(FrameProcessor):
    def __init__(self, *, world: WorldState, cfg: dict, log_path: Path | None = None, **kwargs):
        super().__init__(**kwargs)
        self.world = world
        self._cfg = cfg
        self._log_path = log_path
        self._outbox: list[BaseModel] = []
        self.director = BodyDirector(world, self._outbox.append, cfg, log=lambda e: self._log({"by": "director", **e}))
        self._tick_task: asyncio.Task | None = None
        self._bot_speaking = False
        self._last_gesture: dict[str, float] = {}  # her own gestures by name: when each last went out
        self.sent: list[dict] = []  # everything sent to the body, for scripts/body_smoke.py

    async def handle_client_message(self, message: dict) -> None:
        """A data-channel message from the headset (registered on the transport's on_app_message)."""
        try:
            parsed = parse_client(message)
        except ValidationError as e:
            if isinstance(message, dict) and message.get("label") == "rtvi-ai":
                return  # the browser client's own protocol
            logger.warning(f"body: ignoring malformed message {str(message)[:120]}: {e.error_count()} errors")
            return
        self.world.apply(parsed)
        if isinstance(parsed, Hello):
            logger.info(f"body: {parsed.client} connected (protocol v{parsed.version}, {parsed.avatar_height:.2f} m)")
            if not self._tick_task:
                self._tick_task = self.create_task(self._ticker(), "body_director")
        elif isinstance(parsed, IntentStatus):
            self.director.intent_status(parsed.id, parsed.status, time.monotonic())
            if parsed.status == "failed":
                self._log({"by": "headset", "intent": parsed.id, "failed": parsed.reason})

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TagCueFrame):
            await self._tag(frame)
            return
        now = time.monotonic()
        if isinstance(frame, UserStartedSpeakingFrame):
            self.director.user_started(now)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self.director.user_paused(now)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self.director.user_resumed(now)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self.director.user_turn_ended(now)
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self.director.bot_started(now)
            self._outbox.insert(0, SpeakingState(state="started"))
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self.director.bot_stopped(now)
            self._outbox.insert(0, SpeakingState(state="stopped"))
        elif isinstance(frame, InterruptionFrame) and self._bot_speaking:
            self._outbox.insert(0, SpeakingState(state="interrupted"))
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._stop_ticker()
        await self.push_frame(frame, direction)
        await self._flush()

    async def cleanup(self):
        await super().cleanup()
        await self._stop_ticker()

    async def _tag(self, cue: TagCueFrame) -> None:
        if not self.world.connected:
            return
        message, dropped = from_tag(cue.event, self.world, look_seconds=self._cfg["brain_look_secs"])
        if message is None:
            logger.info(f"body: dropped tag: {dropped}")
            self._log({"by": "brain", "dropped": dropped})
            return
        now = time.monotonic()
        lead = 0.0
        if isinstance(message, Intent) and message.layer == "gesture":
            motion = find_motion(message.name)
            # In the first headset session she shrugged 12 times in 16 turns; a person doesn't.
            cooldown = motion.cooldown if motion.cooldown is not None else self._cfg["repeat_gesture_secs"]
            if now - self._last_gesture.get(message.name, -1e9) < cooldown:
                self._log({"by": "brain", "dropped": f"repeated {message.name}"})
                return
            self._last_gesture[message.name] = now
            lead = motion.prep
        if isinstance(message, Intent):
            self.director.brain_intent(message, now)
        wire = to_wire(message)
        self._log({"by": "brain", **wire})
        self.sent.append(wire)
        await self.push_frame(SpeechCueFrame(message=wire, offset=cue.offset, lead=lead))

    async def _ticker(self) -> None:
        while True:
            self.director.tick(time.monotonic())
            await self._flush()
            await asyncio.sleep(self._cfg["tick_secs"])

    async def _stop_ticker(self) -> None:
        if self._tick_task:
            await self.cancel_task(self._tick_task)
            self._tick_task = None

    async def _flush(self) -> None:
        """Send what the director and the speaking state queued, right away (not timed to her voice)."""
        if not self.world.connected:
            self._outbox.clear()
            return
        while self._outbox:
            message = self._outbox.pop(0)
            if self.world.active_sequence and isinstance(message, Intent) and message.source == "director":
                continue
            wire = to_wire(message)
            self.sent.append(wire)
            await self.push_frame(OutputTransportMessageUrgentFrame(message=wire))

    def _log(self, entry: dict) -> None:
        if not self._log_path:
            return
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._log_path, "a") as f:
            f.write(json.dumps({"ts": round(time.time(), 3), **entry}) + "\n")
