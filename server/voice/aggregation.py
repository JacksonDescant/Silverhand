"""How a reply is split into speech calls: an opening sentence (or two), then chunks that grow.

Each call starts MiniCPM's speech decoder afresh, so fewer calls mean fewer intonation resets. A call's audio
streams out as it's made (minicpm.Voice.stream), but a call starts only once its text is complete, and its first
sound comes ~0.3 s later (~0.45 s while the brain is still writing the rest of the reply):
- The first chunk goes out the moment its sentence ends. An opening sentence shorter than `first_min` characters
  waits for the next one, and the two go out together.
- Each later chunk is released once its sentences add up to `growth` times the previous chunk's length.

A chunk has to start sounding before the one playing ends. A short opener ("Not much.", "I don't know.") plays in
~0.6 s, while the next chunk needs its text from the brain and then ~0.45 s to voice. Before streaming, a call took
~0.7 s plus ~10 ms per character, and short openers left gaps of up to a second mid-reply. With streaming
(2026-10-17), letting them go alone again (`first_min` 0) moved the median speech start by less than the run-to-run
noise and brought back a 130 ms gap in 15 replies, so they still wait (docs/decisions.md row 27).
"""

from collections.abc import AsyncIterator

from pipecat.utils.text.base_text_aggregator import Aggregation, AggregationType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator


def _join(held: str, sentence: str) -> str:
    """Pipecat ends a sentence inside an ellipsis ("it's just.." then ". interesting."), and joined with a space it
    reached her voice as "just.. . interesting.". Put the ellipsis back together; at the start of a chunk, drop the
    stray dot."""
    if sentence.startswith("."):
        return held + sentence if held else sentence.lstrip(". ")
    return f"{held} {sentence}".strip()


class GrowingChunkAggregator(SimpleTextAggregator):
    def __init__(self, growth: float = 3.0, first_min: int = 15, **kwargs):
        super().__init__(**kwargs)
        self._growth = growth
        self._first_min = first_min
        self._held = ""  # finished sentences not yet released
        self._last = 0  # length of the previous chunk of this reply; 0 while the first is still to go

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        for char in text:
            self._text += char
            if sentence := await self._check_sentence_with_lookahead(char):
                self._held = _join(self._held, sentence.text.strip())
                if self._held.endswith(".."):  # an ellipsis Pipecat cut short: its last dot is still to come
                    continue
                if len(self._held) >= (self._growth * self._last if self._last else self._first_min):
                    chunk, self._held, self._last = self._held, "", len(self._held)
                    yield Aggregation(text=chunk, type=AggregationType.SENTENCE)

    async def flush(self) -> Aggregation | None:
        rest = _join(self._held, self._text.strip())
        await self.reset()
        return Aggregation(text=rest, type=AggregationType.SENTENCE) if rest else None

    async def handle_interruption(self):
        await super().handle_interruption()
        self._held, self._last = "", 0

    async def reset(self):
        await super().reset()
        self._held, self._last = "", 0
