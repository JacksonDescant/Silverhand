"""How a reply is split into speech calls: the first sentence alone, then chunks that grow.

Each call starts MiniCPM's speech decoder afresh, so fewer calls mean fewer intonation resets. But a call
returns its audio only when the whole chunk is done:
- The first sentence goes out the moment it ends, so the first audio isn't delayed.
- Each later chunk is released once its sentences add up to `growth` times the previous chunk's length.

MiniCPM voices a chunk in ~0.15× its own duration plus ~0.3 s. So when a chunk is at most 3× the one playing,
it's ready before that one finishes. That holds for any chunk longer than about half a second of speech.
"""

from collections.abc import AsyncIterator

from pipecat.utils.text.base_text_aggregator import Aggregation, AggregationType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator


class GrowingChunkAggregator(SimpleTextAggregator):
    def __init__(self, growth: float = 3.0, **kwargs):
        super().__init__(**kwargs)
        self._growth = growth
        self._held = ""  # finished sentences not yet released
        self._last = 0  # length of the previous chunk of this reply; 0 releases the first sentence at once

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        for char in text:
            self._text += char
            if sentence := await self._check_sentence_with_lookahead(char):
                self._held = f"{self._held} {sentence.text}".strip()
                if len(self._held) >= self._growth * self._last:
                    chunk, self._held, self._last = self._held, "", len(self._held)
                    yield Aggregation(text=chunk, type=AggregationType.SENTENCE)

    async def flush(self) -> Aggregation | None:
        rest = f"{self._held} {self._text.strip()}".strip()
        await self.reset()
        return Aggregation(text=rest, type=AggregationType.SENTENCE) if rest else None

    async def handle_interruption(self):
        await super().handle_interruption()
        self._held, self._last = "", 0

    async def reset(self):
        await super().reset()
        self._held, self._last = "", 0
