"""How a reply is split into speech calls: an opening sentence (or two), then chunks that grow.

Each call starts MiniCPM's speech decoder afresh, so fewer calls mean fewer intonation resets. But a call
returns its audio only when the whole chunk is done:
- The first chunk goes out the moment its sentence ends, so the first audio isn't delayed. An opening sentence
  shorter than `first_min` characters waits for the next one, and the two go out together.
- Each later chunk is released once its sentences add up to `growth` times the previous chunk's length.

A chunk has to be ready before the one playing ends. In `make voice-smoke` (2026-10-16) MiniCPM took ~0.7 s per
call, most of it in the codec, plus ~10 ms per character; at her 1.2× pace a chunk plays for ~0.4 s plus ~60 ms
per character. So a chunk up to 3× the one playing is ready in time once that one lasts over a second, about 15
characters. A shorter opener ("Not much.", "I don't know.") plays in 0.7–1 s, less than any next sentence takes
to voice, and left gaps of up to a second mid-reply. Held back, it costs a later start instead (~0.2 s for the
replies that open that way) and is voiced in one breath with what follows.
"""

from collections.abc import AsyncIterator

from pipecat.utils.text.base_text_aggregator import Aggregation, AggregationType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator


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
                self._held = f"{self._held} {sentence.text}".strip()
                if len(self._held) >= (self._growth * self._last if self._last else self._first_min):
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
