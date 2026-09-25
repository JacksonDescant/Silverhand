"""How a reply is split into TTS calls: the first sentence alone, then the rest of the reply in one piece.

Pipecat's default synthesizes every sentence separately. Each call starts cold from the reference clip, so
the intonation resets at every full stop and she sounds like she's reading lines. Two calls per reply keep
most of the flow:
- The first sentence is released as soon as it ends, so the first audio isn't delayed.
- Everything after it is held until the reply is complete, then synthesized as one utterance.

The brain generates at ~70 tok/s, so the rest of the reply is usually done before the first sentence has
finished playing. Holding it back doesn't open a gap.
"""

from collections.abc import AsyncIterator

from pipecat.utils.text.base_text_aggregator import Aggregation
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator


class FirstSentenceThenRestAggregator(SimpleTextAggregator):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._first_released = False

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        for char in text:
            self._text += char
            if not self._first_released and (sentence := await self._check_sentence_with_lookahead(char)):
                self._first_released = True
                yield sentence

    async def flush(self) -> Aggregation | None:
        self._first_released = False
        return await super().flush()

    async def handle_interruption(self):
        self._first_released = False
        await super().handle_interruption()

    async def reset(self):
        self._first_released = False
        await super().reset()
