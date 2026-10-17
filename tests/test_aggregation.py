import asyncio

from server.voice.aggregation import GrowingChunkAggregator


def run(chunks: list[str], growth: float = 3.0) -> list[str]:
    """Feed a reply in chunks, flush at the end, and return the speech calls it produces."""

    async def go():
        agg, calls = GrowingChunkAggregator(growth=growth), []
        for chunk in chunks:
            calls += [a.text async for a in agg.aggregate(chunk)]
        if (rest := await agg.flush()) and rest.text:
            calls.append(rest.text)
        return calls

    return asyncio.run(go())


def test_first_sentence_alone_then_chunks_that_grow():
    reply = ["Hey. ", "You made it. ", "I was starting to think you'd forgotten. ", "Anyway. ", "Sit down, tell me about it."]
    assert run(reply) == [
        "Hey.",
        "You made it.",  # >= 3x "Hey."
        "I was starting to think you'd forgotten.",  # >= 3x "You made it."
        "Anyway. Sit down, tell me about it.",  # the rest, on flush
    ]


def test_a_long_first_sentence_holds_the_rest_together():
    reply = ["Okay, so that is genuinely the strangest thing I've heard all week. ", "Why? ", "Tell me."]
    assert run(reply) == ["Okay, so that is genuinely the strangest thing I've heard all week.", "Why? Tell me."]


def test_single_sentence_reply_comes_out_on_flush():
    assert run(["Hey there"]) == ["Hey there"]


def test_resets_between_replies():
    async def go():
        agg = GrowingChunkAggregator()
        first = [a.text async for a in agg.aggregate("One. Two. ")] + [(await agg.flush()).text]
        second = [a.text async for a in agg.aggregate("Three. Four. ")] + [(await agg.flush()).text]
        return first, second

    assert asyncio.run(go()) == (["One.", "Two."], ["Three.", "Four."])


def test_interruption_drops_held_text_and_rearms():
    async def go():
        agg = GrowingChunkAggregator()
        _ = [a async for a in agg.aggregate("First. Held back. ")]
        await agg.handle_interruption()
        return [a.text async for a in agg.aggregate("New reply. More. ")]

    assert asyncio.run(go()) == ["New reply."]
