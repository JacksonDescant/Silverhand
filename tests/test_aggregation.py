import asyncio

from server.voice.aggregation import FirstSentenceThenRestAggregator


def run(chunks: list[str]) -> list[str]:
    """Feed a reply in chunks, flush at the end, and return the TTS calls it produces."""

    async def go():
        agg, calls = FirstSentenceThenRestAggregator(), []
        for chunk in chunks:
            calls += [a.text async for a in agg.aggregate(chunk)]
        if (rest := await agg.flush()) and rest.text:
            calls.append(rest.text)
        return calls, agg

    return asyncio.run(go())[0]


def test_first_sentence_alone_then_the_rest_in_one_piece():
    assert run(["Yeah? ", "What happened. ", "Tell me ", "everything. ", "I mean it."]) == [
        "Yeah?",
        "What happened. Tell me everything. I mean it.",
    ]


def test_single_sentence_reply_comes_out_on_flush():
    assert run(["Hey there"]) == ["Hey there"]


def test_resets_between_replies():
    async def go():
        agg = FirstSentenceThenRestAggregator()
        first = [a.text async for a in agg.aggregate("One. Two. ")] + [(await agg.flush()).text]
        second = [a.text async for a in agg.aggregate("Three. Four. ")] + [(await agg.flush()).text]
        return first, second

    assert asyncio.run(go()) == (["One.", "Two."], ["Three.", "Four."])


def test_interruption_drops_held_text_and_rearms():
    async def go():
        agg = FirstSentenceThenRestAggregator()
        _ = [a async for a in agg.aggregate("First. Held back. ")]
        await agg.handle_interruption()
        return [a.text async for a in agg.aggregate("New reply. More. ")]

    assert asyncio.run(go()) == ["New reply."]
