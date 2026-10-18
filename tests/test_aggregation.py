import asyncio

from server.voice.aggregation import GrowingChunkAggregator


def run(chunks: list[str], growth: float = 3.0, first_min: int = 15) -> list[str]:
    """Feed a reply in chunks, flush at the end, and return the speech calls it produces."""

    async def go():
        agg, calls = GrowingChunkAggregator(growth=growth, first_min=first_min), []
        for chunk in chunks:
            calls += [a.text async for a in agg.aggregate(chunk)]
        if (rest := await agg.flush()) and rest.text:
            calls.append(rest.text)
        return calls

    return asyncio.run(go())


def test_first_sentence_alone_then_chunks_that_grow():
    reply = ["Oh, you made it. ", "Good. ", "I was starting to think you'd forgotten me. ", "Anyway. ", "Sit down, tell me."]
    assert run(reply) == [
        "Oh, you made it.",
        "Good. I was starting to think you'd forgotten me.",  # >= 3x "Oh, you made it."
        "Anyway. Sit down, tell me.",  # the rest, on flush
    ]


def test_a_long_first_sentence_holds_the_rest_together():
    reply = ["Okay, so that is genuinely the strangest thing I've heard all week. ", "Why? ", "Tell me."]
    assert run(reply) == ["Okay, so that is genuinely the strangest thing I've heard all week.", "Why? Tell me."]


def test_a_short_opener_waits_for_the_next_sentence():
    # alone, "I don't know." plays in ~1 s, and the long sentence after it takes longer than that to voice
    reply = ["I don't know. ", "Something weird. ", "Toast? ", "Or maybe something way too formal, like Arthur."]
    assert run(reply) == [
        "I don't know. Something weird.",
        "Toast? Or maybe something way too formal, like Arthur.",
    ]


def test_short_sentences_gather_until_the_opener_is_long_enough():
    assert run(["Hm. ", "Yeah. ", "No, wait. ", "I take that back, it's actually kind of nice."]) == [
        "Hm. Yeah. No, wait.",
        "I take that back, it's actually kind of nice.",
    ]


def test_a_reply_of_short_sentences_comes_out_on_flush():
    assert run(["Hm. ", "Yeah."]) == ["Hm. Yeah."]


def test_single_sentence_reply_comes_out_on_flush():
    assert run(["Hey there"]) == ["Hey there"]


def test_first_min_zero_releases_the_first_sentence_at_once():
    assert run(["Hey. ", "You made it. ", "Sit down."], first_min=0) == ["Hey.", "You made it.", "Sit down."]


def test_resets_between_replies():
    async def go():
        agg = GrowingChunkAggregator()
        replies = []
        for text in ("The first reply starts here. Then it ends. ", "Here is the second one. Short end. "):
            replies.append([a.text async for a in agg.aggregate(text)] + [(await agg.flush()).text])
        return replies

    assert asyncio.run(go()) == [["The first reply starts here.", "Then it ends."],
                                 ["Here is the second one.", "Short end."]]


def test_interruption_drops_held_text_and_rearms():
    async def go():
        agg = GrowingChunkAggregator()
        _ = [a async for a in agg.aggregate("That was the first thing. Held back. ")]
        await agg.handle_interruption()
        return [a.text async for a in agg.aggregate("A new reply starts. More. ")]

    assert asyncio.run(go()) == ["A new reply starts."]


def test_an_ellipsis_stays_whole():
    assert run(["Not that I mind, it's just", "... interesting."], first_min=0) == ["Not that I mind, it's just... interesting."]
    assert run(["I don't know. Something simple. Like... Goose?"]) == ["I don't know. Something simple.", "Like... Goose?"]
    assert run(["Wait... what?"]) == ["Wait... what?"]
