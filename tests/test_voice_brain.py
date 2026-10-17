from pipecat.processors.aggregators.llm_context import LLMContext

from server.brain.client import BrainClient
from server.voice.brain import BrainProcessor, last_user_text, split_unclear
from server.voice.hearing import UNCLEAR_MARKER


def brain() -> BrainProcessor:
    return BrainProcessor(client=BrainClient(), stable_prefix="prefix", keep_gpu_warm=False)


def reply(processor: BrainProcessor, user: str, raw: str, audible: bool = True) -> None:
    """Simulate a generated reply without a server: what _respond leaves behind."""
    processor._commit_pending()
    if processor._carry:
        user = f"{processor._carry[0]} {user}"
        processor._carry = None
    processor._pending_user = (user, {})
    processor._convo.prepare(user)
    processor._pending, processor._reply, processor._reply_audible = True, [raw], audible


def test_last_user_text_reads_the_newest_user_message():
    context = LLMContext(messages=[{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}])
    context.add_message({"role": "user", "content": [{"type": "text", "text": "second"}, {"type": "text", "text": "part"}]})
    assert last_user_text(context) == "second part"
    assert last_user_text(LLMContext()) == ""


def test_unclear_marker_is_stripped_and_reported():
    assert split_unclear(f"{UNCLEAR_MARKER}purple vacuum ceiling") == ("purple vacuum ceiling", True)
    assert split_unclear(f"okay {UNCLEAR_MARKER}mumble") == ("okay mumble", True)
    assert split_unclear("clear words") == ("clear words", False)


def test_finished_reply_is_committed_raw_with_tags():
    b = brain()
    reply(b, "hey", "<emotion=warm> Hey. [laugh]")
    b.assistant_turn_stopped("Hey.", interrupted=False)
    b._commit_pending()
    assert b._convo.history[-1] == {"role": "assistant", "content": "<emotion=warm> Hey. [laugh]"}


def test_interrupted_reply_keeps_only_what_was_spoken_plus_a_dash():
    b = brain()
    reply(b, "tell me a story", "<emotion=warm> Okay, so once there was a girl who lived by the sea and")
    b.assistant_turn_stopped("Okay, so once there was", interrupted=True)
    b._commit_pending()
    assert b._convo.history[-1]["content"] == "Okay, so once there was—"


def test_interrupted_before_the_aggregator_reports_falls_back_to_generated_speech():
    b = brain()
    reply(b, "hey", "<emotion=wry> Well, look who's")
    b._interrupted = True  # cancelled mid-generation
    b._commit_pending()
    assert b._convo.history[-1]["content"] == "Well, look who's—"


def test_next_turn_commits_the_previous_reply_first():
    b = brain()
    reply(b, "one", "First.")
    reply(b, "two", "Second.")
    assert [m["content"] for m in b._convo.history] == ["one", "First."]


def test_cut_off_before_speaking_merges_the_users_two_halves():
    b = brain()
    reply(b, "i'm thinking about getting a cat.", "<emotion=warm> Oh, nice.", audible=False)
    b._interrupted = True  # they kept talking before any of her audio played
    b.assistant_turn_stopped("", interrupted=False)
    reply(b, "but my apartment is kind of small", "Cats don't need much room.")
    b._commit_pending()
    assert [m["content"] for m in b._convo.history] == [
        "i'm thinking about getting a cat. but my apartment is kind of small",
        "Cats don't need much room.",
    ]
