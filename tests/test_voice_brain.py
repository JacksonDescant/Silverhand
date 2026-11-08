import asyncio

import numpy as np
from pipecat.frames.frames import LLMTextFrame, OutputTransportMessageUrgentFrame, TTSAudioRawFrame, TTSTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext

from server.voice import omni
from server.voice.brain import BrainProcessor, last_user_text
from tests.test_hearing import PCM, hearing_saying


class FakeOmni:
    name = "fake"

    def __init__(self, events=()):
        self.events, self.calls, self.stats = list(events), [], {"prefill_ms": 1}

    def reply(self, messages, audio, *, temperature=None, response_text=None):
        self.requested_temperatures = [*getattr(self, "requested_temperatures", []), temperature]
        self.calls.append((messages, audio))
        yield from ([omni.Said(response_text)] if response_text is not None else self.events)


def brain(model=None, hearing=None, lips=None) -> BrainProcessor:
    return BrainProcessor(omni=model or FakeOmni(), hearing=hearing, stable_prefix="prefix", lips=lips)


def reply(processor: BrainProcessor, user: str, raw: str, audible: bool = True) -> None:
    """Simulate a generated reply without a model: what _respond leaves behind."""
    processor._commit_pending()
    if processor._carry:
        user = f"{processor._carry[0]} {user}"
        processor._carry = None
    processor._pending_user = (user, {})
    processor._convo.prepare(user)
    processor._pending, processor._reply, processor._reply_audible = True, [raw], audible


def respond(monkeypatch, model, text="what would you name it", lips=None) -> tuple[BrainProcessor, list]:
    """One turn through the brain stage: they say `text`, the model answers. Returns (stage, frames pushed)."""
    hearing = hearing_saying(monkeypatch, text)
    processor = brain(model, hearing, lips)
    pushed = []

    async def push(frame, direction=None):
        pushed.append(frame)

    processor.push_frame = push

    async def run():
        async for _ in hearing.run_stt(PCM):
            pass
        await processor._respond(text)

    asyncio.run(run())
    return processor, pushed


def test_last_user_text_reads_the_newest_user_message():
    context = LLMContext(messages=[{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}])
    context.add_message({"role": "user", "content": [{"type": "text", "text": "second"}, {"type": "text", "text": "part"}]})
    assert last_user_text(context) == "second part"
    assert last_user_text(LLMContext()) == ""


def test_the_model_hears_their_audio_and_history_keeps_the_transcript(monkeypatch):
    model = FakeOmni([omni.Said("Mochi"), omni.Said(", maybe.")])
    processor, pushed = respond(monkeypatch, model)
    messages, audio = model.calls[0]
    assert len(audio) == 16000
    assert messages[0] == {"role": "system", "content": "prefix"}
    assert "what would you name it" not in messages[-1]["content"]  # it hears them instead
    assert "<context>" in messages[-1]["content"]
    assert [f.text for f in pushed if isinstance(f, LLMTextFrame)] == ["Mochi", ", maybe."]
    processor.assistant_turn_stopped("Mochi, maybe.", interrupted=False)
    processor._commit_pending()
    assert processor._convo.history[0]["content"].endswith("what would you name it")
    assert processor._convo.history[1] == {"role": "assistant", "content": "Mochi, maybe."}


class FakeLips:
    """A section is ready after each stretch of her voice, and is handed out once."""

    def __init__(self):
        self.made_bytes, self.due = 0, 0

    def made(self, voiced):
        self.made_bytes = len(voiced)
        self.due += 1

    def ready(self):
        ready, self.due = [{"type": "mouth", "section": 0}] * self.due, 0
        return ready

    async def finish(self, voiced):
        return [{"type": "mouth", "section": 1}]

    async def close(self):
        self.closed = True


def test_a_voiced_reply_goes_out_as_audio_with_its_words_and_lips(monkeypatch):
    voice = np.full(2400, 0.5, np.float32)
    lips = FakeLips()
    _, pushed = respond(monkeypatch, FakeOmniVoiced([omni.Voiced(voice, "Mochi, "), omni.Voiced(voice, "maybe.")]),
                        lips=lambda: lips)
    audio = [f for f in pushed if isinstance(f, TTSAudioRawFrame)]
    assert len(audio) == 2 and audio[0].sample_rate == omni.QWEN_RATE and len(audio[0].audio) == 2 * 2400
    assert [f.text for f in pushed if isinstance(f, TTSTextFrame)] == ["Mochi,", "maybe."]
    assert lips.made_bytes == 2 * 2 * 2400
    mouths = [f.message["section"] for f in pushed if isinstance(f, OutputTransportMessageUrgentFrame)]
    assert mouths == [0, 0, 1]
    assert lips.closed


class FakeOmniVoiced(FakeOmni, omni.QwenOmni):
    """Spoken events, through the qwen path (it speaks for itself)."""

    def __init__(self, events):
        FakeOmni.__init__(self, events)


def test_finished_reply_is_committed_whole():
    b = brain()
    reply(b, "hey", "Hey. You're early.")
    b.assistant_turn_stopped("Hey. You're early.", interrupted=False)
    b._commit_pending()
    assert b._convo.history[-1] == {"role": "assistant", "content": "Hey. You're early."}


def test_interrupted_reply_keeps_only_what_was_spoken_plus_a_dash():
    b = brain()
    reply(b, "tell me a story", "Okay, so once there was a girl who lived by the sea and")
    b.assistant_turn_stopped("Okay, so once there was", interrupted=True)
    b._commit_pending()
    assert b._convo.history[-1]["content"] == "Okay, so once there was—"


def test_interrupted_before_the_aggregator_reports_falls_back_to_generated_speech():
    b = brain()
    reply(b, "hey", "Well, look who's")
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
    reply(b, "i'm thinking about getting a cat.", "Oh, nice.", audible=False)
    b._interrupted = True  # they kept talking before any of her audio played
    b.assistant_turn_stopped("", interrupted=False)
    reply(b, "but my apartment is kind of small", "Cats don't need much room.")
    b._commit_pending()
    assert [m["content"] for m in b._convo.history] == [
        "i'm thinking about getting a cat. but my apartment is kind of small",
        "Cats don't need much room.",
    ]


def test_her_tags_become_body_cues_where_they_fall_in_her_speech(monkeypatch):
    from server.voice.body import TagCueFrame

    raw = ["<emotion=wry> Fine. <gest", "ure=shrug> Whatever [smirks] you say."]
    processor, pushed = respond(monkeypatch, FakeOmni([omni.Said(piece) for piece in raw]))
    cues = [(type(f.event).__name__, f.offset) for f in pushed if isinstance(f, TagCueFrame)]
    assert cues == [("Emotion", 0), ("Body", len("Fine. "))]  # the unknown [smirks] is dropped, not cued
    assert "".join(f.text for f in pushed if isinstance(f, LLMTextFrame)) == "Fine. Whatever you say."
    processor.assistant_turn_stopped("Fine. Whatever you say.", interrupted=False)
    processor._commit_pending()
    assert processor._convo.history[-1]["content"] == "".join(raw)  # she keeps seeing her own markup


def test_with_qwen_her_tags_are_cued_but_her_words_come_with_her_voice(monkeypatch):
    from server.voice.body import TagCueFrame

    voice = np.full(2400, 0.5, np.float32)
    events = [omni.Said("Fine. <gesture=shrug>"), omni.Voiced(voice, "Fine."), omni.Said(" Whatever."),
              omni.Voiced(voice, "Whatever.")]
    _, pushed = respond(monkeypatch, FakeOmniVoiced(events))
    assert [f.offset for f in pushed if isinstance(f, TagCueFrame)] == [len("Fine. ")]
    assert not [f for f in pushed if isinstance(f, LLMTextFrame)]  # MiniCPMSpeech isn't there to voice them
    assert [f.text for f in pushed if isinstance(f, TTSTextFrame)] == ["Fine.", "Whatever."]


def test_memory_sampling_is_per_turn_and_does_not_change_model_default(tmp_path):
    from types import SimpleNamespace
    from server.memory.session import MemorySession
    from server.memory.store import MemoryStore

    async def run():
        store = MemoryStore(tmp_path / 'memory.db', 'synthetic')
        store.record('A', 'one', 'I like hiking.', 'Okay.')
        model = FakeOmniVoiced([])
        model._temperature = .7
        processor = BrainProcessor(omni=model, hearing=SimpleNamespace(take_audio=lambda: np.zeros(1600, np.float32)), stable_prefix='prefix',
                                   memory=MemorySession(store, budget_ms=500))
        async def nothing(*args, **kwargs):
            pass
        processor.push_frame = nothing
        await processor._respond('Do I enjoy hiking?')
        await processor._respond('How do stars form?')
        assert model.requested_temperatures == [.2, None]
        assert model._temperature == .7
        assert model.calls[0][0][-1]['content'].endswith('Do I enjoy hiking?')
        assert 'How do stars form?' not in model.calls[1][0][-1]['content']
    asyncio.run(run())
