import asyncio

import mlx.core as mx
import numpy as np
from pipecat.frames.frames import LLMTextFrame, TTSAudioRawFrame, TTSTextFrame

from server.config import repo_path
from server.voice import minicpm, mlx_thread, omni

PCM = (np.sin(np.linspace(0, 400, 16000)) * 8000).astype(np.int16).tobytes()


async def inline(fn, *args):
    return fn(*args)


def ears(monkeypatch) -> omni.OmniEars:
    monkeypatch.setattr(mlx_thread, "run", inline)
    hearing = omni.OmniEars(ears=lambda audio: (minicpm.Heard("what would you name it", 0.2), None), engine="test",
                            unclear_below=0.5)

    async def no_metrics(*args, **kwargs):
        return None

    hearing.start_processing_metrics = hearing.stop_processing_metrics = no_metrics
    return hearing


def test_prefix_is_the_persona_and_plain_speech_rules_without_tags():
    prefix = omni.load_omni_prefix(repo_path("persona/character.md"))
    assert "<!--" not in prefix
    assert "You're speaking out loud" in prefix
    assert "<gesture=" not in prefix and "[laugh]" not in prefix


def test_ears_keep_the_audio_and_never_mark_it_unclear(monkeypatch):
    hearing = ears(monkeypatch)

    async def hear_twice():
        return [f.text for pcm in (PCM, PCM) async for f in hearing.run_stt(pcm)]

    assert asyncio.run(hear_twice()) == ["what would you name it"] * 2  # confidence 0.2, yet not marked
    audio = hearing.take_audio()
    assert audio.dtype == np.float32 and len(audio) == 2 * 16000  # both utterances of the turn
    assert hearing.take_audio() is None


class FakeCache:
    def __init__(self):
        self.keys = self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        self.keys, self.values = keys, values
        self.offset = keys.shape[-2]
        return keys, values


def test_prefix_kv_is_made_once_and_copied_into_each_turn():
    made = []

    def prefill(cache):
        made.append(1)
        for layer in cache:
            layer.update_and_fetch(mx.ones((1, 1, 3, 2)), mx.zeros((1, 1, 3, 2)))

    prefix = omni.PrefixKV(lambda: [FakeCache(), FakeCache()])
    ids = mx.array([[1, 2, 3, 9, 9]])
    first = prefix.cache(ids, 3, prefill)
    second = prefix.cache(mx.array([[1, 2, 3, 7]]), 3, prefill)
    assert len(made) == 1 and first is not second and second[0].offset == 3
    prefix.cache(mx.array([[1, 2, 4, 7]]), 3, prefill)  # the persona changed: made again
    assert len(made) == 2


def test_system_end_is_where_the_first_turn_after_the_system_turn_starts():
    assert omni.system_end(mx.array([[5, 1, 1, 6, 5, 2, 6, 5]]), im_start=5) == 4


class FakeOmni:
    name = "fake"

    def __init__(self, events):
        self.events, self.calls, self.stats = events, [], {"prefill_ms": 1}

    def reply(self, messages, audio):
        self.calls.append((messages, audio))
        yield from self.events


def respond(monkeypatch, events, text="what would you name it"):
    """Run one turn through OmniProcessor with a fake model. Returns (processor, model, frames pushed)."""
    hearing = ears(monkeypatch)
    model = FakeOmni(events)
    processor = omni.OmniProcessor(omni=model, ears=hearing, stable_prefix="persona")
    pushed = []

    async def push(frame, direction=None):
        pushed.append(frame)

    processor.push_frame = push

    async def run():
        async for _ in hearing.run_stt(PCM):
            pass
        await processor._respond(text)

    asyncio.run(run())
    return processor, model, pushed


def test_the_model_hears_their_audio_and_history_keeps_the_transcript(monkeypatch):
    processor, model, pushed = respond(monkeypatch, [omni.Said("Mochi"), omni.Said(", maybe.")])
    messages, audio = model.calls[0]
    assert len(audio) == 16000
    assert messages[0] == {"role": "system", "content": "persona"}
    assert "what would you name it" not in messages[-1]["content"]  # it hears them instead
    assert "<context>" in messages[-1]["content"]
    assert [f.text for f in pushed if isinstance(f, LLMTextFrame)] == ["Mochi", ", maybe."]
    processor.assistant_turn_stopped("Mochi, maybe.", interrupted=False)
    processor._commit_pending()
    assert processor._convo.history[0]["content"].endswith("what would you name it")
    assert processor._convo.history[1] == {"role": "assistant", "content": "Mochi, maybe."}


def test_a_voiced_reply_goes_out_as_audio_with_its_words(monkeypatch):
    voice = np.full(2400, 0.5, np.float32)
    _, _, pushed = respond(monkeypatch, [omni.Voiced(voice, "Mochi, "), omni.Voiced(voice, "maybe.")])
    audio = [f for f in pushed if isinstance(f, TTSAudioRawFrame)]
    assert len(audio) == 2 and audio[0].sample_rate == omni.QWEN_RATE and len(audio[0].audio) == 2 * 2400
    assert [f.text for f in pushed if isinstance(f, TTSTextFrame)] == ["Mochi,", "maybe."]
