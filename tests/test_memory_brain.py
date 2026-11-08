import asyncio

from server.memory.session import MemorySession
from server.memory.store import MemoryStore
from server.voice import omni
from server.voice.brain import BrainProcessor


class SilentHearing:
    def take_audio(self):
        return None


class FakeModel:
    name = "fake"
    stats = {"prefill_ms": 1}

    def __init__(self):
        self.calls = []

    def reply(self, messages, audio):
        self.calls.append(messages)
        yield omni.Said("Okay.")


def processor(store):
    model = FakeModel()
    brain = BrainProcessor(omni=model, hearing=SilentHearing(), stable_prefix="unchanged persona",
                           memory=MemorySession(store, budget_ms=500))
    async def push(*args, **kwargs):
        pass
    brain.push_frame = push
    brain.session.write = lambda *args: None
    return brain, model


def test_completed_voice_turn_is_recalled_in_a_fresh_brain_session(tmp_path):
    async def run():
        store = MemoryStore(tmp_path / "memory.db")
        first, _ = processor(store)
        await first._respond("I live in Austin.")
        first.assistant_turn_stopped("Okay.", False)
        await first.close_memory()
        second, model = processor(MemoryStore(store.path))
        await second._respond("Where am I based?")
        assert "Austin" in model.calls[-1][-1]["content"]
        assert model.calls[-1][0]["content"] == "unchanged persona"
        assert len(second._convo.history) == 0  # retrieved from disk, not the first session's context
    asyncio.run(run())


def test_forgetting_clears_recalled_blocks_from_current_prompt_history(tmp_path):
    async def run():
        store = MemoryStore(tmp_path / "memory.db")
        store.record("A", "one", "I live in Austin.", "Okay.")
        brain, model = processor(store)
        await brain._respond("Where do I live?")
        brain.assistant_turn_stopped("Austin.", False)
        await brain.close_memory()
        await brain._respond("Forget everything.")
        prompt = str(brain._pending_user)
        assert "Austin" not in prompt
        assert "deletion has completed" in prompt
        assert store.list() == [] and store.list("episodes") == []
        assert brain._convo.stable_prefix == "unchanged persona"
    asyncio.run(run())


def test_deletion_confirmation_comes_from_actual_control_result(tmp_path):
    async def run(fail):
        from pipecat.frames.frames import LLMTextFrame
        store = MemoryStore(tmp_path / ('failed.db' if fail else 'success.db'))
        store.record('A', 'one', 'I like hiking.', 'Okay.')
        if fail:
            def broken(_):
                raise OSError('synthetic deletion failure')
            store.forget = broken
        brain, model = processor(store)
        pushed = []
        async def capture(frame, *args, **kwargs):
            pushed.append(frame)
        brain.push_frame = capture
        await brain._respond('Forget hiking.')
        spoken = ''.join(f.text for f in pushed if isinstance(f, LLMTextFrame))
        assert ('couldn\'t delete' in spoken) if fail else ('cleared those saved memories' in spoken)
        assert not model.calls  # the language model cannot refuse a completed control operation
        assert bool(store.list()) == fail
    asyncio.run(run(False))
    asyncio.run(run(True))
