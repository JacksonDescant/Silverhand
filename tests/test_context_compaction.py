import asyncio
import pytest
from server.brain.prompt import Conversation
from server.memory.session import MemorySession
from server.memory.store import MemoryStore
from tests.test_memory_brain import processor


def test_time_size_and_archive_gate_preserve_recent_turns():
    c = Conversation('stable', max_turns=100, keep_turns=2, compact_interval_secs=180)
    for i in range(5):
        c.prepare(f'user {i}', {'room':'floor_1, couch_1'}); c.commit(f'answer {i}')
    now = c._compacted_at + 181
    assert c.needs_compaction(now)
    assert c.compact(archive_confirmed=False, now=now) == 0
    assert c.compact(archive_confirmed=True, now=now) == 3
    assert [m['content'] for m in c.history if m['role']=='assistant'] == ['answer 3','answer 4']
    assert 'user 0' in c.reminder() and 'answer 0' not in c.reminder()
    assert c.stable_prefix == 'stable'
    c.reset(); assert not c.reminder() and not c.history


def test_long_dialogue_archive_retrieval_and_room_survive_compaction(tmp_path):
    async def run():
        store = MemoryStore(tmp_path/'memory.db')
        brain, model = processor(store)
        brain._convo = Conversation('unchanged persona', max_turns=4, keep_turns=2, max_chars=3000)
        brain._body_context = lambda: ({'room':'floor_1, couch_1'}, {})
        inputs = ['My badge code is copper37.'] + [f'Topic number {i} is interesting.' for i in range(25)]
        for text in inputs:
            await brain._respond(text)
            brain.assistant_turn_stopped('Okay.', False)
        await brain.close_memory()
        assert brain._convo.compactions >= 5
        assert len(store.list('episodes')) == len(inputs)
        assert len(brain._convo.history) <= 8
        assert any('room: floor_1, couch_1' in call[-1]['content'] for call in model.calls[5:])
        await brain._respond('What is my badge code?')
        assert 'copper37' in str(model.calls[-1])
        await brain._respond('Forget everything.')
        assert 'copper37' not in str(brain._pending_user) and not brain._convo.reminder()
    asyncio.run(run())


def test_archive_failure_prevents_eviction(tmp_path):
    async def run():
        store = MemoryStore(tmp_path/'memory.db')
        def broken(*args): raise OSError('synthetic write failure')
        store.record = broken
        brain, _ = processor(store)
        brain._convo = Conversation('stable', max_turns=2, keep_turns=1)
        for i in range(5):
            await brain._respond(f'Turn {i}.'); brain.assistant_turn_stopped('Okay.', False)
        await brain.close_memory()
        assert brain._convo.compactions == 0 and len(brain._convo.history) > 4
        assert brain._memory.archive_failed
    asyncio.run(run())


def test_archive_does_not_silently_truncate_long_user_statements(tmp_path):
    s=MemoryStore(tmp_path/'memory.db')
    text='word '*3000+'pinecone marker'
    s.record('A','one',text,'Okay.')
    assert s.list('episodes')[0]['heard'] == text
    assert s.search('pinecone')['episodes']
