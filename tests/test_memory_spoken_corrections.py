import pytest

from server.memory.learning import facts_from
from server.memory.store import MemoryStore


@pytest.mark.parametrize("correction", ["Actually I dislike hiking.", "Actually, I don't like hiking anymore.",
                                        "Correction: I dislike hiking."])
def test_spoken_correction_supersedes_the_saved_preference(tmp_path, correction):
    store = MemoryStore(tmp_path / "memory.db", "synthetic")
    store.record("first", "one", "I love hiking.", "Noted.")
    store.record("second", "two", correction, "Understood.")
    results = store.search("hiking")
    assert [f["text"] for f in results["facts"]] == ["The user dislikes hiking."]
    assert all(e["heard"] != "I love hiking." for e in results["episodes"])


@pytest.mark.parametrize("text", ["Actually, do I like hiking?", "Actually I might like hiking."])
def test_correction_marker_does_not_turn_a_question_or_hypothetical_into_a_fact(text):
    assert facts_from(text) == []


def test_recall_context_does_not_repeat_assistant_assumptions(tmp_path):
    import asyncio
    from server.memory.session import MemorySession
    store = MemoryStore(tmp_path / 'memory.db', 'synthetic')
    store.record('A', 'one', 'Do I enjoy hiking?', 'You love hiking, especially mountain trails.')
    store.record('B', 'two', 'Actually I dislike hiking.', 'Understood.')
    context = asyncio.run(MemorySession(store, budget_ms=500).context('Do I enjoy hiking?'))
    assert 'The user dislikes hiking.' in context
    assert 'mountain trails' not in context
    assert 'You love hiking' not in context


def test_forget_removes_all_pages_and_other_profile_is_untouched(tmp_path):
    store = MemoryStore(tmp_path / 'memory.db', 'synthetic')
    other = MemoryStore(store.path, 'other')
    for n in range(45):
        store.record('A', str(n), f'Hiking trip number {n} was memorable.', 'Okay.')
    other.record('B', 'one', 'Hiking is fun.', 'Okay.')
    assert store.forget('hiking') == 45
    assert store.list('episodes') == []
    assert len(other.list('episodes')) == 1


def test_forget_fact_key_also_removes_old_recall_answers(tmp_path):
    store = MemoryStore(tmp_path / 'memory.db', 'synthetic')
    store.record('A', 'one', 'I live in Austin.', 'Okay.')
    store.record('B', 'two', 'Where do I live?', 'Austin.')
    store.record('C', 'three', 'I like tea.', 'Okay.')
    store.forget('residence')
    assert 'Austin' not in str(store.export())
    assert 'tea' in str(store.export())


def test_correction_reply_does_not_receive_stale_value_or_persist_early(tmp_path):
    import asyncio
    from server.memory.session import MemorySession
    store = MemoryStore(tmp_path / 'memory.db', 'synthetic')
    store.record('A', 'one', 'I love hiking.', 'Okay.')
    context = asyncio.run(MemorySession(store, budget_ms=500).context('Actually I dislike hiking.'))
    assert 'The user likes hiking.' not in context
    assert store.list()[0]['text'] == 'The user likes hiking.'  # acknowledgement is not committed yet


def test_first_time_detail_is_not_presented_as_saved_history(tmp_path):
    import asyncio
    from server.memory.session import EMPTY, MemorySession
    store = MemoryStore(tmp_path / 'memory.db', 'synthetic')
    context = asyncio.run(MemorySession(store, budget_ms=500).context('Please remember that I enjoy hiking.'))
    assert context == EMPTY
    assert store.list() == []


def test_historical_question_is_labelled_as_a_question(tmp_path):
    import asyncio
    from server.memory.session import MemorySession
    store = MemoryStore(tmp_path / 'memory.db', 'synthetic')
    store.record('A', 'one', 'Have I been to Kyoto?', 'I do not know.')
    context = asyncio.run(MemorySession(store, budget_ms=500).context('Kyoto'))
    assert 'past_user_question' in context
    assert 'saved_user_statement' not in context
