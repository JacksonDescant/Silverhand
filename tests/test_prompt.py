from datetime import datetime

from server.brain.prompt import ChangedContext, Conversation, describe_time, load_stable_prefix
from server.config import load_config, repo_path


def persona_file(tmp_path, body: str):
    path = tmp_path / "character.md"
    path.write_text(body)
    return path


def test_html_comments_are_stripped_from_persona(tmp_path):
    prefix = load_stable_prefix(persona_file(tmp_path, "<!-- note to self -->\n# Who you are\nHi."))
    assert "note to self" not in prefix
    assert prefix.startswith("# Who you are\nHi.")


def test_empty_persona_still_gets_standing_rules(tmp_path):
    prefix = load_stable_prefix(persona_file(tmp_path, "<!-- only a comment -->\n"))
    assert prefix.startswith("# How your words are used")


def test_real_persona_loads():
    prefix = load_stable_prefix(repo_path(load_config()["persona"]["character_file"]))
    assert "<!--" not in prefix and "[laugh]" in prefix
    assert "NAME is shrug, nod, shake_head, wave, or point. To wave or point at something" in prefix  # motions.yaml
    assert "{" not in prefix and "You hear them directly" in prefix


def test_system_prefix_is_byte_identical_across_turns(tmp_path):
    convo = Conversation(load_stable_prefix(persona_file(tmp_path, "# Who you are")))
    first = convo.prepare("hey", {"time": "monday morning, 9:00 am"})
    convo.commit("<emotion=warm>Hey yourself.")
    second = convo.prepare("what's up", {"time": "monday morning, 9:01 am"})
    assert first[0] == second[0]


def test_each_prompt_extends_the_previous_one_exactly(tmp_path):
    convo = Conversation("prefix")
    first = convo.prepare("hey", {"time": "t1"})
    convo.commit("Hey. [laugh]")
    second = convo.prepare("again", {"time": "t2"})
    assert second[: len(first)] == first
    assert second[len(first)] == {"role": "assistant", "content": "Hey. [laugh]"}


def test_context_block_sits_on_top_of_the_user_message():
    convo = Conversation("prefix")
    user = convo.prepare("hi there", {"time": "friday night, 11:30 pm"})[-1]
    assert user["content"] == "<context>\ntime: friday night, 11:30 pm\n</context>\nhi there"
    assert Conversation("p").prepare("hi")[-1]["content"] == "hi"


def test_describe_time():
    assert describe_time(datetime(2026, 9, 24, 21, 14)) == "Thursday evening, 9:14 pm"
    assert describe_time(datetime(2026, 9, 24, 2, 5)) == "Thursday night, 2:05 am"


def test_changed_context_only_passes_new_values():
    context = ChangedContext()
    assert context({"time": "friday evening, 9:14 pm"}, keys={"time": "friday evening"}) == {"time": "friday evening, 9:14 pm"}
    assert context({"time": "friday evening, 9:20 pm"}, keys={"time": "friday evening"}) == {}
    assert context({"time": "friday night, 10:02 pm"}, keys={"time": "friday night"}) == {"time": "friday night, 10:02 pm"}
    context.reset()
    assert context({"time": "friday night, 10:03 pm"}, keys={"time": "friday night"}) == {"time": "friday night, 10:03 pm"}
