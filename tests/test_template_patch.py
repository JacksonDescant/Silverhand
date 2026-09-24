import shutil

import pytest

from server.brain.prompt import Conversation
from server.brain.template_patch import ensure_cache_consistent_template
from server.config import brain_profile, local_model_path

MODEL_DIR = local_model_path(brain_profile("fast")["model"])
needs_model = pytest.mark.skipif(not (MODEL_DIR / "chat_template.jinja").exists(), reason="model not downloaded")


def patched_copy(tmp_path):
    for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy(MODEL_DIR / name, tmp_path / name)
    original = MODEL_DIR / "chat_template.original.jinja"
    if original.exists():  # start from the pristine template even if the live copy is already patched
        shutil.copy(original, tmp_path / "chat_template.jinja")
    return tmp_path


@needs_model
def test_patch_is_idempotent(tmp_path):
    model = patched_copy(tmp_path)
    assert ensure_cache_consistent_template(model) == "patched"
    assert ensure_cache_consistent_template(model) == "already patched"
    assert (model / "chat_template.original.jinja").exists()


@needs_model
def test_each_rendered_prompt_is_an_exact_prefix_of_the_next(tmp_path):
    from transformers import AutoTokenizer

    model = patched_copy(tmp_path)
    ensure_cache_consistent_template(model)
    template = (model / "chat_template.jinja").read_text()
    tokenizer = AutoTokenizer.from_pretrained(model)

    convo = Conversation("stable prefix")
    rendered = []
    for user, reply in [("hey", "<emotion=wry> Hey. [laugh]"), ("long day", "Yeah?"), ("yeah", "Sit down.")]:
        messages = convo.prepare(user, {"time": "now"})
        rendered.append(
            tokenizer.apply_chat_template(
                messages, chat_template=template, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )
        convo.commit(reply)
    assert all(later.startswith(earlier) for earlier, later in zip(rendered, rendered[1:]))
