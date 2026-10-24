import mlx.core as mx

from server.voice import omni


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
    first = prefix.cache(mx.array([[1, 2, 3, 9, 9]]), 3, prefill)
    second = prefix.cache(mx.array([[1, 2, 3, 7]]), 3, prefill)
    assert len(made) == 1 and first is not second and second[0].offset == 3
    prefix.cache(mx.array([[1, 2, 4, 7]]), 3, prefill)  # the persona changed: made again
    assert len(made) == 2


def test_system_end_is_where_the_first_turn_after_the_system_turn_starts():
    assert omni.system_end(mx.array([[5, 1, 1, 6, 5, 2, 6, 5]]), im_start=5) == 4


class CharTokenizer:
    """One token per character."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_qwens_talker_reads_her_words_without_her_tags():
    reading = omni.Reading(CharTokenizer())
    written = "<emotion=wry> Fine. <gesture=shrug> Whatever."
    for i, c in enumerate(written):
        reading.add(ord(c), final=False)
    reading.add(omni.QWEN_EOS, final=True)
    assert CharTokenizer().decode(reading.ids[:-1]) == "Fine. Whatever."
    assert reading.ids[-1] == omni.QWEN_EOS  # then its end of turn, as Qwen's own path reads it
    assert "".join(s.text for s in reading.take_raw()) == written  # the brain stage still gets her tags
    assert reading.take_raw() == []
