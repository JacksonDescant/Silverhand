import base64

import numpy as np
import pytest

from server.voice import mouth
from server.voice.mouth import Phone

SYMBOLS = ["[PAD]", "|", "m", "u", "t", "ɑ", "f", "aɪ"]
B, W = 0, 1  # blank, word boundary


def sym(*names):
    return np.array([SYMBOLS.index(n) for n in names])


def column(shape):
    return mouth.SHAPES.index(shape)


def test_every_frame_goes_to_its_nearest_sound_except_real_pauses():
    # m, a blank, u ... then a long quiet stretch, then t
    best = np.array([2, B, B, 3, 3, B, B, B, B, B, B, 4])
    phones = mouth.segment(best, SYMBOLS)
    assert [p.symbol for p in phones] == ["m", "u", "t"]
    assert phones[0].start == 0 and phones[0].end == phones[1].start  # no gap inside the word
    assert phones[-1].end == pytest.approx(12 * mouth.FRAME)
    pause = np.zeros(12, dtype=bool)
    pause[6:10] = True
    paused = mouth.segment(best, SYMBOLS, pause)
    assert paused[1].end == pytest.approx(6 * mouth.FRAME) and paused[2].start == pytest.approx(10 * mouth.FRAME)


def test_repeated_sounds_split_by_a_blank_are_two_sounds():
    phones = mouth.segment(np.array([5, B, 5, W, 2]), SYMBOLS)
    assert [p.symbol for p in phones] == ["ɑ", "ɑ", "m"]


def test_pauses_are_quiet_stretches_long_enough_to_not_be_a_closure():
    rate = 16000
    loud = 0.3 * np.sin(np.arange(rate // 2) / 3)
    short_gap = np.zeros(int(0.04 * rate))  # a stop's closure
    long_gap = np.zeros(int(0.2 * rate))  # a pause
    audio = np.concatenate([loud, short_gap, loud, long_gap, loud])
    pause = mouth.pauses(audio, rate)
    frame = lambda s: int(s / mouth.FRAME)
    assert not pause[frame(0.51)]
    assert pause[frame(1.1)]


def test_onsets_are_where_sound_starts_after_quiet():
    rate = 24000
    burst = 0.3 * np.sin(np.arange(int(0.4 * rate)) / 3)
    audio = np.concatenate([np.zeros(int(0.1 * rate)), burst, np.zeros(int(0.3 * rate)), burst,
                            np.zeros(int(0.05 * rate)), burst])
    found = mouth.onsets(audio, rate)
    assert found == pytest.approx([0.1, 0.8], abs=0.011)  # the 50 ms gap is too short to hear as a new start


def test_diphthongs_move_between_two_visemes_and_pauses_rest():
    spans = mouth.visemes([Phone("m", 0.0, 0.1), Phone("aɪ", 0.1, 0.3), Phone("t", 0.5, 0.6)])
    assert [v for v, _, _ in spans] == ["PP", "AA", "I", "rest", "DD"]
    assert spans[1][2] == pytest.approx(0.2)
    assert mouth.visemes([Phone("?", 0, 0.1)])[0][0] == "AH"


def test_lips_close_fully_on_m_and_round_ahead_of_oo():
    phones = [Phone("ɑ", 0.0, 0.2), Phone("m", 0.2, 0.3), Phone("ɑ", 0.3, 0.5), Phone("t", 0.5, 0.6),
              Phone("u", 0.6, 0.8)]
    w = mouth.curves(phones, 0.9, fps=100, lead=0.0)
    at = lambda t: int(round(t * 100))
    assert w[at(0.25), column("jawOpen")] <= 0.03 + 1e-9 and w[at(0.25), column("mouthPress")] >= 0.45
    assert w[at(0.1), column("jawOpen")] > 0.4  # wide open on "ah"
    assert w[at(0.55), column("mouthPucker")] > 0.15  # rounding for "oo" has started during the t
    assert w[at(0.3), column("mouthPucker")] < 0.05  # but not back at the m
    assert w[at(0.7), column("mouthPucker")] > 0.45


def test_the_mouth_leads_the_sound():
    phones = [Phone("ɑ", 0.2, 0.4)]
    early = mouth.curves(phones, 0.6, fps=100, lead=0.05)
    late = mouth.curves(phones, 0.6, fps=100, lead=0.0)
    jaw = column("jawOpen")
    assert np.argmax(early[:, jaw] > 0.3) < np.argmax(late[:, jaw] > 0.3)


def test_weights_encode_as_bytes_frame_after_frame():
    w = np.zeros((2, len(mouth.SHAPES)))
    w[1, 0] = 1.0
    raw = base64.b64decode(mouth.encode(w))
    assert len(raw) == 2 * len(mouth.SHAPES) and raw[len(mouth.SHAPES)] == 255 and raw[0] == 0


def test_every_viseme_has_a_target_and_a_dominance():
    named = {v for v in mouth.VISEME_OF.values() if isinstance(v, str)}
    named |= {v for pair in mouth.VISEME_OF.values() if isinstance(pair, tuple) for v in pair}
    assert named <= set(mouth.TARGETS) and set(mouth.TARGETS) == set(mouth.DOMINANCE)
