import numpy as np
from scripts.source_lip_timing import RATE, locate


def test_source_audio_finds_its_received_position_with_noise():
    rng = np.random.default_rng(8)
    source = rng.normal(0, .1, RATE // 2)
    received = rng.normal(0, .001, 3 * RATE)
    received[RATE:RATE + len(source)] += source
    at, similarity = locate(source, received)
    assert abs(at - 1) < .001 and similarity > .99


def test_repeated_waveform_is_ambiguous_and_not_counted_as_verified():
    source = np.random.default_rng(7).normal(0, .1, RATE // 2)
    received = np.zeros(3 * RATE)
    received[:len(source)] = source
    received[RATE:RATE + len(source)] = source
    assert locate(source, received) is None
    assert locate(np.zeros(100), received) is None
