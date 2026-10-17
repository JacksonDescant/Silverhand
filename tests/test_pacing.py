import numpy as np

from server.voice.pacing import RATE, stretch
from server.voice.tone import pitch_track


def tone(hz: float, seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    return (0.3 * np.sin(2 * np.pi * hz * t) + 0.1 * np.sin(2 * np.pi * 2 * hz * t)).astype(np.float32)


def test_faster_by_the_asked_speed_with_the_same_pitch():
    import soxr

    x = tone(200)
    for speed in (1.15, 1.3, 1.5):
        y = stretch(x, speed)
        assert abs(len(x) / len(y) - speed) < 0.02
        assert abs(np.median(pitch_track(soxr.resample(y, RATE, 16000))) - 200) < 4


def test_speed_one_is_untouched():
    x = tone(220)
    assert stretch(x, 1.0) is x


def test_streamed_in_pieces_is_the_same_as_all_at_once():
    import itertools

    from server.voice.pacing import Stretch

    rng = np.random.default_rng(1)
    x = (tone(180, 3.0) + 0.05 * rng.standard_normal(RATE * 3)).astype(np.float32)
    for speed in (1.2, 1.45):
        stretcher = Stretch(speed)
        cuts = [0, *sorted(rng.integers(0, len(x), 8)), len(x)]
        pieces = [stretcher.push(x[a:b]) for a, b in itertools.pairwise(cuts)] + [stretcher.flush()]
        assert np.array_equal(np.concatenate(pieces), stretch(x, speed))
    short = Stretch(1.2)  # under 0.1 s: left as it is, as stretch() leaves it
    assert len(short.push(x[:1000])) == 0 and np.array_equal(short.flush(), x[:1000])
