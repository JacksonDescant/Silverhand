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
