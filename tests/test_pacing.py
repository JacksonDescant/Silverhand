import numpy as np

from server.voice.pacing import RATE, stretch


PITCH_RATE = 16000  # pitch_track's rate (it came from the tone-of-voice reader, removed 2026-10-23)


def frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    n = 1 + (len(x) - size) // hop
    return np.lib.stride_tricks.as_strided(x, (n, size), (x.strides[0] * hop, x.strides[0]))


def pitch_track(x: np.ndarray, fmin: float = 70.0, fmax: float = 500.0, threshold: float = 0.15) -> np.ndarray:
    """F0 in Hz for each voiced frame (YIN: 25 ms window, 10 ms hop). YIN takes the first lag whose normalized
    difference dips under the threshold, which avoids most octave errors."""
    w, hi = 400, int(PITCH_RATE / fmin)
    f = frames(x, w + hi, 160)
    energy = (f[:, :w] ** 2).sum(axis=1)
    f = f[energy > max(energy.max() * 10 ** (-30 / 10), 1e-8)]
    if not len(f):
        return np.zeros(0)
    n = 2 ** int(np.ceil(np.log2(w + hi)))
    # difference function d(tau) = r(0) + r_tau(0) - 2 r(tau), over the first w samples
    spec_a, spec_b = np.fft.rfft(f[:, :w], n=n, axis=1), np.fft.rfft(f, n=n, axis=1)
    r = np.fft.irfft(np.conj(spec_a) * spec_b, n=n, axis=1)[:, : hi + 1]
    sq = np.concatenate([np.zeros((len(f), 1)), np.cumsum(f ** 2, axis=1)], axis=1)
    energy_tau = sq[:, w : w + hi + 1] - sq[:, : hi + 1]
    d = sq[:, w : w + 1] + energy_tau - 2 * r
    d[:, 0] = 0
    cmnd = d[:, 1:] * np.arange(1, hi + 1) / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)
    lo = int(PITCH_RATE / fmax)
    below = cmnd[:, lo - 1 :] < threshold
    voiced = below.any(axis=1)
    first = below.argmax(axis=1)[voiced] + lo - 1
    rows = cmnd[voiced]
    # walk down to the local minimum after the first dip
    for _ in range(8):
        step = (first + 1 < hi) & (rows[np.arange(len(first)), np.minimum(first + 1, hi - 1)] < rows[np.arange(len(first)), first])
        first = first + step
    return PITCH_RATE / (first + 1)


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
