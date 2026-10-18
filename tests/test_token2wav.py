"""The streamed codec's bookkeeping, with stand-ins for the models (the models themselves are checked against a
one-shot decode by hand: docs/decisions.md row 27)."""

import mlx.core as mx
import numpy as np
import pytest

from server.voice import token2wav
from server.voice.token2wav import FRAME, StreamingToken2Wav, _Vocoder


class FakeHiFT:
    """A vocoder that plays each mel frame's first value for a frame's worth of samples, plus the source."""

    class m_source:
        class l_sin_gen:
            harmonic_num, sampling_rate, voiced_threshold, sine_amp, noise_std = 8, 24000, 10, 0.0, 0.0

        @staticmethod
        def l_linear(x):
            return x[..., :1] * 0

    @staticmethod
    def f0_predictor(mel):
        return mx.zeros((1, mel.shape[2]))

    @staticmethod
    def decode(x, s):
        assert s.shape[2] == x.shape[2] * FRAME  # the source covers every frame, cached part included
        return mx.repeat(x[:, 0, :], FRAME, axis=1) + s[:, 0, :]


def fade(overlap):
    f = np.sin(np.linspace(0, np.pi / 2, overlap * FRAME, dtype=np.float32)) ** 2
    return mx.array(f), mx.array(1 - f)


def test_vocoder_windows_add_up_to_the_whole():
    mel = mx.array(np.random.default_rng(0).standard_normal((1, 80, 90)).astype(np.float32))
    whole = np.array(FakeHiFT.decode(mel, mx.zeros((1, 1, 90 * FRAME)))).reshape(-1)
    vocoder = _Vocoder(FakeHiFT, 8, *fade(8))
    pieces = [vocoder.push(mel[:, :, a:b], last=b == 90) for a, b in ((0, 24), (24, 74), (74, 90))]
    assert [len(p) for p in pieces] == [16 * FRAME, 50 * FRAME, 24 * FRAME]  # the last 8 frames wait a window
    assert np.allclose(np.concatenate(pieces), whole, atol=1e-6)


def test_vocoder_finish_gives_back_the_held_tail():
    mel = mx.ones((1, 80, 30))
    vocoder = _Vocoder(FakeHiFT, 8, *fade(8))
    assert len(vocoder.push(mel, last=False)) == 22 * FRAME
    assert len(vocoder.finish()) == 8 * FRAME
    assert len(vocoder.finish()) == 0


class Pulled:
    """Speech tokens that remember how many have been taken."""

    def __init__(self, n):
        self.n, self.taken = n, 0

    def __iter__(self):
        for i in range(self.n):
            self.taken += 1
            yield i


@pytest.fixture
def codec(monkeypatch):
    """StreamingToken2Wav with the flow model and vocoder stubbed out: a window's 'mel' is its token indices."""
    windows = []

    def window_mel(self, said, start, end, spoken):
        windows.append((start, end, len(said)))
        return list(range(start, end)), spoken

    class Vocoder:
        def __init__(self, *args):
            pass

        def push(self, mel, last):
            return np.array(mel, np.float32)

        def finish(self):
            return np.zeros(0, np.float32)

    monkeypatch.setattr(StreamingToken2Wav, "_window_mel", window_mel)
    monkeypatch.setattr(token2wav, "_Vocoder", Vocoder)
    stream = object.__new__(StreamingToken2Wav)
    stream._first, stream._window, stream._lookahead = 20, 25, 3
    stream._hift = stream._fade_in = stream._fade_out = None
    stream._overlap = 8
    return stream, windows


def test_first_window_needs_only_its_tokens_and_the_lookahead(codec):
    stream, windows = codec
    tokens = Pulled(100)
    pieces = stream.stream(tokens)
    assert list(next(pieces)) == list(range(20))
    assert tokens.taken == 23
    rest = np.concatenate(list(pieces))
    assert list(rest) == list(range(20, 100))  # every token decoded once, in order
    assert [(a, b) for a, b, _ in windows] == [(0, 20), (20, 45), (45, 70), (70, 95), (95, 100)]
    assert all(seen >= min(b + 3, 100) for _, b, seen in windows)  # each window saw its lookahead


def test_short_and_empty_streams(codec):
    stream, _ = codec
    assert [list(p) for p in stream.stream(Pulled(5))] == [list(range(5))]
    assert list(stream.stream(Pulled(0))) == []


def test_mel_pace_streamed_is_the_same_as_all_at_once():
    import itertools

    from server.voice.token2wav import MelPace

    rng = np.random.default_rng(3)
    mel = mx.array(rng.standard_normal((1, 80, 137)).astype(np.float32))
    whole = MelPace(1.2).push(mel, last=True)
    assert whole.shape[2] == int(137 / 1.2)  # CosyVoice's length: int(n / speed)
    for _ in range(5):
        cuts = sorted({0, 137, *rng.integers(1, 136, 4).tolist()})
        pace = MelPace(1.2)
        parts = [pace.push(mel[:, :, a:b], last=b == 137) for a, b in itertools.pairwise(cuts)]
        assert mx.array_equal(mx.concatenate(parts, axis=2), whole)
    assert MelPace(1.0).push(mel, last=False) is mel
