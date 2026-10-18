"""Her speaking rate by WSOLA time-scale modification on the audio: `senses.speech.pace: wsola`.

MiniCPM takes no speed instruction (instructions moved delivery at random), and with the p056 voice it speaks at
~155–175 wpm. The user wanted her quicker, so each chunk is time-compressed by `senses.speech.speed` before it
plays. Since 2026-10-17 the default is `pace: mel` (token2wav.MelPace), which speeds up the codec's mel before the
vocoder: on her vocoded speech WSOLA's splices added rough, aperiodic frames (14.4% -> 17.0% of voiced frames;
docs/decisions.md row 29). This stays as the switch back.

Her voice arrives in pieces (token2wav.py), so the stretch runs on a stream: each piece gives back the audio that's
final, and the result is the same however the chunk is cut. NumPy on float32 audio at 24 kHz, a few ms per chunk.
"""

import numpy as np

RATE = 24000


class Stretch:
    """WSOLA: overlap-add 30 ms frames taken `speed` times faster than they're laid down, each nudged (±8 ms) to
    the offset that best continues the previous frame, so pitch periods line up and the pitch stays the same.

    push() a chunk's audio as it comes and get back what's final; flush() at the end of the chunk for the rest. A
    frame waits for ~50 ms of audio beyond its start, and a chunk shorter than 0.1 s isn't stretched."""

    def __init__(self, speed: float, frame_ms: int = 30, search_ms: int = 8):
        self._speed = speed
        self._n = frame_ms * RATE // 1000
        self._hop_out = self._n // 2
        self._hop_in = self._hop_out * speed
        self._tol = search_ms * RATE // 1000
        self._window = np.hanning(self._n).astype(np.float32)
        self._padded = np.zeros(self._tol, np.float32)  # the input so far, after `tol` samples of silence
        self._out = np.zeros(0, np.float32)
        self._norm = np.zeros(0, np.float32)
        self._frames = 0  # frames laid down so far
        self._prev = 0  # where in the input the last frame came from
        self._sent = 0  # output samples handed back so far

    def push(self, x: np.ndarray) -> np.ndarray:
        if self._untouched():
            return x
        self._padded = np.concatenate([self._padded, x.astype(np.float32)])
        if len(self._padded) - self._tol < RATE // 10:
            return np.zeros(0, np.float32)  # too short to stretch so far: it may stay that way
        n, tol = self._n, self._tol
        while self._frames == 0 or len(self._padded) >= max(self._target() + n + 2 * tol,
                                                             tol + self._prev + self._hop_out + n):
            self._lay()
        return self._take(self._frames * self._hop_out)

    def flush(self) -> np.ndarray:
        if self._untouched():
            return np.zeros(0, np.float32)
        x = self._padded[self._tol :]
        if len(x) < RATE // 10:
            return x
        n, tol = self._n, self._tol
        frames = int((len(x) - n) / self._hop_in) + 1
        self._padded = np.concatenate([self._padded, np.zeros(n + 2 * tol + self._hop_out, np.float32)])
        while self._frames < frames:
            self._lay()
        return self._take((frames - 1) * self._hop_out + n)

    def _untouched(self) -> bool:
        return abs(self._speed - 1.0) < 1e-3

    def _target(self) -> int:
        return int(self._frames * self._hop_in)

    def _lay(self) -> None:
        """Overlap-add the next frame."""
        n, tol, k = self._n, self._tol, self._frames
        padded, target = self._padded, self._target()
        if k == 0:
            pos = 0
        else:
            natural = padded[tol + self._prev + self._hop_out : tol + self._prev + self._hop_out + n]
            region = padded[target : target + n + 2 * tol]
            pos = target + int(np.argmax(np.correlate(region, natural, mode="valid"))) - tol
        end = k * self._hop_out + n
        if len(self._out) < end:  # grow by doubling, not per frame
            grow = max(end, 2 * len(self._out)) - len(self._out)
            self._out = np.concatenate([self._out, np.zeros(grow, np.float32)])
            self._norm = np.concatenate([self._norm, np.zeros(grow, np.float32)])
        self._out[k * self._hop_out : end] += padded[tol + pos : tol + pos + n] * self._window
        self._norm[k * self._hop_out : end] += self._window
        self._prev, self._frames = pos, k + 1

    def _take(self, upto: int) -> np.ndarray:
        """Output up to `upto`, from where the last call left off."""
        start, self._sent = self._sent, max(self._sent, upto)
        return self._out[start:upto] / np.maximum(self._norm[start:upto], 1e-3)


def stretch(x: np.ndarray, speed: float) -> np.ndarray:
    """A whole chunk at once."""
    if abs(speed - 1.0) < 1e-3 or len(x) < RATE // 10:
        return x
    stretcher = Stretch(speed)
    return np.concatenate([stretcher.push(x), stretcher.flush()])
