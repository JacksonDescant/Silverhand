"""Her speaking rate: MiniCPM's speech made faster without changing its pitch (WSOLA time-scale modification).

MiniCPM takes no speed instruction (instructions moved delivery at random), and with the p056 voice it speaks at
~155–175 wpm. The user wanted her quicker, so each chunk is time-compressed by `senses.speech.speed` before it
plays. NumPy on float32 audio at 24 kHz, a few ms per chunk.
"""

import numpy as np

RATE = 24000


def stretch(x: np.ndarray, speed: float, frame_ms: int = 30, search_ms: int = 8) -> np.ndarray:
    """WSOLA: overlap-add 30 ms frames taken `speed` times faster than they're laid down, each nudged (±8 ms) to
    the offset that best continues the previous frame, so pitch periods line up and the pitch stays the same."""
    if abs(speed - 1.0) < 1e-3 or len(x) < RATE // 10:
        return x
    n = frame_ms * RATE // 1000
    hop_out = n // 2
    hop_in = hop_out * speed
    tol = search_ms * RATE // 1000
    window = np.hanning(n).astype(np.float32)
    frames = int((len(x) - n) / hop_in) + 1
    padded = np.pad(x.astype(np.float32), (tol, n + 2 * tol + hop_out))
    out = np.zeros((frames - 1) * hop_out + n, np.float32)
    norm = np.zeros_like(out)
    prev = 0  # where in the input the last frame came from
    for k in range(frames):
        target = int(k * hop_in)
        if k == 0:
            pos = 0
        else:
            natural = padded[tol + prev + hop_out : tol + prev + hop_out + n]  # what would follow the last frame
            region = padded[target : target + n + 2 * tol]
            pos = target + int(np.argmax(np.correlate(region, natural, mode="valid"))) - tol
        out[k * hop_out : k * hop_out + n] += padded[tol + pos : tol + pos + n] * window
        norm[k * hop_out : k * hop_out + n] += window
        prev = pos
    return out / np.maximum(norm, 1e-3)
