"""How they said it: tone of voice read from the audio itself, alongside MiniCPM's transcript.

Three signals:
- Prosody against their own baseline (CPU, NumPy): pitch level and range, loudness, and speaking rate, each
  compared with their running median over the session. "Quieter and slower than usual" means more than any
  absolute number.
- Affect (CPU, ONNX): arousal, valence and dominance from audeering's wav2vec2 model, fine-tuned on natural
  podcast speech (MSP-Podcast; CC BY-NC-SA 4.0). It's also read against their baseline once there is one.
  Both CPU signals are measured while MiniCPM transcribes on the GPU, so they add no delay.
- Nonverbal sounds: laughing, sighing or crying. MiniCPM is asked after it transcribes (minicpm.listen, ~0.3 s).
  These become inline cues in the transcript, the way a human transcriber would write them: "(laughing) no way".
  An AudioSet tagger (AST) was tried first and missed every real laugh in the EARS recordings, at any gain.

Everything becomes a short note for the context block (`their voice: quieter and slower than usual, sounds tired`),
sent only when something stands out. A note every turn would make her fixate on it, the way the time did.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RATE = 16000
MIN_BASELINE = 5  # utterances heard before "than usual" means anything
MIN_SECONDS, MIN_WORDS = 1.2, 4  # shorter utterances don't give a stable pitch, range or rate


# ---- prosody -------------------------------------------------------------------------------------------------

def frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    n = 1 + (len(x) - size) // hop
    return np.lib.stride_tricks.as_strided(x, (n, size), (x.strides[0] * hop, x.strides[0]))


def pitch_track(x: np.ndarray, fmin: float = 70.0, fmax: float = 500.0, threshold: float = 0.15) -> np.ndarray:
    """F0 in Hz for each voiced frame (YIN: 25 ms window, 10 ms hop). YIN takes the first lag whose normalized
    difference dips under the threshold, which avoids most octave errors."""
    w, hi = 400, int(RATE / fmin)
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
    lo = int(RATE / fmax)
    below = cmnd[:, lo - 1 :] < threshold
    voiced = below.any(axis=1)
    first = below.argmax(axis=1)[voiced] + lo - 1
    rows = cmnd[voiced]
    # walk down to the local minimum after the first dip
    for _ in range(8):
        step = (first + 1 < hi) & (rows[np.arange(len(first)), np.minimum(first + 1, hi - 1)] < rows[np.arange(len(first)), first])
        first = first + step
    return RATE / (first + 1)


def speech_span(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Seconds from the first to the last loud 20 ms frame, and those frames' RMS levels in dBFS."""
    rms = np.sqrt((frames(x, 320, 320) ** 2).mean(axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    active = db > db.max() - 30
    idx = np.nonzero(active)[0]
    return (idx[-1] - idx[0] + 1) * 0.02, db[active]


@dataclass(frozen=True)
class Prosody:
    pitch: float | None  # median F0, in semitones re 100 Hz
    pitch_range: float | None  # 10th-90th percentile spread, in semitones
    loudness: float  # median dBFS of speech frames
    seconds: float  # speech span


def measure_prosody(x: np.ndarray) -> Prosody:
    seconds, levels = speech_span(x)
    f0 = pitch_track(x)
    if len(f0) >= 10:
        st = 12 * np.log2(f0 / 100.0)
        pitch, spread = float(np.median(st)), float(np.percentile(st, 90) - np.percentile(st, 10))
    else:
        pitch = spread = None
    return Prosody(pitch, spread, float(np.median(levels)), seconds)


# ---- affect (audeering wav2vec2, MSP-Podcast) ----------------------------------------------------------------

class AffectModel:
    """Arousal, dominance and valence, each roughly 0..1."""

    def __init__(self, model_dir: Path, threads: int = 4):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(str(model_dir / "model.onnx"), options,
                                             providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self._output = next(o.name for o in self._session.get_outputs() if o.name == "logits")

    def __call__(self, x: np.ndarray) -> dict[str, float]:
        x = x[-RATE * 8 :]  # the last 8 s are plenty, and keep it quick
        x = (x - x.mean()) / (x.std() + 1e-7)
        arousal, dominance, valence = self._session.run([self._output], {self._input: x[None].astype(np.float32)})[0][0]
        return {"arousal": float(arousal), "dominance": float(dominance), "valence": float(valence)}


# ---- reading it ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Measurement:
    prosody: Prosody
    affect: dict[str, float]


@dataclass
class Reading:
    cues: list[str]  # inline, before the transcript: "(laughing)"
    notes: list[str]  # for the context block
    values: dict[str, float] = field(default_factory=dict)  # for the session log
    words: int = 0

    @property
    def note(self) -> str:
        return ", ".join(self.notes)


def voice_note(readings: list[Reading]) -> str:
    """One `their voice` line for a turn that may span several utterances (they paused mid-thought): the reading
    of the longest one, which has the steadiest measurements. Joining them could contradict itself."""
    return max(readings, key=lambda r: r.words).note if readings else ""


@dataclass
class Thresholds:
    pitch: float = 3.0  # semitones of median pitch away from their usual
    flat: float = 0.6  # pitch range at most this fraction of their usual
    animated: float = 1.6
    loud: float = 6.0  # dB
    most: int = 2  # notes per utterance: the feeling first, then the biggest change
    rate: float = 0.22  # fraction faster or slower than their usual
    affect: float = 0.12  # arousal or valence away from their usual
    # Absolute, before there's a baseline. On EARS emotional speech (3 speakers): valence was 0.12-0.18 for sad,
    # disappointed or in pain against 0.28-0.58 neutral; arousal 0.77-0.80 for angry or ecstatic, 0.21-0.42 neutral.
    low_valence: float = 0.22
    low_arousal: float = 0.18
    high_arousal: float = 0.75


class Tone:
    """Reads each utterance against this person's own baseline (per session for now; with memory in M4)."""

    def __init__(self, affect: AffectModel | None, thresholds: Thresholds | None = None, window: int = 30):
        self._affect = affect
        self._t = thresholds or Thresholds()
        self._window = window
        self._history: list[dict[str, float]] = []

    def measure(self, x: np.ndarray) -> Measurement:
        """The CPU part: thread-safe, run it while MiniCPM transcribes."""
        return Measurement(measure_prosody(x), self._affect(x) if self._affect else {})

    def read(self, m: Measurement, words: int, sound: str | None = None) -> Reading:
        """Compare with their usual, then fold this utterance into it.

        A difference counts only when it beats both a fixed threshold and twice their own usual variation, so
        someone with a lively voice isn't flagged for being lively."""
        t, p = self._t, m.prosody
        steady = p.seconds >= MIN_SECONDS and words >= MIN_WORDS
        values = {k: v for k, v in {"pitch": p.pitch if steady else None,
                                    "pitch_range": p.pitch_range if steady else None, "loudness": p.loudness,
                                    "rate": words / p.seconds if steady else None, **m.affect}.items()
                  if v is not None}
        usual, spread = self._usual()
        cues = [f"({sound})"] if sound else []
        changes: list[tuple[float, str]] = []  # (how far past its bar, what to say)

        def off(key: str, threshold: float, relative: bool = False) -> float:
            """How far this utterance is from their usual, in units of the bar it has to clear (0 if it doesn't)."""
            if key not in values or key not in usual or (relative and usual[key] <= 0):
                return 0.0
            d = values[key] / usual[key] - 1 if relative else values[key] - usual[key]
            bar = max(threshold, 2 * spread.get(key, 0.0) / (usual[key] if relative else 1.0))
            return d / bar if abs(d) >= bar else 0.0

        if d := off("loudness", t.loud):
            changes.append((abs(d), "louder than usual" if d > 0 else "quieter than usual"))
        if d := off("rate", t.rate, relative=True):
            changes.append((abs(d), "faster than usual" if d > 0 else "slower than usual"))
        if d := off("pitch", t.pitch):
            changes.append((abs(d), "higher-pitched than usual" if d > 0 else "lower-pitched than usual"))
        if d := off("pitch_range", 1 - t.flat, relative=True):
            if d < 0:
                changes.append((abs(d), "flatter than usual"))
        if d := off("pitch_range", t.animated - 1, relative=True):
            if d > 0:
                changes.append((d, "more animated than usual"))
        feeling = self._feeling(values, usual, spread)
        notes = ([feeling] if feeling else []) + [text for _, text in sorted(changes, reverse=True)]
        notes = notes[: t.most]

        self._history = (self._history + [values])[-self._window :]
        return Reading(cues, notes, {k: round(v, 3) for k, v in values.items()}, words)

    def _usual(self) -> tuple[dict[str, float], dict[str, float]]:
        """Their median for each value, and its spread (median absolute deviation), once there's enough."""
        usual, spread = {}, {}
        for key in {k for h in self._history for k in h}:
            seen = np.array([h[key] for h in self._history if key in h])
            if len(seen) >= MIN_BASELINE:
                usual[key] = float(np.median(seen))
                spread[key] = float(np.median(np.abs(seen - usual[key])))
        return usual, spread

    def _feeling(self, values: dict[str, float], usual: dict[str, float], spread: dict[str, float]) -> str | None:
        if "valence" not in values:
            return None
        t = self._t
        valence, arousal = values["valence"], values["arousal"]
        if "valence" in usual and "arousal" in usual:
            bar_v = max(t.affect, 2 * spread.get("valence", 0.0))
            bar_a = max(t.affect, 2 * spread.get("arousal", 0.0))
            dv, da = valence - usual["valence"], arousal - usual["arousal"]
            dv, da = dv / bar_v * t.affect, da / bar_a * t.affect  # in units of the bar, so one test fits both
        else:  # no baseline yet: only the clear cases
            dv = -t.affect if valence <= t.low_valence else 0.0
            da = -t.affect if arousal <= t.low_arousal else t.affect if arousal >= t.high_arousal else 0.0
        low, high, down = dv <= -t.affect, dv >= t.affect, da <= -t.affect
        if low and da >= t.affect:
            return "sounds tense or upset"
        if low and down:
            return "sounds down"
        if low:
            return "sounds a bit down"
        if high and da >= t.affect:
            return "sounds excited"
        if high:
            return "sounds upbeat"
        if down:
            return "sounds tired or low-energy"
        if da >= t.affect:
            return "sounds energized"
        return None

