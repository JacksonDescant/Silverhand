"""Her lips from her own voice (protocol/README.md, "Mouth").

MiniCPM-o speaks Gemma's exact words and makes each chunk of her voice faster than it plays. Once a chunk's audio is
complete, a small phoneme recogniser (wav2vec2 fine-tuned on LJSpeech's phonemes, Apache-2.0, exported to ONNX by
scripts/export_mouth_model.py) runs over it on the CPU, ~27 ms per second of voice, and finds which sound she makes
in every 20 ms. Each sound is a viseme: a mouth target made of her face shapes (the ARKit-named ones, plus the speech
shapes scripts/avatar/bake_face.py bakes for this). Neighbouring targets blend by dominance, after Cohen and Massaro:
her lips round ahead of an "oo" across the consonants before it, close fully for p, b and m, and take their shape from
the vowels around a t or a k. The result is sampled at `fps`, a little ahead of the sound (`lead`). It goes out in
sections while the chunk's audio is still being made (`section`): a chunk's lips used to wait for its whole audio, so
they reached the headset after the chunk had started playing (a reply's first by 0.2-0.9 s), and her jaw only followed
her loudness until then. The headset plays them on its own audio clock, not from when they land: a reply's first at
its first sound, each later one where the one before it ended, re-syncing at every sound that follows a pause
(`onsets`).
"""

import base64
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soxr

RATE = 16000  # the recogniser's sample rate
FRAME = 0.02  # seconds per recogniser frame
SILENT = {"[PAD]", "[UNK]", "|"}  # CTC blank, unknown, word boundary: no sound of their own

# Each sound (the recogniser's IPA) -> its viseme; a diphthong moves from one to the other.
VISEME_OF: dict[str, str | tuple[str, str]] = {
    "p": "PP", "b": "PP", "m": "PP",
    "f": "FF", "v": "FF",
    "θ": "TH", "ð": "TH",
    "t": "DD", "d": "DD", "n": "DD", "l": "DD",
    "k": "KK", "ɡ": "KK", "ŋ": "KK", "h": "KK",
    "t͡ʃ": "CH", "d͡ʒ": "CH", "ʃ": "CH", "ʒ": "CH",
    "s": "SS", "z": "SS",
    "ɹ": "RR", "ɚ": "ER",
    "w": "U", "u": "U", "ʊ": "UH",
    "j": "I", "i": "I", "ɪ": "IH",
    "ɛ": "E", "æ": "AE", "ɑ": "AA", "ʌ": "AH", "ə": "AH", "ɔ": "O",
    "eɪ": ("E", "I"), "aɪ": ("AA", "I"), "aʊ": ("AA", "U"), "oʊ": ("O", "U"), "ɔɪ": ("O", "I"),
}


def both(shape: str, weight: float) -> dict[str, float]:
    return {f"{shape}Left": weight, f"{shape}Right": weight}


# Each viseme's mouth, as weights of her face shapes. Starting values from Oculus's viseme set and ARKit practice,
# tuned on her face (`make quest-mouth`). The jaw values sit under FaceDriver's old loudness-only jaw at full voice.
TARGETS: dict[str, dict[str, float]] = {
    "rest": {},
    "PP": {"jawOpen": 0.02, "mouthPress": 0.5, "mouthLipsTighten": 0.2},
    "FF": {"jawOpen": 0.08, "mouthLowerLipBite": 0.6, **both("mouthUpperUp", 0.12)},
    "TH": {"jawOpen": 0.12, "tongueOut": 0.35},
    "DD": {"jawOpen": 0.14, "tongueTipUp": 0.3},
    "KK": {"jawOpen": 0.16},
    "CH": {"jawOpen": 0.1, "mouthLipsTowards": 0.5, "mouthFunnel": 0.3},
    "SS": {"jawOpen": 0.05, **both("mouthStretch", 0.2)},
    "RR": {"jawOpen": 0.1, "mouthLipsTowards": 0.3, "mouthPucker": 0.25},
    "ER": {"jawOpen": 0.2, "mouthLipsTowards": 0.25, "mouthFunnel": 0.2},
    "U": {"jawOpen": 0.12, "mouthPucker": 0.6, "mouthFunnel": 0.3, "mouthCornerNarrow": 0.3},
    "UH": {"jawOpen": 0.18, "mouthPucker": 0.3, "mouthFunnel": 0.2},
    "O": {"jawOpen": 0.4, "mouthFunnel": 0.45, "mouthPucker": 0.2, "mouthCornerNarrow": 0.2},
    "AA": {"jawOpen": 0.55, **both("mouthLowerDown", 0.2)},
    "AH": {"jawOpen": 0.35, **both("mouthLowerDown", 0.1)},
    "AE": {"jawOpen": 0.45, **both("mouthStretch", 0.2), **both("mouthUpperUp", 0.1)},
    "E": {"jawOpen": 0.3, **both("mouthStretch", 0.25)},
    "I": {"jawOpen": 0.12, **both("mouthStretch", 0.3), **both("mouthSmile", 0.2)},
    "IH": {"jawOpen": 0.2, **both("mouthStretch", 0.2)},
}
SHAPES = sorted({shape for target in TARGETS.values() for shape in target})

# How strongly each viseme holds the mouth (alpha) and how far it reaches into its neighbours (s). Lip closures and
# lip-to-teeth must be reached; rounding starts early; t, d, k, s... take most of their lips from the vowels around.
DOMINANCE: dict[str, tuple[float, float]] = {
    "rest": (0.9, 0.06),
    "PP": (1.0, 0.05), "FF": (1.0, 0.05),
    "U": (0.8, 0.15), "UH": (0.8, 0.12), "O": (0.8, 0.15), "RR": (0.75, 0.13), "ER": (0.75, 0.12), "CH": (0.8, 0.13),
    "AA": (0.7, 0.08), "AH": (0.65, 0.08), "AE": (0.7, 0.08), "E": (0.7, 0.08), "I": (0.7, 0.08), "IH": (0.65, 0.08),
    "DD": (0.35, 0.06), "KK": (0.3, 0.06), "TH": (0.5, 0.06), "SS": (0.5, 0.06),
}
# Inside these, the mouth reaches at least this far into the target, whatever its neighbours do.
CONTACT = {"PP": {"mouthPress": 0.45}, "FF": {"mouthLowerLipBite": 0.5}}
CLOSED_JAW = {"PP": 0.03, "FF": 0.08}


@dataclass(frozen=True)
class Phone:
    """One sound and when she makes it, in seconds from the chunk's first sample."""

    symbol: str
    start: float
    end: float


def segment(best: np.ndarray, symbols: list[str], pause: np.ndarray | None = None, frame: float = FRAME) -> list[Phone]:
    """CTC's best symbol per frame -> sounds with their spans. CTC marks each sound with a spike of a frame or two and
    blanks around it, so a run of one symbol only says where a sound is: every frame belongs to the nearest sound,
    except frames where her audio actually pauses (`pause`, per frame), which belong to none. A sound spans the
    unbroken frames that are its."""
    runs: list[tuple[str, int, int]] = []
    previous = None
    for i, b in enumerate(best):
        symbol = symbols[b]
        if symbol in SILENT:
            previous = None
            continue
        if b == previous:
            runs[-1] = (symbol, runs[-1][1], i + 1)
        else:
            runs.append((symbol, i, i + 1))
        previous = b
    if not runs:
        return []
    n = len(best)
    centres = np.array([(first + last - 1) / 2 for _, first, last in runs])
    owner = np.abs(np.arange(n)[:, None] - centres[None, :]).argmin(axis=1)
    if pause is not None:
        owner[np.resize(np.concatenate([pause, np.zeros(max(n - len(pause), 0), dtype=bool)]), n)] = -1
    for k, (_, first, last) in enumerate(runs):
        owner[first:last] = k  # a sound's own frames are its, even where the audio is quiet
    phones = []
    for k, (symbol, first, last) in enumerate(runs):
        start, end = first, last
        while start > 0 and owner[start - 1] == k:
            start -= 1
        while end < n and owner[end] == k:
            end += 1
        phones.append(Phone(symbol, start * frame, end * frame))
    return phones


def pauses(audio: np.ndarray, rate: int, frame: float = FRAME, least: float = 0.08, floor_db: float = -35.0) -> np.ndarray:
    """Per recogniser frame, whether her audio pauses there: quieter than `floor_db` under the chunk's loudest for at
    least `least` seconds (a stop consonant's short closure isn't a pause)."""
    hop = int(rate * frame)
    n = int(np.ceil(len(audio) / hop))
    padded = np.zeros(n * hop, dtype=np.float64)
    padded[: len(audio)] = audio
    rms = np.sqrt((padded.reshape(n, hop) ** 2).mean(axis=1))
    quiet = rms < max(rms.max() * 10 ** (floor_db / 20), 1e-4)
    out = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        if (j - i) * frame >= least:
            out[i:j] = True
        i = j
    return out


def onsets(audio: np.ndarray, rate: int, quiet: float = 0.15, floor_db: float = -30.0) -> list[float]:
    """Seconds into the audio where a sound starts after at least `quiet` seconds of near-silence (10 ms frames
    `floor_db` under its loudest), the chunk's start counting as silence: what the headset can hear and anchor to."""
    hop = rate // 100
    n = len(audio) // hop
    if n == 0:
        return []
    rms = np.sqrt((audio[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(axis=1))
    loud = rms > max(rms.max() * 10 ** (floor_db / 20), 1e-4)
    found, silent = [], int(quiet * 100)  # frames of quiet so far
    for i, on in enumerate(loud):
        if on and silent >= quiet * 100:
            found.append(i / 100)
        silent = 0 if on else silent + 1
    return found


def visemes(phones: list[Phone]) -> list[tuple[str, float, float]]:
    """(viseme, start, end) per sound; a diphthong is split in two halves; pauses between sounds are "rest"."""
    out: list[tuple[str, float, float]] = []
    cursor = 0.0
    for phone in phones:
        if phone.start - cursor > 1e-3:
            out.append(("rest", cursor, phone.start))
        viseme = VISEME_OF.get(phone.symbol, "AH")
        if isinstance(viseme, tuple):
            middle = (phone.start + phone.end) / 2
            out += [(viseme[0], phone.start, middle), (viseme[1], middle, phone.end)]
        else:
            out.append((viseme, phone.start, phone.end))
        cursor = phone.end
    return out


def curves(phones: list[Phone], duration: float, fps: float = 50.0, lead: float = 0.04) -> np.ndarray:
    """(frames, len(SHAPES)) shape weights at `fps` from 0 to `duration`, each frame showing the mouth `lead` seconds
    later, so her lips arrive at a sound slightly before it does, as people's do."""
    spans = visemes(phones) + [("rest", phones[-1].end if phones else 0.0, duration + 1.0)]
    times = np.arange(int(np.ceil(duration * fps))) / fps + lead
    targets = np.array([[TARGETS[v].get(s, 0.0) for s in SHAPES] for v, _, _ in spans])
    dominance = np.zeros((len(times), len(spans)))
    for j, (v, start, end) in enumerate(spans):
        alpha, reach = DOMINANCE[v]
        outside = np.maximum(start - times, 0) + np.maximum(times - end, 0)
        dominance[:, j] = alpha * np.exp(-((outside / reach) ** 2))
    weights = dominance @ targets / np.maximum(dominance.sum(axis=1, keepdims=True), 1e-6)
    column = {s: i for i, s in enumerate(SHAPES)}
    for v, start, end in spans:  # contacts are reached, not averaged away
        inside = (times >= start) & (times <= end)
        if v in CLOSED_JAW:
            weights[inside, column["jawOpen"]] = np.minimum(weights[inside, column["jawOpen"]], CLOSED_JAW[v])
        for shape, least in CONTACT.get(v, {}).items():
            weights[inside, column[shape]] = np.maximum(weights[inside, column[shape]], least)
    return np.clip(weights, 0.0, 1.0)


def encode(weights: np.ndarray) -> str:
    """Shape weights as base64 bytes, 0..255 = 0..1, frame after frame."""
    return base64.b64encode(np.round(weights * 255).astype(np.uint8).tobytes()).decode("ascii")


class Recogniser:
    """The phoneme recogniser on the CPU (onnxruntime): her audio in, her sounds out."""

    def __init__(self, folder: Path, threads: int = 2):
        import onnxruntime

        vocab = json.loads((folder / "vocab.json").read_text())
        self.symbols = [s for s, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(str(folder / "model.onnx"), options,
                                                     providers=["CPUExecutionProvider"])

    def phones(self, audio: np.ndarray, rate: int) -> list[Phone]:
        x = soxr.resample(audio.astype(np.float32), rate, RATE).astype(np.float32)
        if len(x) < RATE // 10:
            return []
        x = (x - x.mean()) / (x.std() + 1e-7)  # the model's feature extractor normalises
        logits = self._session.run(None, {"audio": x[None]})[0][0]
        return segment(logits.argmax(-1), self.symbols, pauses(x, RATE))


@dataclass
class Track:
    """One chunk's mouth, ready for a `mouth` message."""

    fps: float
    onsets: list[float]
    weights: np.ndarray

    @property
    def duration(self) -> float:
        return len(self.weights) / self.fps


FIRST_SECTION = 1.0  # s of a chunk's audio made before its first section is sent
SETTLE = 0.4  # s at the end of the audio made so far whose lips may still change with what follows


def section(recogniser: Recogniser, audio: np.ndarray, rate: int, sent: int, fps: float = 50.0, lead: float = 0.04,
            final: bool = False) -> tuple[Track, int] | None:
    """The chunk's mouth from frame `sent` on, as far as the audio made so far (`audio`) settles it: to its end if
    it's `final`, else to SETTLE seconds before it (the recogniser and the blending both look ahead). Recognised over
    all the audio so far, so a section matches the whole chunk's track except for what that look-ahead changes.
    Returns the section, its onsets counted from its own start, and the frame it ends at; None if nothing's settled
    past `sent` yet."""
    duration = len(audio) / rate
    end = int(np.ceil(duration * fps)) if final else int((duration - SETTLE) * fps)
    if end <= sent:
        return None
    weights = curves(recogniser.phones(audio, rate), duration, fps, lead)[sent:end]
    start = sent / fps
    found = [round(o - start, 3) for o in onsets(audio, rate) if start <= o < end / fps]
    return Track(fps, found, weights), end


def ease_in(weights: np.ndarray, previous: np.ndarray, frames: int = 3) -> np.ndarray:
    """A section's first frames eased from the last frame of the section before. Worked out with more of the audio, the
    two can disagree a little where they meet (1 join in 16 jumped more than 99% of her frame-to-frame motion)."""
    out = weights.copy()
    for i in range(min(frames, len(out))):
        t = (i + 1) / (frames + 1)
        out[i] = previous * (1 - t) + out[i] * t
    return out


def track(recogniser: Recogniser, pcm16: bytes, rate: int, fps: float = 50.0, lead: float = 0.04) -> Track:
    """A chunk's mouth from its 16-bit audio."""
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768
    duration = len(audio) / rate
    return Track(fps, onsets(audio, rate), curves(recogniser.phones(audio, rate), duration, fps, lead))
