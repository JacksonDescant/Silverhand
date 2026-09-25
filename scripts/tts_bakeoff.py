"""TTS bake-off (`make tts-bakeoff`): the same lines in her voice through every candidate engine, for blind listening.

Each engine clones persona/voice/reference.wav and reads scripts/tts_bakeoff.yaml. The brain's markup
([laugh], [sigh], <emotion=…>) is translated into each engine's own controls, or stripped if it has none.

Output, in data/tts-bakeoff/<time>/:
- one WAV per engine, labelled A, B, C… in random order, with every line joined by short gaps
- key.md, which says which label is which engine (open it after listening)
- report.md, with each label's time to first audio, speed, and a Parakeet transcript check for broken output

    uv run python -m scripts.tts_bakeoff                    # every engine
    uv run python -m scripts.tts_bakeoff higgs-tts-3 csm-1b  # some of them
"""

import gc
import random
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import soxr
import yaml

from server.brain.tags import Emotion, TagParser, Text, Vocal, parse_all
from server.config import load_config, local_model_path, repo_path
from server.voice.bot import reference_voice

OUT_RATE = 24000
GAP_S = 0.7
LINES_PATH = Path(__file__).with_name("tts_bakeoff.yaml")


def events_with_text(line: str) -> list:
    parser = TagParser()
    return parser.feed(line) + parser.flush()


def strip_markup(line: str) -> str:
    return parse_all(line)[0]


def translate(line: str, vocal: dict[str, str], emotion: dict[str, str]) -> str:
    """Rewrite our markup into an engine's syntax; anything without a mapping is dropped."""
    out = []
    for event in events_with_text(line):
        if isinstance(event, Text):
            out.append(event.text)
        elif isinstance(event, Vocal) and event.name in vocal:
            out.append(vocal[event.name] + " ")
        elif isinstance(event, Emotion) and event.name in emotion:
            out.append(emotion[event.name])
    return re.sub(r"\s{2,}", " ", "".join(out)).strip()


# Higgs TTS 3 controls, from models/higgs-tts-3-4b/README.md: delivery tokens (emotion) go first and effects go
# inline, each paired with its written sound. "..." becomes its explicit pause token (~400–700 ms).
def higgs_markup(line: str) -> str:
    text = translate(
        line,
        vocal={"laugh": "<|sfx:laughter|>Haha,", "chuckle": "<|sfx:laughter|>Hehe,", "sigh": "<|sfx:sigh|>Ahh."},
        emotion={"amused": "<|emotion:amusement|>", "excited": "<|emotion:enthusiasm|>", "sad": "<|emotion:sadness|>",
                 "warm": "<|emotion:affection|>", "curious": "<|emotion:contemplation|>", "irritated": "<|emotion:bitterness|>"},
    )
    return text.replace("...", " <|prosody:pause|> ")


# Fish Audio S2 tags (from its README).
def fish_markup(line: str) -> str:
    return translate(
        line,
        vocal={"laugh": "[laughing]", "chuckle": "[chuckle]", "sigh": "[sigh]", "gasp": "[surprised]"},
        emotion={"amused": "[laughing tone] ", "excited": "[excited tone] ", "sad": "[sad] ", "warm": "[low voice] "},
    )


# Chatterbox-Turbo: the 9 sound tags that work under MLX (resemble-ai/chatterbox#557); emotion tags are ignored.
def chatterbox_markup(line: str) -> str:
    return translate(line, vocal={v: f"[{v}]" for v in ("laugh", "chuckle", "sigh", "gasp")}, emotion={})


def load_higgs_codec_without_torch() -> None:
    """mlx-audio 0.5.5 reads Higgs's bf16 codec tensors through PyTorch, because safetensors' numpy path can't
    hold bf16. mx.load reads bf16 safetensors natively, so this answers the loader's PyTorch fallback with MLX
    arrays and avoids adding torch as a dependency. Bake-off only; if Higgs wins, convert the codec weights once instead."""
    import safetensors

    real_safe_open = safetensors.safe_open

    class Tensor:  # the torch methods the loader calls: .float().cpu().numpy()
        def __init__(self, array):
            self._array = array

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.array(self._array.astype(mx.float32))

    class MLXFile:
        def __init__(self, path):
            self._arrays = mx.load(str(path))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def keys(self):
            return self._arrays.keys()

        def get_tensor(self, key):
            return Tensor(self._arrays[key])

    def safe_open(path, framework="pt", **kwargs):
        return MLXFile(path) if framework == "pt" else real_safe_open(path, framework=framework, **kwargs)

    safetensors.safe_open = safe_open


@dataclass
class Engine:
    repo: str
    markup: Callable[[str], str] = strip_markup
    stream: bool = True
    ref_as_array: bool = False
    extra: dict | None = None
    load: dict | None = None  # extra load_model() arguments


ENGINES = {
    "qwen3-tts": Engine(load_config()["tts"]["model"], extra={"streaming_interval": 0.32}),
    # mlx-audio 0.5.5 matches local folders by name and ignores its own model-type alias for the renamed repo
    "higgs-tts-3": Engine("bosonai/higgs-tts-3-4b", higgs_markup, load={"model_type": "higgs_audio_v3"}),
    "fish-s2-pro": Engine("mlx-community/fish-audio-s2-pro-8bit", fish_markup, stream=False, ref_as_array=True),
    "csm-1b": Engine("mlx-community/csm-1b-8bit", extra={"streaming_interval": 0.32}),
    "chatterbox-turbo": Engine("mlx-community/chatterbox-turbo-fp16", chatterbox_markup, extra={"streaming_interval": 0.32}),
}


def render(name: str, engine: Engine, lines: list[str], ref_wav: Path, ref_text: str) -> dict:
    from mlx_audio.tts.utils import load_model
    from mlx_audio.utils import load_audio

    if name == "higgs-tts-3":
        load_higgs_codec_without_torch()
    model = load_model(local_model_path(engine.repo), **(engine.load or {}))
    ref = load_audio(str(ref_wav), model.sample_rate) if engine.ref_as_array else str(ref_wav)
    pieces, firsts, gen_s, audio_s, sent = [], [], 0.0, 0.0, []
    for line in lines:
        text = engine.markup(line)
        sent.append(text)
        start, first, chunks, rate = time.perf_counter(), None, [], model.sample_rate
        for result in model.generate(text=text, ref_audio=ref, ref_text=ref_text, stream=engine.stream, **(engine.extra or {})):
            chunk = np.array(result.audio, dtype=np.float32).reshape(-1)
            first = first or time.perf_counter() - start
            chunks.append(chunk)
            rate = getattr(result, "sample_rate", rate) or rate
        elapsed = time.perf_counter() - start
        audio = soxr.resample(np.concatenate(chunks), rate, OUT_RATE) if chunks else np.zeros(1, np.float32)
        pieces += [audio, np.zeros(int(GAP_S * OUT_RATE), np.float32)]
        firsts.append(first or elapsed)
        gen_s, audio_s = gen_s + elapsed, audio_s + len(audio) / OUT_RATE
        print(f"  {name}: {len(audio) / OUT_RATE:4.1f} s audio, first audio {1000 * (first or elapsed):5.0f} ms | {text[:60]}", flush=True)
    del model
    gc.collect()
    mx.clear_cache()
    return {"audio": np.concatenate(pieces), "first_ms": float(np.median(firsts)) * 1000, "rtf": gen_s / max(audio_s, 1e-6), "sent": sent}


def wer(ref: str, hyp: str) -> float:
    r, h = (re.sub(r"[^a-z' ]", " ", s.lower()).split() for s in (ref, hyp))
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(h) + 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return dp[len(h)] / max(len(r), 1)


def main() -> None:
    cfg = load_config()
    ref_wav, ref_text = reference_voice()  # the picked voice, or SILVERHAND_TRY_VOICE=<candidate>
    lines = yaml.safe_load(LINES_PATH.read_text())["lines"]
    names = sys.argv[1:] or list(ENGINES)
    missing = [n for n in names if not (local_model_path(ENGINES[n].repo) / "config.json").exists()]
    if missing:
        sys.exit(f"not downloaded: {', '.join(missing)} (uv run python -m scripts.download_models <repo>)")

    out_dir = repo_path("data/tts-bakeoff") / datetime.now().strftime("%Y%m%d-%H%M")
    out_dir.mkdir(parents=True, exist_ok=True)
    random.shuffle(names)
    labels = {name: chr(ord("A") + i) for i, name in enumerate(names)}
    results = {}
    for name in names:
        print(f"{labels[name]}: rendering…", flush=True)
        results[name] = render(name, ENGINES[name], lines, ref_wav, ref_text)
        sf.write(out_dir / f"{labels[name]}.wav", results[name]["audio"], OUT_RATE, subtype="PCM_16")

    from parakeet_mlx import from_pretrained
    from parakeet_mlx.audio import get_logmel

    parakeet = from_pretrained(str(local_model_path(cfg["stt"]["model"])))
    expected = " ".join(strip_markup(line) for line in lines)
    report = ["| Engine | First audio (median) | Speed (gen time / audio time) | Transcript error |", "|---|---|---|---|"]
    for name in sorted(names, key=labels.get):
        r = results[name]
        heard = parakeet.generate(get_logmel(mx.array(soxr.resample(r["audio"], OUT_RATE, 16000)), parakeet.preprocessor_config))[0].text
        report.append(f"| {labels[name]} | {r['first_ms']:.0f} ms | {r['rtf']:.2f} | {wer(expected, heard):.0%} |")
    (out_dir / "report.md").write_text("# TTS bake-off\n\n" + "\n".join(report) + "\n")
    (out_dir / "key.md").write_text("# Key (open after listening)\n\n" + "\n".join(f"- {labels[n]}: {n}" for n in sorted(names, key=labels.get)) + "\n")
    print("\n" + "\n".join(report) + f"\n\nlisten: {out_dir}  (key.md says which is which)")


if __name__ == "__main__":
    main()
