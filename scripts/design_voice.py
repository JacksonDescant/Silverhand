"""Design and choose the companion's voice.

    make voice-candidates           # design every description × seed in persona/voice/design.yaml, then audition them
    make voice-audition             # re-voice the existing candidates through the current TTS engine
    make voice-pick                 # list the candidates
    make voice-pick NAME=soft-warm-1

- candidates: Qwen3-TTS VoiceDesign creates each voice from its description, saved as <name>.design.wav.
- audition: each candidate's file <name>.wav holds the designed sample, a pause, then the *current engine*
  (tts.engine, e.g. Higgs) cloning that voice for the audition lines. That's how she'll actually sound.
- pick NAME: makes that candidate the reference voice: persona/voice/reference.wav plus its transcript
  and the settings that produced it. Restart `make voice` to hear it.

Everything lives in data/voice-candidates/.
"""

import gc
import shutil
import sys
import time

import mlx.core as mx
import numpy as np
import soundfile as sf
import soxr
import yaml

from server.config import load_config, local_model_path, repo_path
from server.voice import mlx_thread

VOICE_DIR = repo_path("persona/voice")
CANDIDATE_DIR = repo_path("data/voice-candidates")
PAUSE_S = 0.8
OUT_RATE = 24000


def design_file() -> dict:
    return yaml.safe_load((VOICE_DIR / "design.yaml").read_text())


def candidate_names() -> list[str]:
    return sorted(p.name.removesuffix(".design.wav") for p in CANDIDATE_DIR.glob("*.design.wav"))


def candidates() -> None:
    from mlx_audio.tts.utils import load_model

    design, tts = design_file(), load_config()["tts"]
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    designer = mlx_thread.run_sync(load_model, local_model_path(tts["voice_design_model"]))
    for label, description in design["descriptions"].items():
        for seed in design["seeds"]:
            name, start = f"{label}-{seed}", time.perf_counter()

            def generate():
                mx.random.seed(seed)
                results = designer.generate_voice_design(text=design["sample_text"], instruct=description,
                                                         language=design["language"])
                return np.concatenate([np.array(r.audio, dtype=np.float32) for r in results])

            audio = mlx_thread.run_sync(generate)
            sf.write(CANDIDATE_DIR / f"{name}.design.wav", audio, designer.sample_rate, subtype="PCM_16")
            print(f"designed {name}: {len(audio) / designer.sample_rate:.1f} s audio in {time.perf_counter() - start:.1f} s", flush=True)
    del designer
    gc.collect()
    mlx_thread.run_sync(mx.clear_cache)
    audition()


def audition() -> None:
    from server.voice.tts import make_engine

    design, tts = design_file(), load_config()["tts"]
    engine_name = tts["engine"]
    print(f"auditioning through {engine_name}…", flush=True)
    for name in candidate_names():
        design_wav = CANDIDATE_DIR / f"{name}.design.wav"
        engine = make_engine(engine_name, tts["engines"][engine_name], design_wav, design["sample_text"].strip())
        parts, rate = [], engine.sample_rate
        for line in design["audition_lines"]:
            spoken = engine.prepare(line, context_id=name)
            audio = mlx_thread.run_sync(lambda: np.concatenate(list(engine.stream(spoken))))
            parts += [np.zeros(int(PAUSE_S * OUT_RATE), np.float32), soxr.resample(audio, rate, OUT_RATE)]
        designed, design_rate = sf.read(design_wav, dtype="float32")
        combined = np.concatenate([soxr.resample(designed, design_rate, OUT_RATE), *parts])
        sf.write(CANDIDATE_DIR / f"{name}.wav", combined, OUT_RATE, subtype="PCM_16")
        print(f"auditioned {name}", flush=True)
    print(f"\nlisten: {CANDIDATE_DIR}/<name>.wav  (designed sample, then {engine_name} speaking in that voice)")
    print("then:   make voice-pick NAME=<name>")


def pick(name: str | None) -> None:
    names = candidate_names()
    if not name:
        current = yaml.safe_load((VOICE_DIR / "voice.yaml").read_text())["candidate"] if (VOICE_DIR / "voice.yaml").exists() else None
        print("candidates:" if names else "no candidates yet: run `make voice-candidates`")
        for n in names:
            print(f"  {n}{'   <- current' if n == current else ''}")
        if names:
            print("\npick one:  make voice-pick NAME=<name>")
        return
    design = design_file()
    label, _, seed = name.rpartition("-")
    if name not in names or label not in design["descriptions"]:
        sys.exit(f"no candidate {name!r}; choose from: {', '.join(names)}")
    shutil.copy(CANDIDATE_DIR / f"{name}.design.wav", VOICE_DIR / "reference.wav")
    (VOICE_DIR / "reference.txt").write_text(design["sample_text"].strip() + "\n")
    chosen = {
        "candidate": name,
        "description": design["descriptions"][label],
        "seed": int(seed),
        "language": design["language"],
        "voice_design_model": load_config()["tts"]["voice_design_model"],
    }
    (VOICE_DIR / "voice.yaml").write_text(
        "# The chosen reference voice. Written by `make voice-pick`; every TTS engine clones reference.wav.\n"
        + yaml.safe_dump(chosen, sort_keys=False, width=110)
    )
    print(f"reference voice: {name} -> {VOICE_DIR / 'reference.wav'}  (restart `make voice` to hear it)")


if __name__ == "__main__":
    command, arg = (sys.argv[1] if len(sys.argv) > 1 else ""), (sys.argv[2] if len(sys.argv) > 2 else None)
    if command == "candidates":
        candidates()
    elif command == "audition":
        audition()
    elif command == "pick":
        pick(arg)
    else:
        sys.exit(__doc__)
