"""Design the companion's voice (`make voice-candidates`, then `make voice-pick NAME=…`).

candidates: renders every description × seed in persona/voice/design.yaml with Qwen3-TTS VoiceDesign.
            Each candidate is saved as <name>.wav: the designed voice reading the sample, a short pause,
            then the Base model *cloning* it for a new line (the clone is how she'll sound in the voice loop).
            Output goes to data/voice-candidates/.
pick NAME:  makes that candidate's designed sample the reference voice: persona/voice/reference.wav plus
            its transcript and the settings that produced it.

    uv run python -m scripts.design_voice candidates
    uv run python -m scripts.design_voice pick warm-husky-1
"""

import gc
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import yaml

from server.config import load_config, local_model_path, repo_path

VOICE_DIR = repo_path("persona/voice")
CANDIDATE_DIR = repo_path("data/voice-candidates")
PAUSE_S = 0.8


def load_tts(repo_id: str):
    from mlx_audio.tts.utils import load_model

    path = local_model_path(repo_id)
    if not (path / "config.json").exists():
        sys.exit(f"{path} not found; run `make models` first")
    return load_model(path)


def render(results) -> np.ndarray:
    return np.concatenate([np.array(r.audio, dtype=np.float32) for r in results])


def free(model) -> None:
    del model
    gc.collect()
    mx.clear_cache()


def candidates() -> None:
    design = yaml.safe_load((VOICE_DIR / "design.yaml").read_text())
    tts = load_config()["tts"]
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

    designer = load_tts(tts["voice_design_model"])
    rate = designer.sample_rate
    names = []
    for label, description in design["descriptions"].items():
        for seed in design["seeds"]:
            name = f"{label}-{seed}"
            mx.random.seed(seed)
            start = time.perf_counter()
            audio = render(
                designer.generate_voice_design(
                    text=design["sample_text"], instruct=description, language=design["language"]
                )
            )
            sf.write(CANDIDATE_DIR / f"{name}.design.wav", audio, rate, subtype="PCM_16")
            print(f"designed {name}: {len(audio) / rate:.1f} s audio in {time.perf_counter() - start:.1f} s", flush=True)
            names.append(name)
    free(designer)

    cloner = load_tts(tts["model"])
    for name in names:
        design_wav = CANDIDATE_DIR / f"{name}.design.wav"
        clone = render(cloner.generate(text=design["clone_test_text"], ref_audio=str(design_wav), ref_text=design["sample_text"]))
        designed, _ = sf.read(design_wav, dtype="float32")
        combined = np.concatenate([designed, np.zeros(int(PAUSE_S * rate), dtype=np.float32), clone])
        sf.write(CANDIDATE_DIR / f"{name}.wav", combined, rate, subtype="PCM_16")
        print(f"cloned {name}", flush=True)
    free(cloner)
    print(f"\nlisten: {CANDIDATE_DIR}  (each file: designed sample, pause, then the cloned voice)")
    print("then:   make voice-pick NAME=<name>")


def pick(name: str) -> None:
    design = yaml.safe_load((VOICE_DIR / "design.yaml").read_text())
    label, _, seed = name.rpartition("-")
    source = CANDIDATE_DIR / f"{name}.design.wav"
    if label not in design["descriptions"] or not source.exists():
        sys.exit(f"no candidate {name!r}; run `make voice-candidates` and use a name from {CANDIDATE_DIR}")
    shutil.copy(source, VOICE_DIR / "reference.wav")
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
    print(f"reference voice: {name} -> {VOICE_DIR / 'reference.wav'}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "candidates":
        candidates()
    elif len(sys.argv) == 3 and sys.argv[1] == "pick":
        pick(sys.argv[2])
    else:
        sys.exit(__doc__)
