"""Her lips on her own recorded replies, side by side with the old loudness-only jaw (`make quest-mouth`).

    uv run python -m scripts.mouth_check            # tracks for Unity's render
    uv run python -m scripts.mouth_check --video    # after Editor/PoseCheck.Mouth rendered the frames

For each of her replies in data/voice-smoke/reply-*.wav (`make voice-smoke`) it writes, to
client-unity/Imports/Checks/mouth/<reply>.json: the mouth track the server would send (server/voice/mouth.py, one
track over the whole reply), and the jaw FaceDriver used to drive from her loudness alone, at 30 fps. PoseCheck.Mouth
renders her face with each; --video puts the frames together with her voice in data/mouth-check/<reply>.mp4 (left:
loudness only, right: her lips from the sounds she makes).
"""

import json
import subprocess
import sys

import numpy as np
import soundfile as sf

from server.config import load_config, local_model_path, repo_path
from server.voice import mouth

REPLIES = repo_path("data/voice-smoke")
CHECKS = repo_path("client-unity/Imports/Checks/mouth")
OUT = repo_path("data/mouth-check")
FONT = "/System/Library/Fonts/Helvetica.ttc"


def loudness_jaw(audio: np.ndarray, rate: int, fps: int = 30) -> list[list[float]]:
    """FaceDriver's jaw before lip-sync: VoiceMeter's level (RMS, fast attack, release 8/s) x 6, eased (attack 25/s,
    release 12/s), driving jawOpen x 0.55, mouthFunnel x 0.15 and mouthLowerDown x 0.2."""
    hop = rate // fps
    level = jaw = 0.0
    frames = []
    for i in range(len(audio) // hop):
        rms = float(np.sqrt(np.mean(audio[i * hop:(i + 1) * hop] ** 2)))
        level = rms if rms > level else level + (rms - level) * min(8 / fps, 1)
        target = min(level * 6, 1.0)
        jaw += (target - jaw) * min((25 if target > jaw else 12) / fps, 1)
        frames.append([jaw * 0.55, jaw * 0.15, jaw * 0.2, jaw * 0.2])
    return frames


def tracks() -> None:
    lips = load_config()["senses"]["mouth"]
    recogniser = mouth.Recogniser(local_model_path(lips["model"]))
    CHECKS.mkdir(parents=True, exist_ok=True)
    for wav in sorted(REPLIES.glob("reply-*.wav")):
        pcm, rate = sf.read(wav, dtype="int16")
        track = mouth.track(recogniser, pcm.tobytes(), rate, lips["fps"], lips["lead"])
        (CHECKS / f"{wav.stem}.json").write_text(json.dumps({
            "wav": str(wav), "fps": track.fps, "onsets": track.onsets, "shapes": mouth.SHAPES,
            "frames": mouth.encode(track.weights),
            "loudness": {"fps": 30, "shapes": ["jawOpen", "mouthFunnel", "mouthLowerDownLeft", "mouthLowerDownRight"],
                         "frames": loudness_jaw(pcm.astype(np.float32) / 32768, rate)},
        }))
        print(f"{wav.stem}: {track.duration:.1f} s, onsets {[round(o, 2) for o in track.onsets]}")


def videos() -> None:
    ffmpeg = subprocess.run(["uv", "run", "--no-project", "--with", "imageio-ffmpeg", "python", "-c",
                             "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
                            capture_output=True, text=True, check=True).stdout.strip()
    labels = [("loudness only (before)", "40"), ("lip-sync (after)", "w-tw-40")]
    draw = ",".join(f"drawtext=fontfile={FONT}:text='{text}':x={x}:y=h-50:fontsize=28:fontcolor=white:"
                    "box=1:boxcolor=black@0.4:boxborderw=8" for text, x in labels)
    OUT.mkdir(parents=True, exist_ok=True)
    for frames in sorted(p for p in CHECKS.iterdir() if p.is_dir()):
        wav = json.loads((CHECKS / f"{frames.name}.json").read_text())["wav"]
        out = OUT / f"{frames.name}.mp4"
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", "30", "-i", str(frames / "%05d.png"),
                        "-i", wav, "-vf", draw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac",
                        "-shortest", str(out)], check=True)
        print(f"wrote {out.relative_to(repo_path('.'))}")


if __name__ == "__main__":
    videos() if "--video" in sys.argv else tracks()
