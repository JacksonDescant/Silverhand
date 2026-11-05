"""How well her mouth tracks play in time with her voice on the headset, on a captured session (`make quest-mouth-timing`).

    uv run python -m scripts.body_smoke --recorded --capture   # once: her voice and messages as the headset gets them
    make quest-mouth-timing                                     # replays them through the headset's code, then this

Editor/MouthTiming.cs replays the capture through the headset's onset detection and track timing and writes, at 72
fps, which track was playing and how far into it. This works out where each track really belongs (the Mac's own lip-sync, run on
each reply as the headset heard it, gives a reference mouth on the headset's clock; a track belongs where its shapes
match that reference best), and scores the replay: of the time
her voice is sounding, how much had its lips from a track in time with it (within 60 ms), from a track out of time,
or from loudness alone.
"""

import base64
import argparse
import json
from pathlib import Path

import numpy as np

from server.config import load_config, repo_path

DIR = repo_path("data/body-smoke/capture")
IN_SYNC = 0.06  # s
STEP = 0.01  # s, envelope frames


def envelope(capture: dict, pcm: np.ndarray, timeline: list) -> np.ndarray:
    """Her voice's loudness every 10 ms on the headset's audio clock."""
    rate = capture["rate"]
    end = max(start + count / rate for start, _, count in timeline)
    audio = np.zeros(int(end * rate) + rate)
    for start, offset, count in timeline:
        at = int(round(start * rate))
        audio[at:at + count] = pcm[offset:offset + count]
    hop = int(rate * STEP)
    n = len(audio) // hop
    return np.sqrt((audio[: n * hop].reshape(n, hop) ** 2).mean(axis=1))




def replies(env: np.ndarray, gap: float = 1.0) -> list[tuple[int, int]]:
    """Her replies on the audio clock, as envelope frames (start, end): voiced stretches split by a second of quiet."""
    voiced = np.flatnonzero(env > 1e-3)
    if not len(voiced):
        return []
    breaks = np.flatnonzero(np.diff(voiced) > gap / STEP)
    starts = np.concatenate([[voiced[0]], voiced[breaks + 1]])
    ends = np.concatenate([voiced[breaks], [voiced[-1]]])
    return list(zip(starts, ends + 1))


def reference(capture: dict, audio: np.ndarray, env: np.ndarray, lead: float) -> list[tuple[float, np.ndarray]]:
    """Each reply's mouth, worked out by the Mac's own lip-sync from the audio as the headset got it: (start on the audio
    clock, frames x shapes at 50 fps)."""
    from server.config import local_model_path
    from server.voice import mouth

    lips = load_config()["senses"]["mouth"]
    recogniser = mouth.Recogniser(local_model_path(lips["model"]))
    rate = capture["rate"]
    out = []
    for a, b in replies(env):
        t0 = max(a * STEP - 0.3, 0)
        pcm = (np.clip(audio[int(t0 * rate):int((b * STEP + 0.3) * rate)], -1, 1) * 32767).astype(np.int16)
        out.append((t0, mouth.track(recogniser, pcm.tobytes(), rate, lips["fps"], lead).weights))
    return out


def truth(references: list[tuple[float, np.ndarray]], frames: np.ndarray, fps: float, around: float,
          duration: float) -> tuple[float, float]:
    """Where a track's t = 0 belongs on the audio clock: where its mouth best matches the reply's mouth worked out from
    what the headset heard (mean cosine similarity of the shape vectors, 20 ms steps, then refined to 5 ms). Searched
    from a chunk's length (and 1.5 s) before it arrived to 15 s after (a later chunk can arrive well ahead, behind a long one)."""
    best = (around, -1.0)
    for t0, ref in references:
        for shift in range(-len(frames), len(ref)):
            at = t0 + shift / fps
            if not (around - duration - 1.5 <= at <= around + 15.0):
                continue
            lo, hi = max(0, -shift), min(len(frames), len(ref) - shift)
            if hi - lo < len(frames) * 0.8:
                continue
            a, b = frames[lo:hi], ref[lo + shift:hi + shift]
            sim = (a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
            if sim > best[1]:
                best = (at, sim)
    return best


def audio_clock(capture: dict, pcm: np.ndarray, timeline: list) -> np.ndarray:
    rate = capture["rate"]
    end = max(start + count / rate for start, _, count in timeline)
    audio = np.zeros(int(end * rate) + rate)
    for start, offset, count in timeline:
        at = int(round(start * rate))
        audio[at:at + count] = pcm[offset:offset + count]
    return audio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, default=DIR)
    directory = parser.parse_args().capture_dir
    capture = json.loads((directory / "capture.json").read_text())
    timing = json.loads((directory / "timing.json").read_text())
    pcm = np.frombuffer((directory / "voice.pcm").read_bytes(), dtype=np.int16) / 32768
    lead = load_config()["senses"]["mouth"]["lead"]
    env = envelope(capture, pcm, timing["timeline"])
    mouths = [m for _, m in capture["messages"] if m["type"] == "mouth"]
    references = reference(capture, audio_clock(capture, pcm, timing["timeline"]), env, lead)
    anchors = []
    print("track  arrived  belongs   late   match  played (error)")
    ticks = np.array(timing["ticks"])
    for k, (message, (arrived, _)) in enumerate(zip(mouths, timing["received"])):
        shapes = message["shapes"]
        frames = np.frombuffer(base64.b64decode(message["frames"]), dtype=np.uint8).reshape(-1, len(shapes)) / 255
        duration = len(frames) / message["fps"]
        anchor, sim = truth(references, frames, message["fps"], arrived, duration)
        anchors.append(anchor)
        mine = ticks[ticks[:, 1] == k]
        errors = (mine[:, 0] - mine[:, 2]) - anchor if len(mine) else np.array([])
        played = f"{len(mine) * (1 / 72) / duration * 100:3.0f}% ({np.median(errors) * 1000:+.0f} ms)" if len(mine) else "never"
        print(f"{k:5d}  {arrived:7.2f}  {anchor:7.2f}  {arrived - anchor:+5.2f}  {sim:6.2f}  {played}")
    loud = env > max(np.percentile(env, 99) * 10 ** (-30 / 20), 1e-3)
    voiced = np.array([loud[min(int(t / STEP), len(loud) - 1)] for t in ticks[:, 0]])
    ids = ticks[:, 1].astype(int)
    error = np.array([abs(t - s - anchors[i]) if i >= 0 else np.inf for t, i, s in zip(ticks[:, 0], ids, ticks[:, 2])])
    in_sync = voiced & (ids >= 0) & (error < IN_SYNC)
    off = voiced & (ids >= 0) & (error >= IN_SYNC)
    fallback = voiced & (ids < 0)
    total = voiced.sum()
    print(f"\n{len(timing['onsets'])} onsets heard by the headset; of {total / 72:.0f} s of her voice: "
          f"lips in time {in_sync.sum() / total * 100:.0f}%, out of time {off.sum() / total * 100:.0f}%, "
          f"loudness only {fallback.sum() / total * 100:.0f}%")


if __name__ == "__main__":
    main()
