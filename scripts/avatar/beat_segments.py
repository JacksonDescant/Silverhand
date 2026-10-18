"""Cut BEAT conversation mocap into her talking and calm clips (docs/animations.md).

    uv run python -m scripts.avatar.beat_segments    # -> client-unity/Imports/Mocap/BEAT/Clips/*.bvh

BEAT (huggingface.co/datasets/H-Liu1997/BEAT) records people in real 10-minute conversations with a director, with
a word-level transcript of the speaker. Real conversational body language is what Mixamo's acted clips lack.
- Talking: her words are merged into speech runs (gaps under 0.6 s) and cut into pieces of 8-15 s. She gestures a
  lot (the dataset was made for gesture research), so the pieces with the most typical arm motion are kept rather
  than the biggest.
- Calm: she talks ~85% of the time and never pauses longer than 1.6 s, so there's no listening to cut. The 8 s
  stretches where her arms move least (about half her average) are her stance instead, while she listens or
  idles; Unity calms her arms further while she's quiet (HumanoidBody).
Stretches where her hips wander more than 25 cm from their average (she walked) are skipped, and each clip starts and
ends where her hips are near their average, so one clip crossfades into the next without sliding her. Each is
written as its own BVH at 30 fps with her hips centred on the origin and turned to face +Z, and lifted so her
feet stand on y = 0 (BEAT puts the hips at 0);
scripts/blender/beat_clips.py turns them into FBXs for Unity (Editor/BodyAnimation.cs).

Her face comes from the same moments: BEAT also captured the speaker's face as ARKit blendshape weights (the
recording's .json, 60 fps). face.json holds each clip's face at 30 fps, frame for frame with its body, as base64
bytes (weight x 255) per clip; FaceDriver plays it in sync with whichever body clip is playing.
"""

import base64
import io
import json
import re

import numpy as np
from scipy.spatial.transform import Rotation

from server.config import REPO_ROOT

BEAT = REPO_ROOT / "client-unity" / "Imports" / "Mocap" / "BEAT"
CLIPS = BEAT / "Clips"
RECORDINGS = ["7_sophie_1_1_1", "7_sophie_1_2_2"]
MERGE_GAP = 0.6
TALK_MIN, TALK_MAX = 8.0, 15.0
CALM = 8.0
MAX_WANDER = 25.0  # cm
SEAM = 1.0  # s: how far a clip's start or end may move to where her hips are near their average
PER_RECORDING = {"talk": 8, "calm": 8}
ARMS = ["LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand"]
LEGS = ["UpLeg", "Leg", "Foot", "ForeFoot", "ToeBase"]  # hips down to the ball of each foot
FPS_STEP = 4  # 120 fps -> 30 fps


def words(path) -> list[tuple[float, float]]:
    """(start, end) of every spoken word in the TextGrid's "words" tier."""
    text = path.read_text()
    tier = text.split('name = "words"', 1)[1].split('name = "phones"', 1)[0]
    found = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', tier)
    return [(float(a), float(b)) for a, b, w in found if w.strip()]


def runs(spoken: list[tuple[float, float]]) -> list[list[float]]:
    merged = []
    for start, end in spoken:
        if merged and start - merged[-1][1] < MERGE_GAP:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def load(path) -> tuple[list[str], dict[str, int], dict[str, np.ndarray], np.ndarray, float]:
    """The BVH's hierarchy lines, each joint's first rotation column and offset from its parent (cm), the frames
    (frames x channels) and the frame time."""
    text = path.read_text()
    head, motion = text.split("\nMOTION\n", 1)
    header = head.splitlines()
    count, frame_time, data = motion.split("\n", 2)
    columns, offsets, col, name = {}, {}, 0, None
    for line in header:
        word = line.split()
        if word and word[0] in ("ROOT", "JOINT"):
            name = word[1]
        elif word and word[0] == "OFFSET" and name not in offsets:
            offsets[name] = np.array([float(v) for v in word[1:4]])
        elif word and word[0] == "CHANNELS":
            assert word[-3:] == ["Xrotation", "Yrotation", "Zrotation"], line
            columns[name] = col + int(word[1]) - 3
            col += int(word[1])
    frames = np.fromstring(data, sep=" ", dtype=np.float64).reshape(int(count.split(":")[1]), col)
    return header, columns, offsets, frames, float(frame_time.split(":")[1])


def ground(frames: np.ndarray, columns: dict[str, int], offsets: dict[str, np.ndarray]) -> float:
    """The floor's height (cm): where the lower of her feet's ankle, sole and ball joints usually is. Forward
    kinematics down each leg."""
    lowest = np.full(len(frames), np.inf)
    for side in ("Left", "Right"):
        rotation, position = Rotation.from_euler("XYZ", frames[:, 3:6], degrees=True), frames[:, 0:3]
        for joint in (side + j for j in LEGS):
            position = position + rotation.apply(offsets[joint])
            rotation = rotation * Rotation.from_euler("XYZ", frames[:, columns[joint]:columns[joint] + 3], degrees=True)
            if joint.endswith(("Foot", "ToeBase")):
                lowest = np.minimum(lowest, position[:, 1])
    return float(np.median(lowest))


def gesturing(frames: np.ndarray, columns: dict[str, int], frame_time: float) -> np.ndarray:
    """How much her arms move at each frame: the summed angular speed of her arm joints over a tenth of a second
    (frame to frame, capture jitter swamps it), degrees per second."""
    lag = round(0.1 / frame_time)
    speed = np.zeros(len(frames))
    for joint in ARMS:
        c = columns[joint]
        r = Rotation.from_euler("XYZ", frames[:, c:c + 3], degrees=True)
        speed[lag:] += np.degrees((r[lag:] * r[:-lag].inv()).magnitude()) / (lag * frame_time)
    return speed


def wander(frames: np.ndarray, a: int, b: int) -> float:
    xz = frames[a:b, [0, 2]]
    return float(np.linalg.norm(xz - xz.mean(0), axis=1).max())


def overlaps(span: tuple[int, int], others: list[tuple[int, int]]) -> bool:
    return any(span[0] < b and a < span[1] for a, b in others)


def seamless(frames: np.ndarray, a: int, b: int, frame_time: float) -> tuple[int, int]:
    """Moves the span's start and end (by up to SEAM) to where her hips are nearest their average over the span."""
    reach = int(SEAM / frame_time)
    off = np.linalg.norm(frames[a:b, [0, 2]] - frames[a:b, [0, 2]].mean(0), axis=1)
    return a + int(off[:reach].argmin()), b - reach + int(off[-reach:].argmin())


def talking(frames, frame_time, energy, speech) -> list[tuple[int, int]]:
    pieces = []
    for start, end in speech:
        while end - start >= TALK_MIN:
            pieces.append((int(start / frame_time), int(min(end, start + TALK_MAX) / frame_time)))
            start += TALK_MAX
    pieces = [seamless(frames, *p, frame_time) for p in pieces if wander(frames, *p) < MAX_WANDER]
    typical = np.median([energy[a:b].mean() for a, b in pieces])
    return sorted(sorted(pieces, key=lambda p: abs(energy[p[0]:p[1]].mean() - typical))[:PER_RECORDING["talk"]])


def calm(frames, frame_time, energy, taken) -> list[tuple[int, int]]:
    width, step = int((CALM + 2 * SEAM) / frame_time), int(1 / frame_time)
    total = np.concatenate([[0.0], np.cumsum(energy)])
    starts = np.arange(0, len(energy) - width, step)
    picked = []
    for s in starts[np.argsort((total[starts + width] - total[starts]) / width)]:
        span = (int(s), int(s) + width)
        if not overlaps(span, taken + picked) and wander(frames, *span) < MAX_WANDER:
            picked.append(seamless(frames, *span, frame_time))
            if len(picked) == PER_RECORDING["calm"]:
                break
    return sorted(picked)


def write_clip(name: str, header: list[str], frames: np.ndarray, frame_time: float, floor: float) -> None:
    """Every FPS_STEP-th frame, with the hips centred on the origin, turned so she faces +Z on average, and her
    feet on y = 0."""
    f = frames[::FPS_STEP].copy()
    f[:, 1] -= floor
    hips = Rotation.from_euler("XYZ", f[:, 3:6], degrees=True)
    forward = hips.apply([0.0, 0.0, 1.0])
    turn = Rotation.from_euler("Y", -np.arctan2(forward[:, 0].sum(), forward[:, 2].sum()))
    centre = f[:, [0, 2]].mean(0)
    f[:, 0:3] = turn.apply(f[:, 0:3] - [centre[0], 0.0, centre[1]])
    f[:, 3:6] = (turn * hips).as_euler("XYZ", degrees=True)
    body = io.StringIO()
    np.savetxt(body, f, fmt="%.4f")
    motion = f"MOTION\nFrames: {len(f)}\nFrame Time: {frame_time * FPS_STEP:.6f}\n"
    (CLIPS / f"{name}.bvh").write_text("\n".join(header) + "\n" + motion + body.getvalue())


def face_track(face: dict, a: int, b: int, frame_time: float) -> bytes:
    """The face during body frames a..b, at the clips' 30 fps: one byte per shape per frame (weight x 255)."""
    weights = np.array([f["weights"] for f in face["frames"]], dtype=np.float32)  # 60 fps, frame k at (k + 1) / 60 s
    times = np.arange(a, b, FPS_STEP) * frame_time
    rows = np.clip(np.round(times * 60).astype(int) - 1, 0, len(weights) - 1)
    return (np.clip(weights[rows], 0, 1) * 255).round().astype(np.uint8).tobytes()


def main() -> None:
    CLIPS.mkdir(exist_ok=True)
    for old in CLIPS.glob("*.bvh"):
        old.unlink()
    segments, n = [], {"talk": 0, "calm": 0}
    faces = {"fps": round(1 / (FPS_STEP / 120)), "shapes": None, "clips": {}}
    for rec in RECORDINGS:
        header, columns, offsets, frames, frame_time = load(BEAT / f"{rec}.bvh")
        face = json.loads((BEAT / f"{rec}.json").read_text()) if (BEAT / f"{rec}.json").exists() else None
        if face is not None:
            faces["shapes"] = face["names"]
        floor = ground(frames, columns, offsets)
        energy = gesturing(frames, columns, frame_time)
        talk = talking(frames, frame_time, energy, runs(words(BEAT / f"{rec}.TextGrid")))
        quiet = calm(frames, frame_time, energy, talk)
        for kind, spans in (("talk", talk), ("calm", quiet)):
            for a, b in spans:
                name = f"{kind}_{n[kind]:02d}"
                n[kind] += 1
                write_clip(name, header, frames[a:b], frame_time, floor)
                if face is not None:
                    faces["clips"][name] = base64.b64encode(face_track(face, a, b, frame_time)).decode()
                segments.append({"name": name, "recording": rec, "kind": kind,
                                 "start": round(a * frame_time, 2), "end": round(b * frame_time, 2),
                                 "arm_speed": round(float(energy[a:b].mean()), 1),
                                 "wander_cm": round(wander(frames, a, b), 1)})
        print(f"{rec}: floor {-floor:.1f} cm below the hips; {len(talk)} talking, {len(quiet)} calm; arm speed overall {energy.mean():.0f} deg/s, "
              f"talking {np.mean([energy[a:b].mean() for a, b in talk]):.0f}, "
              f"calm {np.mean([energy[a:b].mean() for a, b in quiet]):.0f}")
    (BEAT / "segments.json").write_text(json.dumps(segments, indent=1))
    if faces["clips"]:
        (BEAT / "face.json").write_text(json.dumps(faces))
        print(f"wrote face.json: {len(faces['clips'])} clips x {len(faces['shapes'])} face shapes at {faces['fps']} fps")
    total = {k: round(sum(s["end"] - s["start"] for s in segments if s["kind"] == k), 1) for k in n}
    print(f"wrote {len(segments)} clips to {CLIPS.relative_to(REPO_ROOT)}: {total['talk']} s talking, "
          f"{total['calm']} s calm")


if __name__ == "__main__":
    main()
