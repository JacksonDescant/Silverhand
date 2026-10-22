"""Generated co-speech gesture on this Mac: StreamTalk on her own replies (PLAN.md M8b, decisions row 30).

An offline experiment, never part of the live server. It answers: can a model generate her talking body from her
voice, fast enough and within the memory budget, on Apple Silicon? The user judges how it looks (the A/B scene).

    models/gesture/.venv/bin/python scripts/gesture_spike.py --device cpu   # or mps; both: --device cpu mps
    models/gesture/.venv/bin/python scripts/gesture_spike.py --video        # after Editor/GestureSpike.cs rendered

`make gesture-spike` runs it all: generation, the FBX clips (scripts/blender/smplx_clips.py), Unity's side-by-side
frames (Editor/GestureSpike.cs), and the videos with her voice (data/gesture-spike/ab-reply-N.mp4).

It needs models/gesture/ (git-ignored), set up once:
- StreamTalk (https://github.com/Xiangyue-Zhang/StreamTalk, MIT) cloned, with its all-speaker checkpoint from
  Hugging Face X-Zhang/StreamTalk in StreamTalk/checkpoints/pretrained;
- WavLM-Large (patrickvonplaten/wavlm-libri-clean-100h-large, the root model only) in wavlm-large;
- the SMPL-X neutral body model in hub/smplx_models/smplx (the copy H-Liu1997/emage_evaltools hosts, used under
  the SMPL-X non-commercial licence);
- Sophie's BEAT2 motion (H-Liu1997/BEAT2: beat_english_v2.0.0/smplxflame_30/7_sophie_* and train_test_split.csv)
  in BEAT2, which StreamTalk retrieves key poses from and seeds her motion with;
- its own Python environment, models/gesture/.venv (torch, transformers, librosa, smplx, ...), so the server's
  dependencies don't change.

StreamTalk calls CUDA directly. Instead of editing it, each run installs a shim first: .cuda() and .to("cuda") go to
the chosen device (as float32 on MPS, which has no float64), torch.cuda.synchronize waits for that device, and
CUDA autocast is off (float32). Its retrieval index of Sophie's poses is built once, on the CPU, and cached in
models/gesture/cache: StreamTalk rebuilds it on every run, putting all ~154k frames of her recordings through the
body model at once (14 GB on the CPU, 17-20 GB on the GPU), which a live body would do once, ahead of time. So the
timings and memory here are generation's. Its key-pose retrieval compares each 2-second window with all of
Sophie's poses at once (a ~3 GB tensor, twice a window); here it runs over the poses in chunks, with the same
result. Her replies are data/voice-smoke/reply-*.wav (`make voice-smoke`), copied to data/gesture-spike/voice
(another voice smoke test overwrites them) and used from there. Each
reply's motion (SMPL-X, 30 fps) goes to data/gesture-spike/<device>/, and the timings and memory to
data/gesture-spike/summary.json.
"""

import argparse
import json
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GESTURE = REPO / "models" / "gesture"
STREAMTALK = GESTURE / "StreamTalk"
SCRIPT = STREAMTALK / "Scripts" / "FM" / "TestFixedExpressions_keyposes.py"
CHECKPOINT = STREAMTALK / "checkpoints" / "pretrained" / "streamtalk_speaker_all_e0940_cfg3.pt"
WAVLM = GESTURE / "wavlm-large"
SMPLX = GESTURE / "hub" / "smplx_models" / "smplx" / "SMPLX_NEUTRAL_2020.npz"
BEAT2 = GESTURE / "BEAT2" / "beat_english_v2.0.0"
REPLIES = REPO / "data" / "voice-smoke"
OUT = REPO / "data" / "gesture-spike"
VOICE = OUT / "voice"  # the replies the motion was made from
FRAMES = REPO / "client-unity" / "Imports" / "Checks" / "spike"
FONT = "/System/Library/Fonts/Helvetica.ttc"
SPEAKER = "7_sophie_0"  # BEAT2's Sophie, whose conversation mocap her standing body already plays
INDEX = GESTURE / "cache" / f"{SPEAKER}-retrieval.npz"


def seed_motion() -> Path:
    """One of Sophie's held-out recordings: StreamTalk starts her motion from its first two seconds."""
    for line in (BEAT2 / "train_test_split.csv").read_text().splitlines():
        name, _, kind = line.partition(",")
        if name.startswith(SPEAKER) and kind.strip() == "test":
            return BEAT2 / "smplxflame_30" / f"{name}.npz"
    raise FileNotFoundError(f"no test recording of {SPEAKER} in {BEAT2}")


def cuda_shim(device: str) -> None:
    """Send StreamTalk's CUDA calls to `device` (cpu or mps)."""
    import torch

    target = torch.device(device)

    def mapped(d):
        if (isinstance(d, str) and d.startswith("cuda")) or (isinstance(d, torch.device) and d.type == "cuda"):
            return target
        return d

    tensor_to, module_to = torch.Tensor.to, torch.nn.Module.to

    def onto(tensor):  # MPS has no float64: StreamTalk moves some to the GPU before making them float32
        if target.type == "mps" and tensor.dtype == torch.float64:
            tensor = tensor_to(tensor, torch.float32)
        return tensor_to(tensor, target)

    def to_tensor(self, *args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = mapped(kwargs["device"])
        args = tuple(mapped(a) for a in args)
        if target in args or kwargs.get("device") == target:
            self = onto(self)
        return tensor_to(self, *args, **kwargs)

    def to_module(self, *args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = mapped(kwargs["device"])
        return module_to(self, *(mapped(a) for a in args), **kwargs)

    torch.Tensor.to, torch.nn.Module.to = to_tensor, to_module
    torch.Tensor.cuda = lambda self, *a, **k: onto(self)
    torch.nn.Module.cuda = lambda self, *a, **k: module_to(self, target)
    torch.cuda.synchronize = torch.mps.synchronize if target.type == "mps" else (lambda *a, **k: None)

    class Autocast(torch.autocast):
        def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
            if device_type == "cuda":
                device_type, enabled = target.type, False
            super().__init__(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    torch.autocast = Autocast


def cached_index() -> None:
    """StreamTalk's retrieval index from models/gesture/cache, built and saved there the first time."""
    import FindNearest
    import numpy as np

    build = FindNearest.MakeKDTree

    def make(**kwargs):
        if INDEX.exists():
            cached = np.load(INDEX)
            return {"kdtree": None, "poses": cached["poses"], "joints": cached["joints"]}  # the tree isn't used
        index = build(**kwargs)
        INDEX.parent.mkdir(parents=True, exist_ok=True)
        np.savez(INDEX, poses=index["poses"], joints=index["joints"])
        return index

    FindNearest.MakeKDTree = make


def build_index() -> None:
    """In a child process, on the CPU: the retrieval index, for every later run to load."""
    cuda_shim("cpu")
    sys.path[:0] = [str(STREAMTALK / "Scripts"), str(SCRIPT.parent)]
    cached_index()
    import FindNearest

    FindNearest.MakeKDTree(pid=SPEAKER, data_folder=str(BEAT2 / "smplxflame_30"),
                           csv_file=str(BEAT2 / "train_test_split.csv"), smplx_model_path=str(SMPLX))


RETRIEVAL = """        distances = torch.abs(kdtree_info['joints'] - joints.half()).sum(dim=-1)
        dists, nearest_ids = torch.min(distances, dim=-1)
"""


def nearest(poses, window, chunk=8192):
    """StreamTalk's retrieval (each frame's nearest pose of Sophie's, by summed joint distance), over the poses in
    chunks: the same minimum without the window x all-poses tensor."""
    import torch

    best, where = None, None
    for start in range(0, poses.shape[0], chunk):
        dists, ids = torch.abs(poses[start:start + chunk] - window).sum(dim=-1).min(dim=-1)
        if best is None:
            best, where = dists, ids
        else:
            closer = dists < best
            best, where = torch.where(closer, dists, best), torch.where(closer, ids + start, where)
    return best, where


def run_one(device: str, wav: Path, out: Path) -> None:
    """In a child process: StreamTalk on one reply, on `device`."""
    cuda_shim(device)
    import torch

    sys.path[:0] = [str(STREAMTALK / "Scripts"), str(SCRIPT.parent)]
    cached_index()
    sys.argv = [str(SCRIPT), str(wav), str(CHECKPOINT), "--example_motion_npz", str(seed_motion()),
                "--pid", SPEAKER, "--output_file", str(out), "--wavlm_model", str(WAVLM),
                "--smplx_model", str(SMPLX), "--retrieval_data_folder", str(BEAT2 / "smplxflame_30"),
                "--retrieval_csv_file", str(BEAT2 / "train_test_split.csv"), "--cfg_scale", "3", "--seed", "0"]
    source = SCRIPT.read_text()
    assert RETRIEVAL in source, "StreamTalk's retrieval changed: update RETRIEVAL"
    source = source.replace(RETRIEVAL, "        dists, nearest_ids = nearest(kdtree_info['joints'], joints.half())\n")
    exec(compile(source, str(SCRIPT), "exec"), {"__name__": "__main__", "__file__": str(SCRIPT), "nearest": nearest})
    print(f"peak resident {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB")  # bytes on macOS
    if device == "mps":  # live tensors, and what the driver holds for them plus its cache
        print(f"mps memory {torch.mps.current_allocated_memory() / 1e9:.2f} GB live, "
              f"{torch.mps.driver_allocated_memory() / 1e9:.2f} GB held")


def videos() -> None:
    """Each reply's side-by-side frames with her voice, labelled: data/gesture-spike/ab-reply-N.mp4."""
    import imageio_ffmpeg

    labels = [("generated (StreamTalk)", "40"), ("now (BEAT clips, crossfaded)", "w-tw-40")]
    draw = ",".join(f"drawtext=fontfile={FONT}:text='{text}':x={x}:y=h-50:fontsize=30:fontcolor=white:"
                    "box=1:boxcolor=black@0.4:boxborderw=8" for text, x in labels)
    for frames in sorted(p for p in FRAMES.iterdir() if p.is_dir()):
        voice = VOICE / f"{frames.name}.wav"
        out = OUT / f"ab-{frames.name}.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", "30",
                        "-i", str(frames / "%05d.png"), "-i", str(voice), "-vf", draw, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", "-shortest", str(out)], check=True)
        print(f"wrote {out.relative_to(REPO)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", nargs="+", default=["cpu"], choices=["cpu", "mps"])
    parser.add_argument("--video", action="store_true", help="make the side-by-side videos from Unity's frames")
    parser.add_argument("--child", nargs=3, metavar=("DEVICE", "WAV", "OUT"), help=argparse.SUPPRESS)
    parser.add_argument("--child-index", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child_index:
        build_index()
        return
    if args.child:
        run_one(args.child[0], Path(args.child[1]), Path(args.child[2]))
        return
    if args.video:
        videos()
        return
    if not INDEX.exists():
        print(f"building the retrieval index of {SPEAKER}'s poses (once) ...")
        subprocess.run([sys.executable, __file__, "--child-index"], check=True, capture_output=True)

    import shutil

    import soundfile

    if not sorted(REPLIES.glob("reply-*.wav")):
        sys.exit(f"no replies in {REPLIES.relative_to(REPO)}: run `make voice-smoke` first")
    VOICE.mkdir(parents=True, exist_ok=True)
    for old in VOICE.glob("reply-*.wav"):
        old.unlink()
    for wav in REPLIES.glob("reply-*.wav"):
        shutil.copy(wav, VOICE / wav.name)
    replies = sorted(VOICE.glob("reply-*.wav"))
    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for device in args.device:
        rows = []
        for wav in replies:
            out = OUT / device / f"{wav.stem}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            seconds = soundfile.info(wav).duration
            start = time.monotonic()
            result = subprocess.run([sys.executable, __file__, "--child", device, str(wav), str(out)],
                                    capture_output=True, text=True)
            wall = time.monotonic() - start
            log = result.stdout + result.stderr
            (out.with_suffix(".log")).write_text(log)
            if result.returncode != 0:
                print(f"{device} {wav.name}: failed (see {out.with_suffix('.log').relative_to(REPO)})")
                print("\n".join(log.splitlines()[-15:]))
                sys.exit(1)
            fps = float(re.search(r"estimated fps ([\d.]+)", log).group(1))
            rss = float(re.search(r"peak resident ([\d.]+) GB", log).group(1))
            mps = re.search(r"mps memory ([\d.]+) GB live, ([\d.]+) GB held", log)
            row = {
                "reply": wav.name,
                "audio_s": round(seconds, 2),
                "generated_fps": round(fps, 1),
                "s_per_audio_s": round(30 / fps, 3),  # seconds of work per second of her voice (motion is 30 fps)
                "wall_s": round(wall, 1),  # including loading the models and the retrieval index
                "peak_rss_gb": rss,
                "mps_live_gb": float(mps.group(1)) if mps else None,
                "mps_held_gb": float(mps.group(2)) if mps else None,
            }
            rows.append(row)
            print(f"{device} {wav.name}: {seconds:.1f} s of voice, {fps:.0f} fps generated "
                  f"({row['s_per_audio_s']:.2f} s per second of voice), {wall:.0f} s with loading")
        peak = max(r["peak_rss_gb"] for r in rows)
        summary[device] = {"replies": rows, "peak_rss_gb": round(peak, 2),
                           "median_s_per_audio_s": sorted(r["s_per_audio_s"] for r in rows)[len(rows) // 2]}
        print(f"{device}: median {summary[device]['median_s_per_audio_s']:.2f} s per second of voice, "
              f"peak resident {peak:.1f} GB")
    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
