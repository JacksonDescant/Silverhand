"""Scripted voice test (`make voice-smoke`): the whole voice pipeline without a browser.

A recorded user speaks a few lines at real-time pace, with silence between them. The clips in
data/voice-smoke/user-*.wav are a man's voice, so they can't be mistaken for hers; if they're missing, they're
regenerated in her voice.

For each reply it measures:
- voice-to-voice: from the end of the user's audio to her first audio chunk. That's the real figure minus the
  browser's playout buffer (a few tens of ms).
- stalls: silences opened mid-reply because the next chunk wasn't ready when the previous one finished playing.
- word error: her audio is transcribed back by Parakeet and compared with what she wrote.

The model is omni.model (qwen) unless MODEL=minicpm. Results are printed, her replies are saved as WAVs in
data/voice-smoke/, and timings are logged to data/metrics/voice-smoke-<model>.jsonl.
"""

import argparse
import asyncio
import hashlib
import json
import random
import re
import statistics
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import soxr
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
)
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from server.config import load_config, repo_path
from server.metrics.recorder import record
from server.voice import minicpm, mlx_thread, omni
from server.voice.session_log import metrics_name
from server.voice.bot import build_stages, ears, load_voice

OUT_DIR = repo_path("data/voice-smoke")
USER_LINES = [
    "hey, what's up",
    "i'm thinking about getting a cat, but my apartment is kind of small",
    "what would you name it",
    "wait, why did you say you hate cats earlier",
    "okay, i should probably go eat something",
]
IN_RATE, FRAME_MS = 16000, 20
QUIET_AFTER_REPLY_S = 1.5  # her reply counts as finished after this long without new audio
REPLY_TIMEOUT_S = 20.0


def user_audio() -> list[np.ndarray]:
    """16 kHz int16 clips of the user's lines."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [OUT_DIR / f"user-{i}.wav" for i in range(len(USER_LINES))]
    for path, line in zip(paths, USER_LINES):
        if not path.exists():
            audio = mlx_thread.run_sync(load_voice().speak, line)
            sf.write(path, soxr.resample(audio, minicpm.SAMPLE_RATE, IN_RATE), IN_RATE, subtype="PCM_16")
    return [sf.read(p, dtype="int16")[0] for p in paths]


def wer(ref: str, hyp: str) -> float:
    r, h = (re.sub(r"[^a-z' ]", " ", s.lower().replace("’", "'")).split() for s in (ref, hyp))
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(h) + 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return dp[len(h)] / max(len(r), 1)


class ReplyCapture(FrameProcessor):
    """Sits where the output transport would be. It records when her audio arrives, what it sounds like and what
    it says, and emits the bot started/stopped speaking frames a real transport would, so the session log and
    history work."""

    def __init__(self) -> None:
        super().__init__()
        self.turn_start: float | None = None
        self.first_audio: float | None = None
        self.last_audio: float | None = None
        self.audio: list[bytes] = []
        self.text: list[str] = []
        self.sample_rate = minicpm.SAMPLE_RATE
        self.plays_until = 0.0  # when the audio received so far would finish playing
        self.stalls: list[float] = []

    def begin_turn(self, user_audio_end: float) -> None:
        self.turn_start, self.first_audio, self.last_audio, self.audio = user_audio_end, None, None, []
        self.text, self.stalls = [], []

    def reply_finished(self) -> bool:
        """Quiet for a while after her audio would have finished playing. A chunk's audio arrives all at once, so
        counting from its arrival would end the turn while the next chunk is still being voiced."""
        return self.last_audio is not None and time.perf_counter() - self.plays_until > QUIET_AFTER_REPLY_S

    async def bot_stopped(self) -> None:
        for d in (FrameDirection.UPSTREAM, FrameDirection.DOWNSTREAM):
            await self.push_frame(BotStoppedSpeakingFrame(), d)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame) and self.turn_start is not None:
            now = time.perf_counter()
            if self.first_audio is None:
                self.first_audio, self.plays_until = now, now
                for d in (FrameDirection.UPSTREAM, FrameDirection.DOWNSTREAM):
                    await self.push_frame(BotStartedSpeakingFrame(), d)
            elif now > self.plays_until + 0.05:
                self.stalls.append(now - self.plays_until)
            self.plays_until = max(self.plays_until, now) + len(frame.audio) / 2 / frame.sample_rate
            self.last_audio = now
            self.audio.append(frame.audio)
            self.sample_rate = frame.sample_rate
        elif isinstance(frame, TTSTextFrame) and self.turn_start is not None:
            self.text.append(frame.text)
        await self.push_frame(frame, direction)


class ScriptedUser(FrameProcessor):
    """Plays the user's lines at real-time pace, sending silence while she replies, like a live microphone.
    `cut_in` maps a line's index to how many seconds of her reply to it play before the next line starts over her."""

    def __init__(self, clips: list[np.ndarray], capture: ReplyCapture, results: list[dict],
                 lines: list[str] = USER_LINES, cut_in: dict[int, float] | None = None) -> None:
        super().__init__()
        self._clips, self._capture, self._results = clips, capture, results
        self._lines, self._cut_in = lines, cut_in or {}
        self.done = asyncio.Event()
        self._samples_per_frame = IN_RATE * FRAME_MS // 1000
        self._next_frame_at = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self.create_task(self._converse(), "scripted_user")

    async def _send(self, pcm: np.ndarray) -> None:
        for start in range(0, len(pcm), self._samples_per_frame):
            chunk = pcm[start : start + self._samples_per_frame]
            chunk = np.pad(chunk, (0, self._samples_per_frame - len(chunk)))
            await self.push_frame(InputAudioRawFrame(audio=chunk.tobytes(), sample_rate=IN_RATE, num_channels=1))
            self._next_frame_at += FRAME_MS / 1000
            await asyncio.sleep(max(0.0, self._next_frame_at - time.perf_counter()))

    async def _silence(self, seconds: float) -> None:
        await self._send(np.zeros(int(IN_RATE * seconds), dtype=np.int16))

    async def _converse(self) -> None:
        self._next_frame_at = time.perf_counter()
        await self._silence(1.0)
        for i, (line, clip) in enumerate(zip(self._lines, self._clips)):
            await self._send(clip)
            self._capture.begin_turn(time.perf_counter())
            waited, cut = 0.0, self._cut_in.get(i)
            while not self._capture.reply_finished() and waited < REPLY_TIMEOUT_S:
                if cut is not None and self._capture.first_audio is not None and \
                        time.perf_counter() - self._capture.first_audio >= cut:
                    break  # the next line starts over her
                await self._silence(0.1)
                waited += 0.1
            capture = self._capture
            if cut is None:
                await capture.bot_stopped()
            self._results.append({"user": line, "first_audio": capture.first_audio, "turn_start": capture.turn_start,
                                  "audio": b"".join(capture.audio), "rate": capture.sample_rate,
                                  "said": " ".join(capture.text), "stalls": list(capture.stalls), "cut_in": cut})
            # Until the next line ends, her audio belongs to no turn: a reply to half a line that's then cut off
            # (Smart Turn hears "Okay." as finished) once went down as a 3 s stall in the turn before.
            capture.turn_start = None
        self.done.set()


async def run() -> tuple[list[dict], Path]:
    clips = user_audio()
    stages = build_stages(memory_user=load_config()["memory"]["user_id"])
    capture, results = ReplyCapture(), []
    user = ScriptedUser(clips, capture, results)
    await stages.brain.warm_up()
    worker = PipelineWorker(
        stages.pipeline(user, capture),
        params=PipelineParams(audio_in_sample_rate=IN_RATE, audio_out_sample_rate=minicpm.SAMPLE_RATE, enable_metrics=True),
        idle_timeout_secs=None,
    )
    runner = WorkerRunner(handle_sigint=True)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        await user.done.wait()
        await worker.cancel()
        await running
    finally:
        if not running.done():
            await worker.cancel()
            await running
        await stages.brain.close_memory()
    for result, stats in zip(results, stages.brain.stats_log):
        result["stats"] = stats
    return results, stages.brain.session.path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-first", type=int, help="Qwen initial audio frames for this trial only")
    parser.add_argument("--memory-profile", default="voice-smoke-synthetic",
                        help="Isolated profile for scripted facts; defaults to voice-smoke-synthetic")
    parser.add_argument("--report", type=Path, help="Save trial settings and per-turn results as JSON")
    parser.add_argument("--seed", type=int, help="Seed Python, NumPy and MLX for a repeatable trial")
    parser.add_argument("--reply-dir", type=Path, default=OUT_DIR,
                        help="Separate reply WAV directory so comparisons do not overwrite each other")
    args = parser.parse_args()
    if args.code_first is not None and args.code_first < 1:
        parser.error("--code-first must be positive")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    cfg = load_config()
    cfg["memory"]["user_id"] = args.memory_profile
    if args.code_first is not None:
        cfg["omni"]["qwen"]["code_first"] = args.code_first
    if args.seed is not None:
        import mlx.core as mx

        random.seed(args.seed)
        np.random.seed(args.seed)
        mx.random.seed(args.seed)
    results, session_path = asyncio.run(run())
    args.reply_dir.mkdir(parents=True, exist_ok=True)

    hear = ears()["ears"]
    latencies, stalls, errors = [], [], []
    report = []
    print()
    for i, r in enumerate(results):
        pcm = np.frombuffer(r["audio"], dtype=np.int16)
        if r["first_audio"] is None or not len(pcm):
            print(f"you › {r['user']}\n  (no reply)\n")
            report.append({"input": r["user"], "replied": False})
            continue
        latency_ms = (r["first_audio"] - r["turn_start"]) * 1000
        latencies.append(latency_ms)
        sf.write(args.reply_dir / f"reply-{i}.wav", pcm, r["rate"], subtype="PCM_16")
        pcm16k = soxr.resample(pcm.astype(np.float32) / 32768, r["rate"], IN_RATE)
        heard = mlx_thread.run_sync(hear, pcm16k.astype(np.float32)).text
        errors.append(wer(r["said"], heard))
        stalls += r["stalls"]
        stats = r.get("stats", {})
        report.append({"input": r["user"], "replied": True, "voice_to_voice_ms": latency_ms,
                       "stalls_ms": [s * 1000 for s in r["stalls"]], "word_error": errors[-1], "stats": stats})
        stalled = f"{len(r['stalls'])} stalls, longest {max(r['stalls']) * 1000:.0f} ms" if r["stalls"] else "no stalls"
        print(f"you › {r['user']}\nher › {heard}\n  voice-to-voice {latency_ms:.0f} ms · {stalled} · word error {errors[-1]:.0%} · "
              f"brain ttft {stats.get('llm_ttft_ms', 0):.0f} ms ({stats.get('cached_tokens', 0)}/{stats.get('prompt_tokens', 0)} cached)\n")
        record(f"voice-smoke-{metrics_name(stats.get('brain', ''))}", {"voice_to_voice": latency_ms,
               "llm_ttft": stats.get("llm_ttft_ms", 0)}, **stats)

    if latencies:
        print(f"voice-to-voice: median {statistics.median(latencies):.0f} ms, max {max(latencies):.0f} ms over {len(latencies)} turns")
        print(f"stalls mid-reply: {len(stalls)}{f', longest {max(stalls) * 1000:.0f} ms' if stalls else ''}; "
              f"her speech vs her words: {statistics.mean(errors):.1%} word error")
    import mlx.core as mx

    print(f"memory ({omni.configured()}): peak {mx.get_peak_memory() / 2**30:.1f} GB MLX, "
          f"{psutil.Process().memory_info().rss / 2**30:.1f} GB RSS")
    print(f"replies saved in {args.reply_dir}")
    print(f"session log: {session_path}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        provenance = OUT_DIR / "input-provenance.txt"
        args.report.write_text(json.dumps({"model": omni.configured(), "qwen": cfg["omni"]["qwen"],
            "seed": args.seed,
            "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(OUT_DIR.glob("user-*.wav"))},
            "memory_profile": args.memory_profile, "session": str(session_path),
            "reply_dir": str(args.reply_dir),
            "input_provenance": provenance.read_text().strip() if provenance.exists() else "unspecified",
            "results": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
