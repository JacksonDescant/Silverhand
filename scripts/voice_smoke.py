"""Scripted voice test (`make voice-smoke`): the whole voice pipeline without a browser.

A synthesized user speaks a few lines at real-time pace, with silence between them. The user voice is a man's,
made with VoiceDesign, so it can't be mistaken for hers. Her replies are captured, transcribed with Parakeet,
and timed from the end of the user's audio to her first audio chunk. That's voice-to-voice minus the
browser's playout buffer (a few tens of ms).

Results are printed, her replies are saved as WAVs in data/voice-smoke/, and timings are logged to
data/metrics/voice-smoke-<brain profile>.jsonl. Needs `make server` running and a voice (`make voice-pick`,
or SILVERHAND_TRY_VOICE=<candidate>).
"""

import asyncio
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
)
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from server.config import load_config, local_model_path, profile_name_for, repo_path
from server.metrics.recorder import record
from server.voice import mlx_thread
from server.voice.bot import build_stages, reference_voice
from server.voice.stt import load_parakeet, transcribe

OUT_DIR = repo_path("data/voice-smoke")
USER_VOICE = "A man in his thirties with a relaxed, casual, mid-pitched voice. Natural American English."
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
    """16 kHz int16 clips of the user's lines, synthesized once and cached."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [OUT_DIR / f"user-{i}.wav" for i in range(len(USER_LINES))]
    if not all(p.exists() for p in paths):
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model

        designer = mlx_thread.run_sync(load_model, local_model_path(load_config()["tts"]["voice_design_model"]))
        for path, line in zip(paths, USER_LINES):
            def synthesize():
                mx.random.seed(7)
                return list(designer.generate_voice_design(text=line, instruct=USER_VOICE, language="english"))

            results = mlx_thread.run_sync(synthesize)
            audio = np.concatenate([np.array(r.audio, dtype=np.float32) for r in results])
            sf.write(path, soxr.resample(audio, designer.sample_rate, IN_RATE), IN_RATE, subtype="PCM_16")
        del designer
    return [sf.read(p, dtype="int16")[0] for p in paths]


class ReplyCapture(FrameProcessor):
    """Sits where the output transport would be. It records when her audio arrives and what it sounds like, and
    emits the bot started/stopped speaking frames a real transport would, so the session log and history work."""

    def __init__(self) -> None:
        super().__init__()
        self.turn_start: float | None = None
        self.first_audio: float | None = None
        self.last_audio: float | None = None
        self.audio: list[bytes] = []
        self.sample_rate = 24000

    def begin_turn(self, user_audio_end: float) -> None:
        self.turn_start, self.first_audio, self.last_audio, self.audio = user_audio_end, None, None, []

    def reply_finished(self) -> bool:
        return self.last_audio is not None and time.perf_counter() - self.last_audio > QUIET_AFTER_REPLY_S

    async def bot_stopped(self) -> None:
        for d in (FrameDirection.UPSTREAM, FrameDirection.DOWNSTREAM):
            await self.push_frame(BotStoppedSpeakingFrame(), d)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame) and self.turn_start is not None:
            now = time.perf_counter()
            if self.first_audio is None:
                self.first_audio = now
                for d in (FrameDirection.UPSTREAM, FrameDirection.DOWNSTREAM):
                    await self.push_frame(BotStartedSpeakingFrame(), d)
            self.last_audio = now
            self.audio.append(frame.audio)
            self.sample_rate = frame.sample_rate
        await self.push_frame(frame, direction)


class ScriptedUser(FrameProcessor):
    """Plays the user's lines at real-time pace, sending silence while she replies, like a live microphone."""

    def __init__(self, clips: list[np.ndarray], capture: ReplyCapture, results: list[dict]) -> None:
        super().__init__()
        self._clips, self._capture, self._results = clips, capture, results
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
        for line, clip in zip(USER_LINES, self._clips):
            await self._send(clip)
            self._capture.begin_turn(time.perf_counter())
            waited = 0.0
            while not self._capture.reply_finished() and waited < REPLY_TIMEOUT_S:
                await self._silence(0.1)
                waited += 0.1
            await self._capture.bot_stopped()
            self._results.append({"user": line, "first_audio": self._capture.first_audio, "turn_start": self._capture.turn_start,
                                  "audio": b"".join(self._capture.audio), "rate": self._capture.sample_rate})
        self.done.set()


async def run() -> tuple[list[dict], Path]:
    clips = user_audio()
    stages = build_stages(*reference_voice())
    capture, results = ReplyCapture(), []
    user = ScriptedUser(clips, capture, results)
    await stages.brain.warm_up()
    worker = PipelineWorker(
        stages.pipeline(user, capture),
        params=PipelineParams(audio_in_sample_rate=IN_RATE, audio_out_sample_rate=24000, enable_metrics=True),
        idle_timeout_secs=None,
    )
    runner = WorkerRunner(handle_sigint=True)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    await user.done.wait()
    await worker.cancel()
    await running
    for result, stats in zip(results, stages.brain.stats_log):
        result["stats"] = stats
    return results, stages.brain.session.path


def main() -> None:
    cfg = load_config()
    reference_voice()
    load_parakeet(local_model_path(cfg["stt"]["model"]))
    results, session_path = asyncio.run(run())

    parakeet = load_parakeet(local_model_path(cfg["stt"]["model"]))
    latencies = []
    print()
    for i, r in enumerate(results):
        pcm = np.frombuffer(r["audio"], dtype=np.int16)
        if r["first_audio"] is None or not len(pcm):
            print(f"you › {r['user']}\n  (no reply)\n")
            continue
        latency_ms = (r["first_audio"] - r["turn_start"]) * 1000
        latencies.append(latency_ms)
        sf.write(OUT_DIR / f"reply-{i}.wav", pcm, r["rate"], subtype="PCM_16")
        pcm16k = soxr.resample(pcm.astype(np.float32) / 32768, r["rate"], IN_RATE)
        heard = mlx_thread.run_sync(transcribe, parakeet, (pcm16k * 32767).astype(np.int16).tobytes()).text
        stats = r.get("stats", {})
        print(f"you › {r['user']}\nher › {heard}\n  voice-to-voice {latency_ms:.0f} ms · brain ttft {stats.get('llm_ttft_ms', 0):.0f} ms "
              f"({stats.get('cached_tokens', 0)}/{stats.get('prompt_tokens', 0)} cached)\n")
        record(f"voice-smoke-{profile_name_for(stats.get('brain', '')) or 'custom'}", {"voice_to_voice": latency_ms,
               "llm_ttft": stats.get("llm_ttft_ms", 0)}, **stats)

    if latencies:
        print(f"voice-to-voice: median {statistics.median(latencies):.0f} ms, max {max(latencies):.0f} ms over {len(latencies)} turns")
    brain_rss = 0
    for proc in psutil.process_iter():
        try:
            if "mlx_vlm.server" in " ".join(proc.cmdline()):
                brain_rss += proc.memory_info().rss
        except psutil.Error:
            continue
    import mlx.core as mx

    print(f"memory: voice process peak {mx.get_peak_memory() / 2**30:.1f} GB MLX + {psutil.Process().memory_info().rss / 2**30:.1f} GB RSS; "
          f"brain server {brain_rss / 2**30:.1f} GB RSS")
    print(f"replies saved in {OUT_DIR}")
    print(f"session log: {session_path}")


if __name__ == "__main__":
    main()
