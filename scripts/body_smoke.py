"""Fake headset over LiveKit (`make body-smoke`): the whole body path without a Quest.

A Python LiveKit participant plays the headset, the way the Quest will: it asks the bot for a session
(POST /start {"transport": "livekit"}), joins the room, says hello, sends a room with a couch and a table, streams
head poses at 15 Hz, and acts out the intents it gets (walking takes 2 s, then it reports arriving). Then it
speaks a few recorded lines. The bot runs in its own process: a `make headset` that's already running, or one
started (and stopped) by this script.

It reports, per turn:
- voice-to-voice over LiveKit: end of its speech to the first sound of her reply;
- the speaking_state brackets around her voice;
- every intent and emotion, with when it arrived relative to the start of her voice;
- what the director did while it was talking (gaze, nods).
Timings go to data/metrics/body-smoke.jsonl. Needs `make server` and `make livekit` running.
`--recorded` speaks the voice smoke test's recorded lines (a real voice) instead of the synthesized ones.
`--capture` also keeps what the headset would get of her, with when each piece arrived: her voice (voice.pcm, 16-bit
mono at 24 kHz) and every message (capture.json), in data/body-smoke/capture/, so the headset's mouth timing can be
replayed on it (`make quest-mouth-timing`).
"""

import asyncio
import base64
import json
import statistics
import subprocess
import sys
import time

import httpx
import numpy as np
import soundfile as sf
import soxr
from livekit import rtc
from server.config import load_config, repo_path
from server.metrics.recorder import record
from server.protocol.messages import (
    Anchor,
    BodyState,
    HeadPose,
    Hello,
    IntentStatus,
    Quat,
    Room,
    Seat,
    Vec3,
    to_wire,
)
from server.voice.bot import lan_ip

OUT_DIR = repo_path("data/body-smoke")
LINES = [
    "hey, come sit with me on the couch",
    "what do you think of that table over there",
    "okay, you can get up now if you want",
]
IN_RATE, OUT_RATE, FRAME_MS = 16000, 24000, 20
SPEECH_RMS = 400  # int16 RMS above this counts as her voice
QUIET_AFTER_REPLY_S = 1.5
REPLY_TIMEOUT_S = 25.0
ROOM = Room(anchors=[
    Anchor(id="couch_1", label="couch", center=Vec3(x=2.5, y=0.4, z=0.5), size=Vec3(x=2.0, y=0.8, z=0.9), yaw=-90,
           seats=[Seat(position=Vec3(x=2.4, y=0.45, z=0.1), yaw=-90), Seat(position=Vec3(x=2.4, y=0.45, z=0.9), yaw=-90)]),
    Anchor(id="table_1", label="table", center=Vec3(x=0.0, y=0.4, z=3.0), size=Vec3(x=1.2, y=0.75, z=0.7), yaw=0),
    Anchor(id="window_frame_1", label="window_frame", center=Vec3(x=-2.5, y=1.4, z=2.0), size=Vec3(x=0.0, y=1.2, z=1.0),
           yaw=90),
    Anchor(id="floor_1", label="floor", center=Vec3(x=0, y=0, z=1.5), size=Vec3(x=6, y=0, z=5), yaw=0),
])


def recorded_clips() -> tuple[list[str], list[np.ndarray]]:
    """`--recorded`: the voice smoke test's lines in a real man's voice (data/voice-smoke/). Smart Turn hears real
    speech end the way it hears yours; it hears the synthesized lines as unfinished and waits out the full
    turn.smart_turn.max_silence_secs, which hides how fast hearing is."""
    from scripts.voice_smoke import USER_LINES

    paths = [repo_path("data/voice-smoke") / f"user-{i}.wav" for i in range(len(USER_LINES))]
    if not all(p.exists() for p in paths):
        raise SystemExit("no recorded clips in data/voice-smoke/: run `make voice-smoke` once")
    return USER_LINES, [sf.read(p, dtype="int16")[0] for p in paths]


def user_clips() -> list[np.ndarray]:
    """16 kHz int16 clips of the lines, voiced once by MiniCPM and kept in data/body-smoke/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [OUT_DIR / f"user-{i}.wav" for i in range(len(LINES))]
    if not all(p.exists() for p in paths):  # only then load MiniCPM here (~12 GB); the bot has its own copy
        from server.voice import minicpm, mlx_thread
        from server.voice.bot import load_voice

        for path, line in zip(paths, LINES):
            audio = mlx_thread.run_sync(load_voice().speak, line)
            sf.write(path, soxr.resample(audio, minicpm.SAMPLE_RATE, IN_RATE), IN_RATE, subtype="PCM_16")
    return [sf.read(p, dtype="int16")[0] for p in paths]


def bot_running(base: str) -> bool:
    try:
        return "livekit" in httpx.get(f"{base}/status", timeout=2).json().get("transports", [])
    except (httpx.HTTPError, ValueError):
        return False


def start_bot(base: str) -> subprocess.Popen:
    log = open(OUT_DIR / "bot.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "server.voice.bot", "--headset"], stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 180
    while not bot_running(base):
        if proc.poll() is not None or time.monotonic() > deadline:
            raise SystemExit(f"the bot didn't start; see {OUT_DIR / 'bot.log'}")
        time.sleep(1)
    return proc


class FakeHeadset:
    def __init__(self) -> None:
        self.room = rtc.Room()
        self.received: list[tuple[float, dict]] = []
        self.her_voice: list[tuple[float, float]] = []  # (time, rms) of every audio frame from her
        self.capture: list[tuple[float, bytes]] | None = [] if "--capture" in sys.argv else None
        self.body = BodyState(position=Vec3(x=0.0, y=0.0, z=1.8), yaw=180, posture="standing")
        self._source = rtc.AudioSource(IN_RATE, 1)
        self._tasks: list[asyncio.Task] = []

        @self.room.on("data_received")
        def on_data(packet: rtc.DataPacket):
            message = json.loads(packet.data)
            self.received.append((time.perf_counter(), message))
            if message.get("type") == "intent" and message["layer"] == "locomotion":
                self._tasks.append(asyncio.create_task(self._act(message)))

        @self.room.on("participant_connected")
        def on_participant(participant):  # the bot joined after us; LiveKit doesn't replay data, so say it again
            self._tasks.append(asyncio.create_task(self.announce()))

        @self.room.on("track_subscribed")
        def on_track(track: rtc.Track, publication, participant):
            if track.kind == rtc.TrackKind.KIND_AUDIO:
                self._tasks.append(asyncio.create_task(self._listen(track)))

    async def connect(self, url: str, token: str) -> None:
        await self.room.connect(url, token)
        track = rtc.LocalAudioTrack.create_audio_track("mic", self._source)
        await self.room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
        if self.room.remote_participants:  # the bot is already in the room
            await self.announce()
        self._tasks.append(asyncio.create_task(self._poses()))

    async def announce(self) -> None:
        await self.send(Hello(client="body-smoke", avatar_height=1.68))
        await self.send(ROOM)
        await self.send(self.body)

    async def send(self, message, reliable: bool = True) -> None:
        await self.room.local_participant.publish_data(json.dumps(to_wire(message)), reliable=reliable)

    async def speak(self, pcm: np.ndarray) -> float:
        """Stream a clip at real-time pace, then a little silence. Returns when the speech ended."""
        per_frame = IN_RATE * FRAME_MS // 1000
        next_at = time.perf_counter()
        for start in range(0, len(pcm), per_frame):
            chunk = np.pad(pcm[start:start + per_frame], (0, max(0, per_frame - len(pcm[start:start + per_frame]))))
            await self._source.capture_frame(rtc.AudioFrame(chunk.tobytes(), IN_RATE, 1, per_frame))
            next_at += FRAME_MS / 1000
            await asyncio.sleep(max(0.0, next_at - time.perf_counter()))
        return time.perf_counter()

    async def silence_until_reply_ends(self, since: float) -> tuple[float | None, float | None]:
        """Keep the mic open (silence) until her reply has finished. Returns (first sound, last sound)."""
        per_frame = IN_RATE * FRAME_MS // 1000
        quiet = np.zeros(per_frame, dtype=np.int16).tobytes()
        deadline = since + REPLY_TIMEOUT_S
        while time.perf_counter() < deadline:
            await self._source.capture_frame(rtc.AudioFrame(quiet, IN_RATE, 1, per_frame))
            await asyncio.sleep(FRAME_MS / 1000)
            voiced = [t for t, rms in self.her_voice if t > since and rms > SPEECH_RMS]
            if voiced and time.perf_counter() - voiced[-1] > QUIET_AFTER_REPLY_S:
                return voiced[0], voiced[-1]
        voiced = [t for t, rms in self.her_voice if t > since and rms > SPEECH_RMS]
        return (voiced[0], voiced[-1]) if voiced else (None, None)

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        await self.room.disconnect()

    async def _listen(self, track: rtc.Track) -> None:
        async for event in rtc.AudioStream(track, sample_rate=OUT_RATE, num_channels=1):
            samples = np.frombuffer(event.frame.data, dtype=np.int16).astype(np.float32)
            self.her_voice.append((time.perf_counter(), float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0))
            if self.capture is not None:
                self.capture.append((time.perf_counter(), bytes(event.frame.data)))

    def save_capture(self, since: float) -> None:
        """Her voice as it arrived (voice.pcm, and when each frame did) and every message, times from `since`."""
        out = OUT_DIR / "capture"
        out.mkdir(parents=True, exist_ok=True)
        (out / "voice.pcm").write_bytes(b"".join(data for _, data in self.capture))
        (out / "capture.json").write_text(json.dumps({
            "rate": OUT_RATE,
            "frames": [[round(t - since, 4), len(data) // 2] for t, data in self.capture],
            "messages": [[round(t - since, 4), message] for t, message in self.received],
        }))
        print(f"captured {sum(len(d) for _, d in self.capture) / 2 / OUT_RATE:.0f} s of her voice to {out}")

    async def _poses(self) -> None:
        start = time.perf_counter()
        while True:  # standing at the origin, facing +Z, with a little head sway
            t = time.perf_counter() - start
            yaw = np.radians(8 * np.sin(t / 3))
            pose = HeadPose(head_position=Vec3(x=0.0, y=1.65, z=0.0),
                            head_rotation=Quat(x=0.0, y=float(np.sin(yaw / 2)), z=0.0, w=float(np.cos(yaw / 2))),
                            t=round(t, 3))
            await self.send(pose, reliable=False)
            await asyncio.sleep(1 / 15)

    async def _act(self, intent: dict) -> None:
        """What the Unity motor layer would do, minus the animation."""
        await self.send(IntentStatus(id=intent["id"], status="started"))
        await self.send(self.body.model_copy(update={"posture": "walking", "anchor": None}))
        await asyncio.sleep(2.0)
        target, action = intent.get("target") or {}, intent["action"]
        if action == "sit_on" and target.get("anchor") in {a.id for a in ROOM.anchors}:
            seat = next(a for a in ROOM.anchors if a.id == target["anchor"]).seats[0]
            self.body = BodyState(position=seat.position, yaw=seat.yaw, posture="sitting", anchor=target["anchor"])
        elif action == "lean_on":
            self.body = self.body.model_copy(update={"posture": "leaning", "anchor": target.get("anchor")})
        elif action == "walk_to" and target.get("point"):
            p = target["point"]
            self.body = BodyState(position=Vec3(**p), yaw=self.body.yaw, posture="standing")
        elif action == "walk_to" and target.get("anchor"):
            a = next(a for a in ROOM.anchors if a.id == target["anchor"])
            self.body = BodyState(position=Vec3(x=a.center.x - 0.8, y=0, z=a.center.z), yaw=90, posture="standing")
        else:  # stand, idle, turn_to
            self.body = self.body.model_copy(update={"posture": "standing", "anchor": None})
        await self.send(self.body)
        await self.send(IntentStatus(id=intent["id"], status="arrived"))


def describe(message: dict) -> str:
    if message["type"] == "intent":
        target = message.get("target") or {}
        where = target.get("anchor") or ("them" if target.get("kind") == "user" else
                                         "a point" if target.get("point") else "")
        what = message["name"] or message["action"]
        return f"{message['source']}:{what}{f' → {where}' if where else ''}"
    if message["type"] == "emotion":
        return f"emotion:{message['name']}"
    if message["type"] == "mouth":
        frames = len(base64.b64decode(message["frames"])) // max(len(message["shapes"]), 1)
        return f"mouth: {frames / message['fps']:.1f} s of lips, onsets {[round(o, 2) for o in message['onsets']]}"
    return f"speaking:{message['state']}"


def report_window(headset: FakeHeadset, start: float, end: float, voice_at: float | None) -> list[str]:
    lines = []
    for t, message in headset.received:
        if start <= t < end:
            rel = f"{t - voice_at:+.2f} s" if voice_at else f"{t - start:.2f} s"
            lines.append(f"    {rel:>8}  {describe(message)}")
    return lines


async def run(base: str, lines: list[str], clips: list[np.ndarray]) -> bool:
    session = httpx.post(f"{base}/start", json={"transport": "livekit"}, timeout=10).json()
    headset = FakeHeadset()
    joined = time.perf_counter()
    await headset.connect(session["url"], session["token"])
    print(f"\njoined {session['url']} as the headset; waiting for her greeting…")
    first, last = await headset.silence_until_reply_ends(joined)
    print(f"greeting: {'first sound after %.1f s' % (first - joined) if first else 'none heard'}")
    print("\n".join(report_window(headset, joined, (last or time.perf_counter()) + QUIET_AFTER_REPLY_S, first)))

    latencies = []
    for line, clip in zip(lines, clips):
        started = time.perf_counter()
        ended = await headset.speak(clip)
        first, last = await headset.silence_until_reply_ends(ended)
        print(f"\nyou › {line}")
        if first is None:
            print("  (no reply heard)")
            continue
        latency = (first - ended) * 1000
        latencies.append(latency)
        record("body-smoke", {"voice_to_voice": latency})
        print(f"  voice-to-voice over LiveKit {latency:.0f} ms; her voice {last - first:.1f} s")
        print("  while you spoke:")
        print("\n".join(report_window(headset, started, ended, None)) or "    (nothing)")
        print("  her reply (times relative to her first sound):")
        print("\n".join(report_window(headset, ended, last + QUIET_AFTER_REPLY_S, first)) or "    (nothing)")

    print(f"\nwhere she ended up: {headset.body.posture}{f' on {headset.body.anchor}' if headset.body.anchor else ''}")
    kinds = [m for _, m in headset.received]
    checks = {
        "her voice arrived": bool(latencies),
        "speaking_state started/stopped": {"started", "stopped"} <= {m.get("state") for m in kinds},
        "director looked at them": any(m.get("source") == "director" and m.get("action") == "look_at" for m in kinds),
        "every anchor she named is real": all((m.get("target") or {}).get("anchor") in (None, *(a.id for a in ROOM.anchors))
                                              for m in kinds if m.get("type") == "intent"),
    }
    brain_moves = [describe(m) for m in kinds if m.get("source") == "brain" and m.get("layer") == "locomotion"]
    print(f"her own moves (tags): {', '.join(brain_moves) or 'none this run (the brain decides; not a failure)'}")
    for name, ok in checks.items():
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if latencies:
        print(f"voice-to-voice over LiveKit: median {statistics.median(latencies):.0f} ms over {len(latencies)} turns")

    if headset.capture is not None:
        headset.save_capture(joined)
    await headset.close()
    return all(checks.values())


def main() -> None:
    cfg = load_config()["transport"]
    host, port = lan_ip(), cfg["livekit"]["port"]
    try:
        httpx.get(f"http://{host}:{port}", timeout=2)
    except httpx.HTTPError:
        raise SystemExit(f"no LiveKit server at {host}:{port}: run `make livekit` in another terminal")
    lines, clips = recorded_clips() if "--recorded" in sys.argv else (LINES, user_clips())
    base = f"http://{host}:{cfg['port']}"
    proc = None if bot_running(base) else start_bot(base)
    try:
        ok = asyncio.run(run(base, lines, clips))
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=20)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
