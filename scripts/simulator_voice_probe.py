"""Synthetic speech alongside the real Unity client. Requires SILVERHAND_EDITOR_NO_MIC=1 in Unity.

Joins the client's existing local LiveKit room, supplies recorded speech, and sends explicitly marked test
movement intents. Only statuses from the existing Unity participant count; no fake motor acknowledgements.
This measures received network audio, not the physical speaker's latency or AI movement-choice accuracy.
"""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import time
import uuid

from livekit import api, rtc
import numpy as np
import soundfile as sf
import soxr

from scripts.body_smoke import FakeHeadset, IN_RATE, FRAME_MS, SPEECH_RMS
from server.config import load_config

LINES = {
    "story": "Tell me a story about a mountain in about four sentences.",
    "interrupt": "Stop talking. Just say hello.",
    "forest": "Tell me another story about a forest in about four sentences.",
    "sunshine": "Say one sentence about sunshine.",
}


class UnityAudioProbe(FakeHeadset):
    def __init__(self, unity_identity):
        super().__init__()
        self.unity_identity = unity_identity
        self.capture = []
        self.native_messages = []

        @self.room.on("data_received")
        def native(packet):
            if packet.participant and packet.participant.identity == unity_identity:
                self.native_messages.append((time.perf_counter(), json.loads(packet.data)))

    async def announce(self):
        pass  # Unity owns hello, room geometry and body state.

    async def _poses(self):
        pass  # Unity supplies the actual simulated head pose.

    async def _act(self, intent):
        pass  # Unity executes every movement; never acknowledge on its behalf.

    async def pump(self, predicate, timeout=30):
        deadline = time.perf_counter() + timeout
        quiet = np.zeros(IN_RATE * FRAME_MS // 1000, np.int16).tobytes()
        while not predicate():
            if time.perf_counter() >= deadline:
                raise TimeoutError("Probe condition did not arrive before its deadline")
            await self._source.capture_frame(rtc.AudioFrame(quiet, IN_RATE, 1, IN_RATE * FRAME_MS // 1000))
            await asyncio.sleep(FRAME_MS / 1000)

    async def pause(self, seconds):
        end = time.perf_counter() + seconds
        await self.pump(lambda: time.perf_counter() >= end, timeout=seconds + 2)

    def terminal(self, identifier):
        return next(((t, m) for t, m in self.native_messages if m.get("type") == "intent_status" and
                     m.get("id") == identifier and m.get("status") in {"arrived", "failed", "interrupted"}), None)

    async def move(self, action, target=None):
        identifier = "sim-probe-" + uuid.uuid4().hex
        message = {"type": "intent", "id": identifier, "layer": "locomotion", "action": action,
                   "source": "brain", "speed": "normal"}
        if target is not None:
            message["target"] = target
        sent = time.perf_counter()
        await self.room.local_participant.publish_data(json.dumps(message), reliable=True)
        return identifier, sent

    async def request(self, pcm):
        ended = await self.speak(pcm)
        await self.pump(lambda: any(t > ended and rms > SPEECH_RMS for t, rms in self.her_voice))
        first = next(t for t, rms in self.her_voice if t > ended and rms > SPEECH_RMS)
        return ended, first

    def movement_result(self, identifier, sent):
        terminal = self.terminal(identifier)
        if terminal is None:
            return {"id": identifier, "status": "missing", "voice_overlap_frames": 0}
        at, message = terminal
        overlap = sum(sent <= t <= at and rms > SPEECH_RMS for t, rms in self.her_voice)
        return {"id": identifier, "status": message["status"], "reason": message.get("reason", ""),
                "seconds": at - sent, "voice_overlap_frames": overlap}


def fixtures(directory):
    directory.mkdir(parents=True, exist_ok=True)
    clips = {}
    for key, line in LINES.items():
        path = directory / (key + ".wav")
        if not path.exists():
            aiff = directory / (key + ".aiff")
            subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), line], check=True)
            audio, rate = sf.read(aiff, dtype="float32")
            sf.write(path, soxr.resample(audio, rate, IN_RATE), IN_RATE, subtype="PCM_16")
        audio, rate = sf.read(path, dtype="int16")
        if rate != IN_RATE or audio.ndim != 1:
            raise ValueError(f"{path} must be mono {IN_RATE} Hz PCM")
        clips[key] = audio
    (directory / "input-provenance.txt").write_text("Local synthetic Apple Samantha speech; no microphone recording.\n")
    return clips


async def run(out, clips):
    cfg = load_config()["transport"]["livekit"]
    port = cfg["port"]
    service = api.LiveKitAPI(f"http://127.0.0.1:{port}", cfg["api_key"], cfg["api_secret"])
    try:
        rooms = (await service.room.list_rooms(api.ListRoomsRequest())).rooms
        if len(rooms) != 1:
            raise RuntimeError("Expected exactly one local Unity/bot room; close other test sessions first")
        room = rooms[0].name
        participants = (await service.room.list_participants(api.ListParticipantsRequest(room=room))).participants
        clients = [p for p in participants if p.identity.startswith("User-")]
        if len(clients) != 1 or clients[0].tracks:
            raise RuntimeError("Expected one Unity client with no published microphone; launch with SILVERHAND_EDITOR_NO_MIC=1")
        unity_identity = clients[0].identity
        token = api.AccessToken(cfg["api_key"], cfg["api_secret"]).with_identity("synthetic-audio-probe").with_grants(
            api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True)).to_jwt()
    finally:
        await service.aclose()
    probe = UnityAudioProbe(unity_identity)
    joined = time.perf_counter()
    results = {}
    try:
        await probe.connect(f"ws://127.0.0.1:{port}", token)
        print("Synthetic probe joined the actual Unity room; local microphone is not published.", flush=True)
        await probe.pause(3)
        await probe.pump(lambda: not probe.her_voice or time.perf_counter() - max(
            (t for t, rms in probe.her_voice if rms > SPEECH_RMS), default=0) > 1.5)
        await probe.pump(lambda: any(m.get("type") == "body_state" for _, m in probe.native_messages))
        body = next(m for _, m in reversed(probe.native_messages) if m.get("type") == "body_state")

        ended, first = await probe.request(clips["story"])
        print("Story audio received; requesting a real Unity walk and interrupting the reply.", flush=True)
        walk, walk_at = await probe.move("walk_to", {"kind": "point", "point": {
            "x": body["position"]["x"] + 0.8, "y": body["position"]["y"], "z": body["position"]["z"]}})
        await probe.pause(0.45)
        cut_at = time.perf_counter()
        loud = np.flatnonzero(np.abs(clips["interrupt"].astype(np.int32)) > SPEECH_RMS)
        input_onset = cut_at + (int(loud[0]) / IN_RATE if len(loud) else 0)
        await probe.speak(clips["interrupt"])
        await probe.pause(1)
        interrupted = [t for t, m in probe.received if t >= cut_at and m.get("type") == "speaking_state" and m.get("state") == "interrupted"]
        results["story_response_ms"] = (first - ended) * 1000
        results["interrupt_signal_ms"] = (interrupted[0] - input_onset) * 1000 if interrupted else None
        await probe.pump(lambda: probe.terminal(walk) is not None)
        results["walk"] = probe.movement_result(walk, walk_at)
        await probe.silence_until_reply_ends(cut_at)

        ended, first = await probe.request(clips["forest"])
        print("Forest audio received; requesting a real Unity sit.", flush=True)
        sit, sit_at = await probe.move("sit_on", {"kind": "anchor", "anchor": "couch_1"})
        await probe.pump(lambda: probe.terminal(sit) is not None, timeout=40)
        results["sit"] = probe.movement_result(sit, sit_at)
        results["forest_response_ms"] = (first - ended) * 1000
        await probe.silence_until_reply_ends(ended)

        ended, first = await probe.request(clips["sunshine"])
        print("Sunshine audio received; requesting a real Unity stand.", flush=True)
        stand, stand_at = await probe.move("stand")
        await probe.pump(lambda: probe.terminal(stand) is not None)
        results["stand"] = probe.movement_result(stand, stand_at)
        results["sunshine_response_ms"] = (first - ended) * 1000
        await probe.silence_until_reply_ends(ended)
        results["mouth_messages"] = sum(m.get("type") == "mouth" for _, m in probe.received)
        results["checks"] = {**{f"{key}_arrived_with_audio": results[key]["status"] == "arrived" and
            results[key]["voice_overlap_frames"] > 0 for key in ("walk", "sit", "stand")},
            "interruption_signal": results["interrupt_signal_ms"] is not None,
            "mouth_messages": results["mouth_messages"] > 0}
        return results
    finally:
        out.mkdir(parents=True, exist_ok=True)
        (out / "voice.pcm").write_bytes(b"".join(data for _, data in probe.capture))
        (out / "capture.json").write_text(json.dumps({"rate": 24000,
            "frames": [[round(t - joined, 4), len(data) // 2] for t, data in probe.capture],
            "messages": [[round(t - joined, 4), m] for t, m in probe.received]}))
        (out / "results.json").write_text(json.dumps({"unity_identity": unity_identity,
            "input_provenance": "Synthetic local speech, Unity microphone disabled", "results": results,
            "limits": "Test controller supplied movement intents. Audio/network times are not physical speaker latency."}, indent=2))
        await probe.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/simulator-voice-probe"))
    args = parser.parse_args()
    results = asyncio.run(run(args.output, fixtures(args.output / "inputs")))
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(results["checks"].values()) else 1)


if __name__ == "__main__":
    main()
