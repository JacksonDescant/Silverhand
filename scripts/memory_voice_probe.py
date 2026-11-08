"""Learn, recall, correct and forget a synthetic preference across six fresh LiveKit sessions.

Owns a loopback-only bot on port 7862 and an unused memory profile. Uses locally synthesized speech and the
configured real model/transcriber. The fake headset supplies room data; this is a memory/reconnect test, not a
motor test. Never wipes an existing profile or changes the real user's memory.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

import httpx
import numpy as np
import soundfile as sf
import soxr

from scripts.body_smoke import FakeHeadset, IN_RATE
from server.config import load_config, repo_path
from server.memory.store import MemoryStore

PHASES = [
    ("learn", "Please remember that I enjoy hiking."),
    ("recall_positive", "Do I enjoy hiking?"),
    ("correct", "Actually I dislike hiking."),
    ("recall_corrected", "Do I enjoy hiking?"),
    ("forget", "Forget hiking."),
    ("recall_forgotten", "Do you remember whether I enjoy hiking?"),
]


def snapshot(store):
    return {"facts": store.list(), "hiking_search": store.search("hiking")}


async def phase(name, line, clip, store, directory):
    before = snapshot(store)
    sessions = repo_path("data/sessions")
    old = set(sessions.glob("*.jsonl"))
    response = httpx.post("http://127.0.0.1:7862/start", json={"transport": "livekit"}, timeout=30)
    response.raise_for_status()
    session = response.json()
    headset = FakeHeadset()
    headset.capture = []
    try:
        joined = time.perf_counter()
        await headset.connect(session["url"], session["token"])
        await headset.silence_until_reply_ends(joined)
        ended = await headset.speak(clip)
        first, _ = await headset.silence_until_reply_ends(ended)
    finally:
        await headset.close()
    # Keep only synthetic reply audio after this input ended, excluding the greeting, for independent listening/ASR.
    pcm = b''.join(data for at, data in headset.capture if at >= ended)
    sf.write(directory / (name + '-reply.wav'), np.frombuffer(pcm, dtype=np.int16), 24000, subtype='PCM_16')
    # The server flushes asynchronous memory writes while closing the transport session.
    await asyncio.sleep(0.5)
    created = [p for p in set(sessions.glob("*.jsonl")) - old if not p.name.endswith(".body.jsonl")]
    turns = []
    for path in created:
        for raw in path.read_text().splitlines():
            row = json.loads(raw)
            if not row.get("heard", "").startswith("("):
                turns.append({"heard": row.get("heard"), "said": row.get("said"),
                              "interrupted": row.get("interrupted"), "memory_search_ms": row.get("stages_ms", {}).get("memory_search")})
    return {"phase": name, "input": line, "room": session["room"] if "room" in session else None,
            "sessions": [p.name for p in created], "audio_reply": first is not None,
            "response_ms": (first - ended) * 1000 if first else None,
            "before": before, "after": snapshot(store), "turns": turns}


async def run(out, store, phases=PHASES):
    rows = []
    for name, line in phases:
        wav = out / (name + ".wav")
        if not wav.exists():
            aiff = out / (name + ".aiff")
            subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), line], check=True)
            audio, rate = sf.read(aiff, dtype="float32")
            sf.write(wav, soxr.resample(audio, rate, IN_RATE), IN_RATE, subtype="PCM_16")
        clip, rate = sf.read(wav, dtype="int16")
        if rate != IN_RATE or clip.ndim != 1:
            raise ValueError("Memory probe fixtures must be mono 16 kHz")
        print(f"Fresh session: {name}", flush=True)
        rows.append(await phase(name, line, clip, store, out))
        (out / "phases.json").write_text(json.dumps(rows, indent=2))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/memory-voice-probe"))
    parser.add_argument("--deletion-only", action="store_true", help="One focused deletion/voice check on a seeded synthetic profile")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 7862)) == 0:
            raise SystemExit("Port 7862 is occupied; the probe will not stop another server")
    cfg = load_config()
    profile = "memory-reconnect-" + uuid.uuid4().hex[:12] + "-synthetic"
    store = MemoryStore(repo_path(cfg["memory"]["companion_db"]), profile)
    assert not store.list() and not store.list("episodes")
    if args.deletion_only:
        store.record('probe-setup', 'one', 'I enjoy hiking.', 'Okay.')
    real_store = MemoryStore(repo_path(cfg["memory"]["companion_db"]), cfg["memory"]["user_id"])
    digest = lambda: hashlib.sha256(json.dumps(real_store.export(), sort_keys=True).encode()).hexdigest()
    real_before = digest()
    env = {**os.environ, "SILVERHAND_MEMORY_USER": profile,
           "LIVEKIT_URL": f"ws://127.0.0.1:{cfg['transport']['livekit']['port']}"}
    with (args.output / "bot.log").open("w") as log:
        bot = subprocess.Popen([sys.executable, "-u", "-m", "server.voice.bot", "--headset", "--host", "127.0.0.1", "--port", "7862"],
                               env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while True:
                if bot.poll() is not None:
                    raise RuntimeError("Memory test bot exited; see its bot.log")
                try:
                    if httpx.get("http://127.0.0.1:7862/status", timeout=2).is_success:
                        break
                except httpx.HTTPError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("Memory test bot did not become ready")
                time.sleep(0.5)
            rows = asyncio.run(run(args.output, store, [p for p in PHASES if p[0] == 'forget'] if args.deletion_only else PHASES))
        finally:
            bot.terminate()
            bot.wait(timeout=30)
    by_name = {row["phase"]: row for row in rows}
    texts = lambda name: [f["text"] for f in by_name[name]["after"]["facts"]]
    empty = lambda result: not result["facts"] and not result["episodes"]
    checks = {
        'forget_removed_sources': empty(by_name['forget']['after']['hiking_search']),
        'audio_reply': by_name['forget']['audio_reply'],
        'real_user_profile_unchanged': digest() == real_before,
    } if args.deletion_only else {
        "learned_positive": "The user likes hiking." in texts("learn"),
        "new_session_retrieved_positive": any(f["text"] == "The user likes hiking." for f in by_name["recall_positive"]["before"]["hiking_search"]["facts"]),
        "corrected_preference": "The user dislikes hiking." in texts("correct") and "The user likes hiking." not in texts("correct"),
        "new_session_retrieved_correction": any(f["text"] == "The user dislikes hiking." for f in by_name["recall_corrected"]["before"]["hiking_search"]["facts"]),
        "forget_removed_sources": empty(by_name["forget"]["after"]["hiking_search"]),
        "next_session_has_no_deleted_context": empty(by_name["recall_forgotten"]["before"]["hiking_search"]),
        "six_distinct_sessions": len({p for row in rows for p in row["sessions"]}) == 6,
        "real_user_profile_unchanged": digest() == real_before,
    }
    report = {"profile": profile, "input_provenance": "Synthetic local Apple Samantha speech; six fresh LiveKit sessions",
              "checks": checks, "phases": rows,
              "limits": "Storage/retrieval checks are deterministic; review spoken responses separately for model recall quality."}
    (args.output / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(checks, indent=2))
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
