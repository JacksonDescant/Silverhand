# Milestone results

Each milestone's closing summary: what was built, the latency and memory numbers, and where it deviated from PLAN.md.

## M0: scaffold (2026-09-24)
- uv project pinned to Python 3.12. The uv cache and managed Python live in `.uv/`, and model weights in `models/`, so every download stays inside the repo.
- `make setup / check / test / bench` all work.

## M1: text conversation (2026-09-24)
- **Serving:** `mlx_vlm.server` with automatic prefix caching.
- **Fix:** a patch to Gemma 4's chat template (`server/brain/template_patch.py`) makes each prompt extend the previous one exactly. Warm time to first token (TTFT) dropped from ~750 ms to ~200 ms.
- **Brains:** fast and dense profiles, switched with a toggle. Fast is the primary.
- **Persona:** behavioral only (no scripted character), plus conversation-tracking rules. `make persona-check` measures assistant tells, pushback and coherence.
- **Deviation:** Heretic (uncensored) replaced stock Gemma as the primary, at the user's request. The dense model was added as a toggle.

## M2: local voice loop (2026-09-24, awaiting the user's feel test)
Pipeline: SmallWebRTC (Chrome) → Parakeet STT → Silero VAD + Smart Turn v3.2 → brain processor → Qwen3-TTS voice clone → speaker.

**Built:**
- `server/voice/`: STT, TTS, brain processor, and the bot.
- One MLX thread per process. It's required, because MLX streams are thread-local.
- `make voice`, `make voice-smoke` (a scripted end-to-end test), and `make voice-candidates` / `make voice-pick` to choose the voice.

**Latency** (`make voice-smoke`, from the end of user audio to her first audio chunk; the browser's playout buffer adds a few tens of ms):

| Brain | p50 | p90 | Range | First turn of a session |
|---|---|---|---|---|
| fast | 700 ms | 978 ms (n=15) | 0.5–1.1 s | ≤1.1 s |
| dense | 1.55 s | — (n=5) | 1.3–1.8 s | ~5.4 s |

The fast brain already meets the M3 targets (p50 < 1.2 s, p90 < 1.8 s).

**Stage costs** (fast brain):
- VAD stop wait: 200 ms (by configuration)
- Smart Turn: tens of ms
- Parakeet: ~20 ms per utterance
- Brain TTFT: 160–350 ms
- Qwen3-TTS first chunk: ~200–240 ms

**Other checks:**
- **GPU keep-warm while the user speaks:** a small effect. Brain TTFT improved about 20–50 ms on comparable turns (n=5), and it costs next to nothing, so it stays on.
- **Memory:** ~21 GB total with the fast brain (see memory-budget.md).
- **Behavior in voice:** in the scripted run she caught the false premise ("I never said I hated them") and gave concrete picks ("pip… or Gatsby").

**Deviations from the plan:**
- The brain is a custom Pipecat processor rather than Pipecat's LLM service. That keeps the M1 prompt and cache design.
- STT is batch per utterance (SegmentedSTTService) rather than streaming. Parakeet is fast enough (~20 ms) that streaming would add complexity for nothing.
- The emotion reference bank and filler clips move to M3, which needs them.

## Hearing and voice move to MiniCPM-o 4.5 (2026-10-16)
Pipeline: SmallWebRTC (Chrome) → MiniCPM-o hearing → Silero VAD + Smart Turn v3.2 → brain processor (Gemma) →
MiniCPM-o voice (Gemma's exact words) → speaker. Decision and spike numbers: `docs/decisions.md` row 20.

**Built:**
- `server/voice/minicpm.py` (load, hear, teacher-forced speech), `hearing.py` (STT service), `speech.py` (TTS
  service), and `aggregation.py` (first sentence, then growing chunks).
- `make models` converts MiniCPM-o to MLX itself; the public ports lack the speech weights.
- `make voice-smoke` now also checks for stalls mid-reply and transcribes her back against Gemma's text.

**Removed:**
- Code and tooling: Parakeet, Higgs TTS 3, Qwen3-TTS and VoiceDesign, the TTS bake-off and the voice-design tooling.
- Weights: ~56 GB moved to the Trash, including the bf16 MiniCPM source and the unused 4-bit conversion.
- Dependencies: `mlx-lm`, `parakeet-mlx`, and with them librosa.

**Numbers** (`make voice-smoke`, fast brain):
- Voice-to-voice median 1.97 s (1.2–2.8 s; was ~1.6 s with Higgs). Hearing adds ~0.3–0.5 s over Parakeet.
- No stalls mid-reply. Her words vs Gemma's: 0% word error.
- Memory ~28 GB.

**Deviations from the plan:**
- Kept the `UNCLEAR_MARKER` prefix instead of a new per-turn notes channel, because the tone note it was meant for
  didn't pan out.
- Her markup no longer reaches the voice. Emotion control is M3 work again.

## Hearing their tone of voice (2026-10-16)
- `server/voice/tone.py` and `hearing.py`: sound cues from MiniCPM ("(laughing)"). Prosody and arousal/valence
  against the user's baseline become a `their voice` context note, at most two notes, only when something stands
  out. The standing rules tell her how to use it.
- Each turn's note and measured values go to `data/sessions/` (`voice`, `tone`) for calibration.
- Voice-to-voice median 2.2 s (from 1.97 s). Details: `docs/decisions.md` row 21.
- Also fixed: MiniCPM's ASR scoring trailer (`|||{"wer": ...}`) had been reaching Gemma, and cost ~30 tokens per
  turn.

## M5: her body, server side (2026-10-16, Unity side waiting on the user's setup)
Plan: `docs/m5-body.md`. The user's setup steps: `docs/unity-setup.md`; the avatar: `docs/avatar-pipeline.md`.

**Built:**
- `server/protocol/messages.py`: data-channel messages, with the Unity C# classes generated by
  `scripts/gen_csharp.py` (`make csharp`; a test fails if they're stale).
- `make livekit` (livekit-server --dev, Homebrew) and `make headset`: the bot reachable from the Quest, which gets a
  LiveKit url and token from the runner's `/start`.
- Her body, emotion and sound tags go to the headset as intents, sent between her audio frames where she wrote them.
  Unknown anchors, and moves she's already made, are dropped.
- `server/body/`: the WorldState, tag → intent mapping, and the director (gaze, nods, placement, sitting after a long
  lull), configured in `body:`. Her context gains `room`, `you` and `them`.
- `make body-smoke`: a fake headset over real LiveKit, joining through `/start` like the Quest will.

**Numbers** (`make body-smoke`, fast brain, 3 turns):
- Voice-to-voice measured at the fake headset: median 3.3 s. The bot's own log says 3.2 s, so LiveKit plus the
  receive side add ~0.15 s.
- Endpointing was 1.7 s every turn. Smart Turn judged the synthesized test lines unfinished and waited its full 1.5 s.
  With the recorded voice-smoke clips it's ~1.0 s, so this is the test audio, not the transport.
- Brain time to first token: 0.40–0.47 s (was 0.25–0.45 s). The prompt has new rules, and the context has the body
  fields.
- livekit-server: 64 MB RSS. No new models.

**Behaviour in the smoke run:**
- "Come sit with me on the couch": "I'm coming…" + `sit_on couch_1` + a nod.
- "What do you think of that table": she looked at `table_1`.
- "You can get up now": "I'm fine right here" + a shrug, and she stayed seated.
- The director nodded at their pause, looked away while she was thinking, and looked back when she spoke.

**Fixed along the way:** the director treated the start of a session as a long lull and sat her down at once, which
then confused her replies. That's now covered by a test.

**Deviations from the plan:**
- The headset gets its token from Pipecat's runner (`POST /start`) instead of a custom endpoint.
- The protocol's `scene` message is called `room`, and `pose` is the class `HeadPose`, so neither clashes with Unity
  types.

## M5: the headset client and the transport check (2026-10-16)
- `client-unity/` is created and configured entirely from the terminal: `make quest-setup`, `quest-scene`,
  `quest-build`, `quest-install`, `quest-run`, `quest-logs`. Meta's Project Setup Tool fixes run from the scene
  builder, so the user never had to open Unity.
- Packages: Unity 6000.3.26f1, URP, OpenXR, Meta XR Core SDK / MRUK 207.0.1, LiveKit Unity SDK 2.1.0, uLipSync 3.1.5.
- Runtime: the connection (session from `/start`, mic with echo cancellation, her voice on a spatial AudioSource,
  data channel), the room reporter (Space Setup → anchor ids), the head-pose reporter, and a placeholder orb body
  that carries out intents.
- **The transport check passed on the Quest 3S** (`docs/transport-spike.md`): spatialized audio both ways, 0
  self-interruptions in 16 turns, intents acted on. Voice-to-voice median 2.86 s.
- From that session: "walk to the user" became a move, a move written as a gesture is now read as the move, and
  repeated gestures are dropped (she shrugged 12 times in 16 turns).
- Still open: the headset's playout delay (the voice meter is instrumented for the next session), the MetaHuman
  (Phase 2), the motor layer with a humanoid stand-in (Phase 4), and the face (Phase 5).
