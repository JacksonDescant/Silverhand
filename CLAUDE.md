# CLAUDE.md — Embodied AR Companion ("Project Silverhand")

Read this first. The step-by-step build plan lives in `PLAN.md`; work through it milestone by milestone.

## What we're building

A virtual AI person in the spirit of Johnny Silverhand (Cyberpunk 2077) or Joi (Blade Runner 2049). It appears in the user's physical space through AR glasses (Meta Quest 3S passthrough for now), with a full animated body. It moves in and out of peripheral vision, interacts believably with the room (sits, leans, looks at things — never physically moves real objects), sees what the user sees, can answer questions about the user's view and computer screen, and learns the user over time.

**The success metric is human-likeness, not usefulness.** When trading off, prefer: natural conversational timing > personality consistency > memory > embodiment behavior > visual fidelity.

It is also the user's **HCI course project**. The proposal asks whether a fully local, always-present embodied agent can converse naturally, and what design challenges arise. It measures voice-to-voice latency, interruption handling and crash-free sessions, and gathers feedback from a few people. The project's goals must stay aligned with the proposal, though not every proposal item has to be built: see PLAN.md "Course alignment". Record what each change teaches about presence in `docs/design-lessons.md`.

## Hard constraints

- **All AI runs locally** on the user's M5 MacBook Pro (64 GB unified memory). No cloud inference.
- **Apple Silicon only.** Use MLX (`mlx-lm`, `mlx-vlm`, `mlx-audio`), CoreML, llama.cpp/Metal, or Swift/MLX. **Do not introduce CUDA-only dependencies** (e.g. NVIDIA Audio2Face SDK, Kyutai Unmute, CUDA-only gesture models). If a component is CUDA-only, stop and flag it.
- **Memory budget:** the full server stack must stay under ~45 GB resident, leaving room for macOS and the Unity editor. Report memory usage whenever you add a model.
- The **Mac is the brain server**; the headset/glasses are a thin client (camera, mic, pose, gaze, rendering). Keep all AI logic headset-independent so the client can later be swapped for AR glasses (XREAL Aura / Android XR or similar).
- **No Docker.** Every server component runs natively on macOS (Docker Desktop idles at 2.5–4 GB and adds a VM layer).
- **Strictly personal, non-commercial project.** Models with non-commercial licenses are acceptable. Paid tools are not; prefer free options.
- **Spread load across compute units.** The brain LLM and MiniCPM-o (hearing and voice) own the GPU; prefer CPU or Neural Engine (CoreML) for everything else (turn detection, object detection).

## Architecture

```
Quest 3S / glasses (Unity client)                    MacBook Pro (Python server)
─────────────────────────────────                    ───────────────────────────
mic audio        ──── WebRTC audio ────────────────▶ VAD (Silero) → Smart Turn v3.2 → hearing (Parakeet v2; MiniCPM-o switchable)
passthrough frames ── video / keyframes (1–5 fps) ─▶ Detector (YOLOE CoreML) / MiniCPM-o sight notes (M6) / brain vision on demand
head pose, gaze, ─── data channel (JSON) ─────────▶ World state
scene labels                                               │
                                                           ▼
                                           Memory retrieval (Mem0 local + Qdrant embedded + MLX embeddings,
                                                             plus data/companion.db for diary & relationship summary)
                                                           │
                                                           ▼
                                           Brain LLM (Gemma 4 Heretic: fast 26B MoE / dense 31B, mlx_vlm.server, prefix cache, text+vision)
                                                           │  text + inline tags
                                                           ▼
                                           Tag parser → voice (MiniCPM-o 4.5 speaks Gemma's exact words, cloned reference voice)
avatar playback  ◀─── WebRTC audio ────────────────        │
lip-sync (uLipSync → later server-side face curves)        │
avatar intents   ◀─── data channel (JSON) ─────────  Intents: brain tags + BodyDirector (gaze, nods, placement; CPU)
```

Orchestration: **Pipecat** (Python).
Transport:
- **Browser dev client (M2–M4):** Pipecat **SmallWebRTC** with Pipecat's prebuilt client in Chrome, which provides echo cancellation.
- **Headset:** LiveKit Unity SDK plus Pipecat `LiveKitTransport` and a local `livekit-server` (`make livekit`, `make headset`; `make up` restarts the brain, LiveKit and the bot together in one terminal). It passed the headset check on 2026-10-16 (`docs/transport-spike.md`). Pipecat has no Unity SDK, and `com.unity.webrtc` is deprecated.

## Model choices (verify before installing)

| Layer | Primary | Fallback |
|---|---|---|
| Brain + vision | Toggle `brain.profile` (or `make server BRAIN=…`): **fast** is Gemma 4 26B-A4B Heretic 4-bit (default); **dense** is Gemma 4 31B QAT Heretic 4-bit plus its MTP drafter. Both are uncensored, keep vision, and are served by `mlx_vlm.server` (`APC_ENABLED=1`). | Only if both disappoint: stock Gemma 4 QAT 4-bit, Qwen3.6-35B-A3B 4-bit (thinking off), Gryphe StyleTune-V2. oMLX as alternate server. |
| Senses: voice | **MiniCPM-o 4.5** (`openbmb/MiniCPM-o-4_5`, Apache-2.0), converted by `make models` to MLX 8-bit and run in-process with mlx-vlm. It voices Gemma's replies by teacher forcing, so it never writes a word of its own. StepAudio2 token2wav renders the audio. | OpenBMB VoxCPM2 (mlx-audio) |
| Senses: hearing | **Parakeet-TDT v2** (`mlx-community/parakeet-tdt-0.6b-v2`, parakeet-mlx), ~40 ms per utterance; `senses.hearing.engine: parakeet` (since 2026-10-17, for speed) | MiniCPM-o 4.5 (`engine: minicpm`, ~0.5 s; can also hear laughs/sighs) |
| VAD / turn-taking | Silero VAD + Pipecat Smart Turn v3.2 (`LocalSmartTurnAnalyzerV3`, CPU) | — |
| Tone of voice | Sound cues from MiniCPM-o (laughing/sighing/crying), plus prosody and audeering wav2vec2 arousal/valence (ONNX, CPU) against the user's own baseline, as a `their voice` context note | — |
| Reference voice | EARS speaker p056: a real woman, 18–25, recorded for speech research (CC BY-NC 4.0); `persona/voice/reference.wav`, see its README | — |
| Object detection | YOLOE → CoreML + ByteTrack | — |
| Memory | Mem0 (local mode) + Qdrant embedded + Qwen3-Embedding-0.6B (MLX); `data/companion.db` for episodes/diary/relationship summary | DIY SQLite (FTS5 + sqlite-vec) |
| Headset transport | LiveKit Unity SDK 2.1 + Pipecat `LiveKitTransport` + local `livekit-server` (passed on the Quest 3S, 2026-10-16) | Pipecat WebSocket transport |
| Avatar (free only) | **MetaHuman** (UE 5.8 on the Mac → face baked to ARKit shapes in Blender → Unity, LOD2–3; `docs/avatar-pipeline.md`) | MetaPerson Creator; Microsoft Rocketbox (MIT) |
| Lip-sync | **Server-side phonemes** from her own audio (`bookbot/wav2vec2-ljspeech-gruut`, Apache-2.0, ONNX on the CPU) → visemes with coarticulation → `mouth` tracks of her ARKit + speech shapes, anchored on the headset to her voice's onsets (since 2026-10-22, decisions row 31) | uLipSync on her incoming voice audio; NVIDIA Audio2Face-3D ONNX (SDK is CUDA-only) |
| Full-duplex | Watch-list only: MiniCPM-o duplex via llama.cpp-omni, but only MiniCPM's own LLM can drive it (PLAN.md M8) | — |

These were chosen in September 2026 and revised on 2026-09-24 and 2026-10-16; see `docs/decisions.md` for the reasoning and sources. The ecosystem moves fast. **Before installing any model or package, check its current name, repo, and Apple Silicon support.** If something has been superseded or broken, tell the user rather than silently substituting.

### Superseded / avoid (as of 2026-10-16)

- **`mlx_lm.server`** is text-only. Use `mlx_vlm.server` so that one model handles both text and vision.
- **Graphiti** is fragile with local models: multi-call extraction, dropped dates and episodes, about 34 s per ingest. It also needs a Docker graph DB.
- **Ready Player Me** shut down on 2026-01-31.
- **Meta Avatars SDK** has reached end-of-feature (v40 is the final release).
- **Meta Audio To Expression** reads only the headset microphone and can't lip-sync her voice.
- **`com.unity.webrtc`** is deprecated, breaks on Unity 6.4+, and the Android XR glasses need Unity 6.5+.
- **Separate TTS models (dropped 2026-10-16).** Higgs TTS 3 and Qwen3-TTS (plus VoiceDesign) were replaced by MiniCPM-o 4.5. Parakeet was dropped too, then came back for hearing on 2026-10-17 (decisions row 26).
- **mlx-community MiniCPM-o 4.5 ports (4/5-bit).** They were converted without the speech weights, so they only understand. Convert `openbmb/MiniCPM-o-4_5` with the current mlx-vlm (`make models` does this).
- **Emotion or pace instructions to MiniCPM-o.** With teacher-forced speech they nudge delivery at random rather than in the asked direction.
- **PersonaPlex-7B (MLX).** 8-bit runs slower than real time on an M2 Max, which has more memory bandwidth than an M5 Pro; 4-bit is garbled; only preset voices. Re-evaluate when a full-duplex MLX model runs below 0.7× real time and supports a custom voice.

## Conventions

- Python 3.12, managed with `uv`. Server code in `server/`, Unity project in `client-unity/`, shared protocol schemas in `protocol/`.
- Config in `server/config.yaml` (model IDs, ports, thresholds). No hardcoded model paths.
- Every pipeline stage logs timing. Latency is a first-class metric: keep `server/metrics/` and a `make bench` target working at all times.
- Use typed message schemas (pydantic on the server, matching C# classes on the client) for everything on the data channel. The protocol spec lives in `protocol/README.md`; update it whenever messages change.
- Keep the persona in `persona/character.md` and load it at runtime. Never hardcode personality into code.
- Prefer small, testable modules. Add a unit test or a scripted smoke test for each milestone.
- Commit at the end of each completed task with a clear message. Never add a Claude `Co-Authored-By` trailer or any other Claude attribution.

## Things you cannot do — ask the user

- Anything in the Unity Editor GUI (scene setup, importing avatars, building/deploying to the headset), putting on the headset, or judging how natural the conversation *feels*. Write clear step-by-step instructions for the user, then wait for them to report back.
- Writing the character. The user owns `persona/character.md`. At the user's request, Claude drafted the first version on 2026-09-24. It is deliberately behavioral (how to talk and think, no backstory, no roleplay, not an assistant). Change it only when the user asks. From M4, the companion's own self-notes let its identity grow out of the relationship.

## Privacy

The memory store holds intimate personal data. Keep it local, in a single directory (`data/`), git-ignored. Always keep a working CLI for the user to inspect, export, and delete memories.
