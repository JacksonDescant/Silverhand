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
- **Spread load across compute units.** Her one model (Qwen3-Omni, or MiniCPM-o) owns the GPU; prefer CPU or Neural Engine (CoreML) for everything else (turn detection, lip-sync, object detection).

## Architecture

```
Quest 3S / glasses (Unity client)                    MacBook Pro (Python server, one process: `make up`)
─────────────────────────────────                    ───────────────────────────
mic audio        ──── WebRTC audio ────────────────▶ VAD (Silero) → Smart Turn v3.2 → their turn's audio (+ Parakeet transcript for history/log)
passthrough frames ── video / keyframes (1–5 fps) ─▶ Detector (YOLOE CoreML) / her model's vision on demand (M6)
head pose, gaze, ─── data channel (JSON) ─────────▶ World state
scene labels                                               │
                                                           ▼
                                           Memory retrieval (Mem0 local + Qdrant embedded + MLX embeddings,
                                                             plus data/companion.db for diary & relationship summary)
                                                           │
                                                           ▼
                                           One omni model hears their audio, writes her reply and says it
                                           (`omni.model`: Qwen3-Omni 30B-A3B, default | MiniCPM-o 4.5; in-process MLX, persona prefix cached)
avatar playback  ◀─── WebRTC audio ────────────────        │
lip-sync         ◀─── data channel (mouth tracks) ─  Phonemes from her own audio (CPU)
avatar intents   ◀─── data channel (JSON) ─────────  Intents: her tags (parsed out of her words) + BodyDirector (gaze, nods, placement; CPU)
```

Orchestration: **Pipecat** (Python).
Transport:
- **Browser dev client (M2–M4):** Pipecat **SmallWebRTC** with Pipecat's prebuilt client in Chrome, which provides echo cancellation.
- **Headset:** LiveKit Unity SDK plus Pipecat `LiveKitTransport` and a local `livekit-server` (`make livekit`, `make headset`; `make up` restarts LiveKit and the bot together in one terminal). It passed the headset check on 2026-10-16 (`docs/transport-spike.md`). Pipecat has no Unity SDK, and `com.unity.webrtc` is deprecated.

## Model choices (verify before installing)

| Layer | Primary | Fallback |
|---|---|---|
| Brain + voice + hearing (one model) | Toggle `omni.model` (or `make up MODEL=…`): **Qwen3-Omni 30B-A3B** (`mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit`, Apache-2.0; default since 2026-10-23) hears their audio, writes, and speaks while still writing; preset voice only (Chelsie), ~23 GB. **MiniCPM-o 4.5** (`openbmb/MiniCPM-o-4_5`, converted by `make models` to MLX 8-bit) does the same in the cloned reference voice, ~15 GB; StepAudio2 token2wav renders its audio. Both run in-process with mlx-vlm 0.7.2 (`server/voice/omni.py`; decisions rows 32–33). | — |
| Transcript | **Parakeet-TDT v2** (`mlx-community/parakeet-tdt-0.6b-v2`, parakeet-mlx), ~20 ms per utterance: only for turn-taking, history and the session log; the model hears the audio itself | — |
| VAD / turn-taking | Silero VAD + Pipecat Smart Turn v3.2 (`LocalSmartTurnAnalyzerV3`, CPU) | — |
| Reference voice | EARS speaker p056: a real woman, 18–25, recorded for speech research (CC BY-NC 4.0); `persona/voice/reference.wav`, see its README. MiniCPM-o only: Qwen3-Omni can't clone | — |
| Object detection | YOLOE → CoreML + ByteTrack | — |
| Memory | Mem0 (local mode) + Qdrant embedded + Qwen3-Embedding-0.6B (MLX); `data/companion.db` for episodes/diary/relationship summary | DIY SQLite (FTS5 + sqlite-vec) |
| Headset transport | LiveKit Unity SDK 2.1 + Pipecat `LiveKitTransport` + local `livekit-server` (passed on the Quest 3S, 2026-10-16) | Pipecat WebSocket transport |
| Avatar (free only) | **MetaHuman** (UE 5.8 on the Mac → face baked to ARKit shapes in Blender → Unity, LOD2–3; `docs/avatar-pipeline.md`) | MetaPerson Creator; Microsoft Rocketbox (MIT) |
| Lip-sync | **Server-side phonemes** from her own audio (`bookbot/wav2vec2-ljspeech-gruut`, Apache-2.0, ONNX on the CPU) → visemes with coarticulation → `mouth` tracks of her ARKit + speech shapes, anchored on the headset to her voice's onsets (since 2026-10-22, decisions row 31) | uLipSync on her incoming voice audio; NVIDIA Audio2Face-3D ONNX (SDK is CUDA-only) |
| Full-duplex | Watch-list only: MiniCPM-o duplex via llama.cpp-omni, driven by MiniCPM's own LLM (now an option: `omni.model: minicpm`; PLAN.md M8) | — |

These were chosen in September 2026 and revised on 2026-09-24, 2026-10-16 and 2026-10-23; see `docs/decisions.md` for the reasoning and sources. The ecosystem moves fast. **Before installing any model or package, check its current name, repo, and Apple Silicon support.** If something has been superseded or broken, tell the user rather than silently substituting.

### Superseded / avoid (as of 2026-10-23)

- **Two models, one writing and one speaking (dropped 2026-10-23).** Gemma 4 Heretic (fast 26B / dense 31B on `mlx_vlm.server`) wrote her words and MiniCPM-o read them aloud by teacher forcing; the voice never chose how to say anything and the model that heard never answered. Replaced by one omni model; the Gemma weights, its server (`make server`) and the tone-of-voice add-on (audeering wav2vec2) were removed (decisions row 33).
- **`mlx_lm.server`** is text-only.
- **Graphiti** is fragile with local models: multi-call extraction, dropped dates and episodes, about 34 s per ingest. It also needs a Docker graph DB.
- **Ready Player Me** shut down on 2026-01-31.
- **Meta Avatars SDK** has reached end-of-feature (v40 is the final release).
- **Meta Audio To Expression** reads only the headset microphone and can't lip-sync her voice.
- **`com.unity.webrtc`** is deprecated, breaks on Unity 6.4+, and the Android XR glasses need Unity 6.5+.
- **Separate TTS models (dropped 2026-10-16).** Higgs TTS 3 and Qwen3-TTS (plus VoiceDesign) were replaced by MiniCPM-o 4.5. Parakeet was dropped too, then came back for hearing on 2026-10-17 (decisions row 26).
- **mlx-community MiniCPM-o 4.5 ports (4/5-bit).** They were converted without the speech weights, so they only understand. Convert `openbmb/MiniCPM-o-4_5` with the current mlx-vlm (`make models` does this).
- **Emotion or pace instructions to MiniCPM-o.** With teacher-forced speech they nudged delivery at random rather than in the asked direction.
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
