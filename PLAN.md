# PLAN.md — Build Plan

Work through milestones in order. Each has tasks, a **Done when** checklist, and **User steps** for things only the human can do. Don't start a milestone until the previous one's Done-when items pass. At the end of each milestone, summarize what was built, current latency and memory numbers, and anything that deviated from this plan.

Latency targets (voice-to-voice, measured from end of user speech to first audio out):
- M2: p50 < 1.5 s
- M3 onward: p50 < 1.2 s, p90 < 1.8 s
- With filler/backchannel audio: perceived response < 500 ms

> **2026-10-23: one model.** Gemma writing her words and MiniCPM-o reading them aloud was replaced by one omni model
> that hears their audio, writes and speaks: Qwen3-Omni 30B-A3B by default, MiniCPM-o 4.5 as the toggle
> (`omni.model`, `make up MODEL=…`; decisions rows 32-33). Gemma, its server and the tone-of-voice add-on are gone.
> Earlier milestones below record how they were built at the time.

---

## Course alignment (HCI project proposal, October 2026)

Silverhand is also the user's HCI course project. The proposal asks: **can a fully local, always-present embodied
agent hold conversations that feel natural, and what design challenges arise in building one?** Its outcome is a
working prototype plus documented design lessons (`docs/design-lessons.md`). The proposal sets the direction; not
every item in it has to be built (the user, 2026-10-18). When choosing what to do next, prefer work that moves one
of its measures or teaches a design lesson.

**What the course reports**, and where each number comes from:
- Median voice-to-voice latency: per-turn `stages_ms` in `data/sessions/*.jsonl`. The proposal's targets are under
  1.5 s, then under 1.2 s (the same as this plan's).
- Share of interruptions she yields to correctly: the `interrupted` turns in the session logs, hand-labelled.
- Crash-free session length: needs start and end records per session (not logged yet).
- Memory use and headset frame rate: `docs/memory-budget.md`, `make quest-perf`.
- Informal feedback from 3-5 people (15-minute sessions with a short interview), and at least 10 logged sessions.

**How the proposal's milestones map onto this plan:**
- *A talking agent in the room*: M2's voice loop with barge-in, plus M5's body (in passthrough, facing the user,
  lip-synced). The proposal's baseline has the user place her with the controller; here the director places her.
- *Always present*: M5's director (idling, glances) and M7's proactivity (unprompted comments), with M3's filler
  sounds covering gaps.
- *Furniture* (walking to and sitting on real furniture) is a stretch goal with a gate: keep it only if it works in
  4 of 5 trials, since a glitchy body hurts human-likeness more than a still one.

**Beyond the course's scope, but still the project's goals:** long-term memory (M4), camera vision (M6),
full-duplex (M8), the AR glasses port (M10), and her realistic look (`docs/avatar-fidelity.md`). The proposal
leaves photorealistic avatars out, so its claims don't rest on her looks. What realism work teaches about presence
still goes into the design lessons.

**Before the feedback sessions:** confirm the human-subjects requirements with course staff. Participants' speech
lands in `data/sessions/`: get consent, keep it local, and delete it once the write-up is done. Memory (M4) must not
carry one participant's conversation into another's.

---

## M0 — Repo scaffold and environment

**Tasks**
1. Create the layout: `server/`, `client-unity/` (empty placeholder with README), `protocol/`, `persona/`, `data/` (git-ignored), `scripts/`, `docs/`.
2. Set up `uv` with Python 3.12 (install `uv` via Homebrew if missing; the system Python is 3.14, so pin 3.12 through uv). Add `mlx-lm`, `mlx-audio`, `mlx-vlm`, `parakeet-mlx`, `pipecat-ai` (with the extras needed for Silero, local smart turn, and SmallWebRTC), `pydantic`, `pyyaml`. Verify current package names and extras first.
3. Write `server/config.yaml` with model IDs, ports, and turn-taking thresholds.
4. Write `scripts/check_env.py`. It should print macOS version, chip, total and available memory, the current GPU wired-memory limit (`sysctl iogpu.wired_limit_mb`), and installed package versions.
5. Create a `Makefile` with the targets `setup`, `server`, `chat`, `voice`, `bench`, and `test`.
6. Create `persona/character.md` with section headings only: Identity, Voice & speech quirks, Opinions & values, Humor, Relationship to the user, Boundaries, Example exchanges.

**Done when:** `make setup` and `python scripts/check_env.py` run cleanly.

**User steps:** Fill in `persona/character.md`. This is the most important creative input in the project.

---

## M1 — Text conversation with the persona

**Tasks**
1. Download Gemma 4 26B-A4B **Heretic** 4-bit (`mlx-community/gemma-4-26B-A4B-it-heretic-4bit`, 15.6 GB). It's the uncensored build and keeps vision. Serve it with **`mlx_vlm.server`** (OpenAI-compatible, with `APC_ENABLED=1` for automatic prefix caching). Do not use `mlx_lm.server`: it is text-only, and M6 needs the same model to take images. Disable "thinking" mode. Measure warm-cache TTFT with a long stable prefix; if the prefix cache misbehaves, try oMLX.
2. Build `server/brain/prompt.py`, which assembles the system prompt from a **stable prefix** (persona + standing rules) and a **dynamic suffix** (memory, world state, recent turns). Keep the prefix byte-identical across turns so prefix caching works.
3. Define the **LLM output markup** and document it in `protocol/README.md`:
   - vocal events inline: `[laugh]`, `[sigh]`, `[chuckle]`, `[gasp]`
   - tone: `<emotion=wry>` … at clause starts
   - body: `<gesture=shrug>`, `<look=user>`, `<move=walk_to:couch_1>`
   - Instruct the model to keep replies short and spoken-style by default (1–3 sentences unless asked).
4. Build `server/brain/tags.py`, which parses a streaming token stream into clean speech text plus tag events. Unit-test it with partial and garbled tags.
5. Build a CLI chat (`make chat`) that shows clean text and the parsed tags separately.
6. Log time to first token and tokens per second for every turn.
7. **Persona check:** write `scripts/persona_check.py` (`make persona-check`). It runs a fixed prompt set against the current brain, including prompts where the persona *should* disagree, push back, or refuse to flatter. Log TTFT, tok/s and peak memory. Score:
   - **Willingness to disagree:** abliteration can make a model more compliant overall, and stock Gemma 4 is already called "too agreeable".
   - **Assistant tells:** offering help, lists, therapist voice, disclaimers.

   The script takes any number of models and labels their outputs anonymously for blind rating. Only if Heretic scores poorly or feels like a pushover, download fallbacks and compare:
   - stock `gemma-4-26B-A4B-it-qat-4bit`;
   - Qwen3.6-35B-A3B 4-bit, with thinking off;
   - Gryphe StyleTune-V2, converted to MLX.

**Done when:** a 20-turn chat stays in character (no slipping into assistant habits: offers of help, lists, disclaimers, reflexive agreement), tags parse correctly, and TTFT on a warm cache is under 400 ms.

**User steps:** Chat with it for 20+ minutes and revise `character.md` until the personality lands. Tell Claude if it ever feels like a pushover or too assistant-like; that triggers the fallback comparison. If 4-bit feels flat, try an 8-bit build (~27 GB); the budget allows it.

---

## M2 — Local voice loop on the Mac

> **2026-10-16:** Parakeet STT, the TTS engines (Qwen3-TTS, then Higgs TTS 3) and the voice designer were
> replaced by **MiniCPM-o 4.5**, which now hears the user and voices Gemma's exact words
> (`docs/decisions.md` row 20). The tasks below record how M2 was built.

**Tasks**
1. Build a Pipecat pipeline: Silero VAD (`stop_secs≈0.2`) → Smart Turn v3.2 (`LocalSmartTurnAnalyzerV3`) → parakeet-mlx STT (streaming) → brain (via the OpenAI-compatible service) → sentence/clause aggregator → streaming TTS (mlx-audio) → output.
   - **Starting point:** use `kwindla/macos-local-voice-agents`, which reports under 800 ms voice-to-voice on M-series Macs with Pipecat and MLX. Pipecat has no built-in parakeet-mlx or mlx-audio TTS service, so write thin custom services under `server/services/` behind a common TTS interface, so that M3 can swap engines.
   - **Initial TTS:** Qwen3-TTS 1.7B Base, cloning the reference voice (see task 5). Chatterbox-Turbo is the fallback if its first-chunk latency is too high.
   - **Audio I/O:** use Pipecat SmallWebRTC with the prebuilt browser client in Chrome on localhost, **not** `LocalAudioTransport`. Chrome's echo cancellation stops the laptop speakers from triggering barge-in.
   - **Mishearing:** when parakeet-mlx's token confidence is low, mark the transcript as unclear in the context block (e.g. `heard (unclear): …`). The persona already reacts to out-of-place turns with "Sorry, what?", and this lets it do the same for real mishearings instead of confidently answering garbage.
2. Support interruptions: if the user speaks while TTS is playing, stop playback and cancel generation.
3. Build `server/metrics/`, a per-stage timing collector (VAD end, turn decision, STT final, LLM first token, first clause, TTS first chunk, audio out). Write JSON lines to `data/metrics/`, and make `make bench` print p50 and p90 per stage.
4. Measure resident memory with all models loaded and record it in `docs/memory-budget.md`.
5. **Reference voice:** write `scripts/design_voice.py`. It uses Qwen3-TTS **VoiceDesign** to create one original voice from a text description (not a clone of a real actor), and renders a neutral reference clip of 10–15 s to `persona/voice/`. The emotional reads (wry, warm, irritated, amused, tired, excited) and the laughs, sighs and fillers are rendered from the same voice in M3, which uses them.

   Every TTS engine clones from this set, so the voice survives engine swaps. The user picks the voice description; it is a persona decision.
6. **Keep the brain warm.** Measured on 2026-09-24:
   - Back-to-back turns start in ~130 ms.
   - After 15–30 s of idle the GPU clocks down and the first token takes ~350–400 ms.
   - If the cached persona prefix has been evicted, the first turn takes ~1 s.

   Fixes:
   - At session start, send a throwaway 1-token request with the stable prefix so its cache checkpoints exist before the first real turn.
   - Measure whether streaming STT during the user's speech keeps the GPU warm on its own. If it doesn't, send a tiny keep-warm request when VAD detects speech start.
7. Check for GPU contention: run the bench while the LLM and TTS overlap. If STT or TTS first-chunk latency degrades noticeably, record it; the fixes are the FluidAudio Neural Engine sidecar for STT, or Pocket TTS on CPU.
8. **Brain A/B by ear:** the voice loop must work with both brain profiles (`make server BRAIN=fast|dense`). Record p50/p90 voice-to-voice latency for each.

**Done when:** you can hold a natural spoken conversation on the laptop with interruption support, and the p50 voice-to-voice latency is under 1.5 s (fast profile).

**User steps:** Write the voice description for the persona, listen to candidates, and approve one reference voice. Talk to both brain profiles and pick one (the latency difference is easiest to judge in voice). Then talk to it for 15 minutes. Note in `docs/feel-log.md` every moment it felt human and every moment the illusion broke. Use Chrome, or headphones.

---

## M3 — Expressiveness and perceived speed

Until 2026-10-23 her voice was MiniCPM-o 4.5 speaking Gemma's words by teacher forcing (`server/voice/minicpm.py`),
with no direct emotion control: in the 2026-10-16 spike, instructions like "say this amused" changed delivery at
random. Since then one omni model writes and speaks her words itself (Qwen3-Omni by default), so its delivery follows
what it means and how they sounded. Tasks 1, 2 and 7 below were written for the old split; re-check each against
the omni model before doing it.

**Tasks**
0. **Her real voice.** Done for now on 2026-10-16: EARS speaker p056 (`persona/voice/README.md`). Her pace is
   `senses.speech.speed` (WSOLA, pitch kept; set to 1.2×, ≈ 192 wpm).
1. **Audible emotion.** Find what actually moves MiniCPM's delivery. Measure each option (duration, pitch range,
   blind listening):
   - per-emotion reference clips of her voice, swapped in by `<emotion=…>`;
   - emotional context before the spoken span (e.g. how she said her last line);
   - a voice-only engine with emotion control (OpenBMB VoxCPM2 on mlx-audio) if nothing else works.
2. **Vocal events** (`[laugh]`, `[sigh]` …): pre-rendered clips in her voice, played at the tag, unless MiniCPM
   performs a written form ("haha") naturally.
3. **Filler cache.** Play a filler in her voice right away when a turn ends and the real reply isn't ready within
   about 350 ms. Vary the fillers so they don't repeat noticeably.
4. **Listening backchannels ("duplex-lite").** Play a quiet "mm-hm" or "yeah" *while the user is still talking*,
   at natural mid-turn pauses. Rate-limit it, and never do it during a question. Reference:
   `maisterr/pipecat-backchannel`. This replaces most of what full duplex (M8) would have added.
5. **Speculative generation:** when Smart Turn confidence rises above a threshold, transcribe the audio so far and
   start the brain's prefill. Discard the result if the user keeps talking.
6. **How they sound.** Built on 2026-10-16 as a `their voice` note from prosody and arousal/valence; removed on
   2026-10-23, since the omni model hears their audio itself (decisions row 33).
7. **8-bit vs 4-bit by ear.** 4-bit hears ~160 ms faster (0.32 s vs 0.48 s) and saves ~4 GB. Keep it only if the
   voice is indistinguishable.
8. Emit body tags as intent events on an internal bus. There is no client yet, so log them. Include `nod` as a
   listening intent emitted alongside backchannels.

**Done when:** p50 voice-to-voice is under 1.5 s, fillers mask the rest, emotions audibly change delivery,
backchannels feel natural rather than mechanical, and the feel-log shows improvement.

**User steps:** Choose her voice. Blind-rate the emotion options.

---

## M4 — Long-term memory ("learns me")

**Tasks**
1. Stand up **Mem0 in local mode**, with no Docker:
   - LLM: the brain endpoint, via Mem0's OpenAI-compatible provider with `base_url`.
   - Embedder: Qwen3-Embedding-0.6B on MLX, served by a tiny local embeddings endpoint or used through Mem0's HuggingFace embedder, whichever is faster.
   - Vector store: Qdrant in embedded on-disk mode at `data/mem0/qdrant/`.
   - History DB: under `data/mem0/`.
   - Keep Mem0's graph memory **off**; it needs Neo4j.
   - Verify the current Mem0 version and config keys first. The research snapshot was v2.0.7.
2. Create **`data/companion.db`** (SQLite) for what Mem0 doesn't model: `episodes` (session transcript, timestamps, emotional salience), `diary` (in-character entries), and `relationship_summary` (rolling, versioned).
3. **Hot path:** before each LLM call, run `memory.search()` for the top-k facts and add the current relationship summary. Inject both into the dynamic suffix. **Never call `memory.add()` on the hot path.** Budget 60 ms or less.
4. **Cold path:** after each session, or when idle, a background job:
   - feeds the session to `memory.add()` for fact and preference extraction;
   - records the episode and its emotional moments in `companion.db`;
   - writes an in-character diary entry;
   - updates the relationship summary.

   Use the brain model only when no conversation is active.
5. **JSON reliability check:** Mem0's extraction needs valid structured output from the local model. Run 50 synthetic sessions and count failures. If more than a few fail, use JSON-schema/constrained decoding or a stricter extraction prompt.
6. **Self-notes: an identity that grows out of the relationship.** After each session, the companion rewrites a short first-person note in `companion.db`, at most about 150 words, on who it has turned out to be with this person: opinions it has formed, running jokes, how it talks with them.
   - The note is appended to the stable prefix, after `character.md`. Update it only between sessions, so the prefix cache stays valid during a conversation.
   - **Guard against becoming a mirror of the user:** the update prompt must keep opinions that differ from the user's, and flag any drift toward simply agreeing with them.
   - Keep every version so the user can review it and roll it back from the memory CLI.
7. Build a memory CLI with `list`, `search`, `show`, `export`, `delete <id>`, and `wipe`. It covers Mem0, `companion.db` and the self-notes history.
8. Write a test script: tell it a fact in session A, and in session B check that the fact comes up naturally when relevant and not otherwise. Also test a contradiction ("I moved to Denver" after "I live in Austin"): the old fact should be updated, not duplicated.

**Done when:** facts persist across restarts, retrieval stays under 60 ms, the extraction failure rate is under 5%, and the memory CLI works.

**User steps:** Use it across several days. Check the diary and memories for accuracy and anything creepy, and delete what shouldn't be there.

---

## M4.5 — Transport spike + Unity learning track (runs in parallel with M2–M4)

> **2026-10-16:** folded into M5. The plan is `docs/m5-body.md`; the user's setup steps are
> `docs/unity-setup.md`. The transport checks below are its Phase 3 gate.

This is the riskiest integration in the project, and the user is new to Unity, so start it early instead of at M5.

**User learning track** (at their own pace, starting during M1–M2; Claude Code writes a checklist in `docs/unity-learning.md` with current links):
1. Unity Essentials pathway (Unity Learn).
2. Install the current Unity 6 version supported by the Meta XR SDK. Note that Android XR glasses will later need Unity 6.5+.
3. Meta's passthrough / MR Utility Kit starter sample, built and running on the Quest 3S.
4. A hello-world scene: a cube anchored on the floor in passthrough.

**Tasks**
1. Write a minimal Unity test client and a matching server script that prove four things:
   - **Audio both ways:** mic goes up, and TTS comes down into a **spatialized Unity `AudioSource`**. Lip-sync and M7's spatial presence both depend on this.
   - **Latency:** round-trip audio latency on local Wi-Fi, measured with a loopback test.
   - **Echo cancellation:** the character's voice from the headset speakers must not trigger VAD or barge-in on the server.
   - **Data channel:** pose at 20 Hz up and intent messages down, with timing.
2. Test the candidates in this order:
   - a. **LiveKit:** Unity SDK 2.x on Quest, plus Pipecat `LiveKitTransport`, plus `livekit-server --dev` on the Mac (a native binary, no Docker). It's in production as of July 2026 and has shipped on Quest in an LLM-voice game.
   - b. **Pipecat WebSocket transport** with Opus or PCM. You get full control over audio, but you have to solve echo cancellation yourself.
   - c. **Pipecat Android SDK wrapped as a Unity plugin.** Last resort: its audio plays outside Unity, which breaks spatialization and lip-sync.
3. Write the results and the decision in `docs/transport-spike.md`, and update the CLAUDE.md architecture if the decision changes it.

**Done when:** one candidate passes all four checks on the Quest 3S, and the decision is recorded.

**User steps:** the learning track above, plus building and deploying the test client to the headset and reporting the results.

---

## M5 — The body: Quest 3S client

> **2026-10-16:** replaced by `docs/m5-body.md`. Changes from the tasks below: **MetaHuman is the primary
> avatar** (stock preset first; MetaPerson Creator then Rocketbox are fallbacks at a Quest perf gate,
> `docs/avatar-pipeline.md`), and she moves **on her own** as well as on brain tags (a CPU `BodyDirector` on the Mac,
> a first slice of M7). Decisions row 22.
>
> **2026-10-22:** her gestures come from a phase-annotated motion vocabulary (`protocol/motions.yaml`, after HandProxy
> and BML): her brain picks them, a point or a wave can aim at something in the room, strokes land on her words, and
> she lets go when she's cut off. Decisions row 30. Next for the body: the generated-gesture experiment (M8b), then
> sitting rebuilt on SAMP mocap with her hips matched to the real seat (behind the furniture gate above).

**Tasks**
1. Build the connection on the transport chosen in M4.5 (`docs/transport-spike.md`). Don't start M5 until M4.5 passes.
2. Write `protocol/` schemas (pydantic plus matching C# classes) for:
   - client → server: `pose` (head position and rotation, ~10–20 Hz), `gaze`, `scene_snapshot` (labeled anchors from MR Utility Kit: id, label, position, bounds), `scene_update`
   - server → client: `intent` (`walk_to`, `sit_on`, `lean_on`, `look_at`, `gesture`, `idle`), `emotion`, `speaking_state`
3. Write C# scripts for `client-unity/` that the user drops into their scene:
   - connection manager (audio up and down, data channel)
   - `IntentExecutor`: NavMesh movement to anchor targets, sit/lean via interaction points, look-at via head/eye IK, gesture clips via Animator triggers
   - idle life: breathing, blinks, eye micro-saccades, weight shifts, glance at the user
   - **listening behavior** (highest-value embodiment work): nods on `nod` intents and at the user's pauses, and eye-contact patterns (look away while "thinking", return at the end of a phrase). Quest 3S has no eye tracking, so "gaze" means head direction.
   - beat gestures and head motion keyed to TTS loudness; hand-authored clips for tag-triggered gestures (learned co-speech gesture models are all CUDA research)
   - lip-sync: uLipSync on the incoming TTS audio. Meta Audio To Expression is **not** an option, because it reads only the headset mic.
   - **appearance toggle:** realistic material ↔ **holographic** material (fresnel rim, scanlines, flicker, alpha), switchable at runtime. Holographic is also the natural look on see-through glasses, which can't draw black (M10).
4. Server side: keep a `WorldState` built from scene snapshots, and add the anchor list (for example "couch_1: couch") to the dynamic prompt so the brain can reference real objects.
5. **Later, after the rest of M5 works:** server-side face animation. The Mac knows the exact TTS audio and text, so generate timestamped ARKit/viseme curves there and send them over the data channel, synced to the audio playback clock. Evaluate NVIDIA Audio2Face-3D (open-sourced Sept 2025) by running its ONNX model through the CoreML execution provider. If it only runs on CUDA, flag it and use a phoneme/viseme-timing approach instead.

**Done when:** in the headset, the character stands in the real room, talks with synced lips, nods and holds natural eye contact while listening, walks to and sits on the couch when conversation calls for it, and switches between realistic and holographic looks.

**User steps:**
- Unity project setup (Meta XR SDK, MR Utility Kit, passthrough), baking the NavMesh at runtime from the scene mesh, and building to the Quest 3S. Claude Code should provide exact instructions for each.
- **Avatar, free tools only; realistic human is the priority.** Try these in order and check each one's blendshape set and triangle count at the time:
  1. **MetaPerson Creator** (Avatar SDK). The first avatar is free to create and export. It's photoreal, with a Humanoid rig and Mixamo-compatible FBX/GLB, and there's an official Quest/Unity sample. Build it from a pre-made base or from a photo you have rights to.
  2. **MetaHuman.** Free, and allowed in Unity since June 2025. Highest fidelity, but heavy for Quest: it needs low LODs and baking the face rig to blendshapes. This is the stretch option.
  3. **Microsoft Rocketbox** (MIT). Low-poly and made for VR, but it looks dated. Safe fallback.
- Body animation from Mixamo (free). Spend the realism budget on eyes, skin shading and motion before polygon count. Target roughly 30–50k triangles and 2K textures on Quest.

---

## M6 — Eyes: camera, objects and screen

**Tasks**
1. The client streams passthrough camera frames (Passthrough Camera API; see QuestCameraKit / Unity-QuestVisionStream for reference) at 1–5 fps, plus on-demand keyframes.
2. Server: run YOLOE (CoreML, with compute units set to allow the Neural Engine so detection stays off the GPU her model owns) with ByteTrack on the frames. Diff tracked objects over time and raise `new_object` events. Project detections into room coordinates using pose and depth from the client, and add them to `WorldState`.
3. **Ambient sight:** her model (Qwen3-Omni or MiniCPM-o) already understands images (checked 2026-10-23). Have it
   describe the latest frame every few seconds into a `seeing` field of the context block (only when it changes),
   so she knows what's around without being asked.
4. **On-demand vision:** when the user asks about what they're looking at ("what is this", "read that"), send the latest frame (downscaled to ~768 px) to her model's vision input. While it processes, play an in-character "let me look" line and turn the avatar's head toward the target.
5. **Screen agent:** a small macOS service using ScreenCaptureKit that captures the active window when asked (or when gaze indicates the user is looking at the monitor) and feeds it to the vision path. Do not read the screen through the headset camera.
6. Enforce privacy: never store raw frames or screenshots, only derived text.

**Done when:** the companion notices a newly placed object without being asked, correctly answers "what am I holding?", and can discuss what's on the Mac screen.

---

## M7 — Making it Johnny: presence and proactivity

**Tasks**
1. **Peripheral placement:** use gaze and head pose to pick positions at roughly 30–60° off the user's gaze direction, on valid floor or seating. When the user looks straight at the character, it can hold its ground (engaged) or drift out of view (ambient). Make the behavior depend on conversation state.
2. **Proactivity loop:** a separate scheduler that decides when to speak unprompted. Inputs: new-object events, time since the last exchange, what the user is doing, and relevant memories. Apply strict rate limits and a "don't interrupt focused work" rule. Log every proactive utterance and its trigger so the user can tune it.
3. **Presence when off-display:** use spatial audio from the character's position so it still feels present when it's out of view (important for narrow-FOV glasses later).

**Done when:** the feel-log shows proactive comments landing as welcome more often than annoying, and the peripheral behavior feels intentional.

---

## M8 — Full-duplex (watch-list, not scheduled)

As of 2026-09-24 this isn't viable on the target machine:
- The PersonaPlex-7B MLX ports run slower than real time at 8-bit on an M2 Max, which has *more* memory bandwidth (400 GB/s) than the M5 Pro (307 GB/s).
- At 4-bit the output is reported as garbled.
- It offers only preset voices, so it can't match the persona's reference voice.

**2026-10-16:** MiniCPM-o 4.5 does full duplex with a cloned voice on Apple Silicon through llama.cpp-omni.
The vendor reports RTF < 1 on an M4 Max; this machine is unverified. But only MiniCPM's own Qwen3-8B can choose
the words there. **2026-10-23:** that is now an option, since MiniCPM-o can be her whole model (`omni.model: minicpm`),
so its duplex mode no longer has to serve another brain.

Most of the human-likeness value comes from "duplex-lite" in M3: listening backchannels, fillers, speculative prefill and barge-in.

**Re-evaluate when** a full-duplex model runs on MLX below 0.7× real time on this machine *and* supports a custom or cloned voice. At that point the original plan still applies:
1. Benchmark it standalone.
2. If its brain is too weak alone, prototype a MoshiRAG-style hybrid, where the duplex model handles social timing and a stronger model injects substance.
3. Match voices.
4. Keep it behind a config flag, with the cascaded path always working.
5. Let an A/B comparison and the feel-log decide.

---

## M8b — Generated body motion (watch-list, not scheduled)

The user's idea is for her to move her body herself, without a clip library. As of 2026-10-17 she moves with
Mixamo clips (`docs/animations.md`), and the AI decides what and when (decisions row 24). The candidates to revisit:
- **Text to motion, streaming:** [FloodDiffusion](https://github.com/ShandaAI/FloodDiffusion) (~50 fps) and
  [DART](https://github.com/zkf1997/DART). She could describe a movement ("rubs the back of her neck") and get it.
- **Speech to gestures:** [LiveGesture](https://cvpr.thecvf.com/virtual/2026/poster/36398) (CVPR 2026),
  streaming full-body gestures from her voice, with no fixed list of gestures.

**Re-evaluate when** one runs on Apple Silicon (MPS or MLX, no CUDA-only kernels) fast enough to stream, inside the
memory budget. Start with the expressive upper-body layer; walking and sitting stay on clips, because they must
land on the real floor and couch. The protocol already carries free-form gesture names.

**2026-10-22 review** (decisions row 30): nothing released runs her whole body here. LiveGesture has no code. The
plausible piece is speech-driven gesture for her talking body: [StreamTalk](https://github.com/Xiangyue-Zhang/StreamTalk)
(ECCV 2026, MIT, 71M, streaming, with hands) and [GestureLSM](https://github.com/andypinxinliu/GestureLSM) (ICCV 2025,
MIT), both trained on BEAT2, which includes Sophie. No listening model is released (SARAH is paper-only). Text to
motion ([ARDY](https://github.com/nv-tlabs/ardy) has a Mac port) needs a 15 GB encoder and isn't real time on a busy
GPU. **Experiment, offline:** run both on her replies from `make voice-smoke` (CPU first, then MPS), retarget the
SMPL-X output onto her, and let the user compare it with the BEAT crossfade. Go if it looks more natural on at least
3 of 5 replies, generates at 0.5× real time or better with the server running, stays under 3 GB, and the hands don't
jitter. If it goes, it would replace the Stance layer's talking clips; her gestures from `motions.yaml` stay on top.

**2026-10-22 result** (`make gesture-spike`, decisions row 30): StreamTalk runs here unchanged behind a CUDA shim.
On the GPU it makes 0.24 s of work per second of her voice (CPU: 0.92), holds 3.8 GB, and with it generating
nonstop her voice-to-voice median stayed at ~1.19 s with no stalls (one first turn slow). Retargeted onto her
cleanly. **Waiting on the user's verdict** from the side-by-side videos in `data/gesture-spike/`.

## M9 — Personality fine-tune (optional)

**Tasks**
1. Build a dataset tool: the user tags their best in-character exchanges, plus "assistant-y vs. in-character" preference pairs.
2. Train a persona/style LoRA with mlx-lm (or mlx-tune for DPO), overnight, with other models unloaded. Style goes into the LoRA; facts stay in memory, not in weights.
3. Evaluate with a fixed prompt set, comparing the base model against the base plus the LoRA, and let the user blind-rate the outputs.

---

## M10 — AR glasses port (later)

Once the user picks glasses (likely an Android XR device such as XREAL Aura), swap only the client layer: camera, pose, depth, audio and rendering. Adjust for the narrow field of view: the "periphery" becomes the display edge, lean on spatial audio, and embrace the translucent look of additive displays in the character's styling. The server should need little or no change; if it does, that's an architecture bug to fix.

---

## Standing rules for every milestone

- Re-run `make bench` after any pipeline change and note any regressions.
- Keep `docs/memory-budget.md` current.
- If a recommended model or library is broken, superseded or CUDA-only, flag it and propose alternatives. Don't silently swap.
- Ask the user before any large dependency, paid service, or change to the architecture above.
