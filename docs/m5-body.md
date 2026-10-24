# M5 — Her body: a MetaHuman in passthrough on Quest 3S, driven by the Mac

The approved plan for M5 (2026-10-16). It replaces PLAN.md's M4.5 and M5 task lists; PLAN.md points here.

## Context

The voice loop works on the Mac (at the time: Gemma 4 Heretic brain + MiniCPM-o hearing/voice, browser client; one omni model since 2026-10-23). The next step is
giving her a body: a MetaHuman rendered on a standalone Quest 3S in passthrough, standing in the real room, speaking
with synced lips, and moving on her own — walking, sitting, leaning, looking, gesturing. This merges PLAN.md's M4.5
(transport spike, never run) and M5 (body client), swaps the avatar order (MetaHuman becomes primary; it was the
stretch option), and pulls a first slice of M7's autonomous placement forward. M3 leftovers and M4 memory stay open
and don't block this.

**User decisions (2026-10-16):**
- Locomotion = **directed + autonomous**: the brain's tags move her, and a server-side director moves her between turns.
- Avatar = **MetaHuman**, stock preset first to prove the pipeline; the user designs her look later.
- **Mac only at runtime.** The Windows PC (RTX 4070) may be used for one-off authoring/export steps only.
- Starting from zero: no Unity, no Unreal, headset not in developer mode, no Space Setup.

**Constraint check:** Quest Link is Windows-only and would need both machines live, so she renders **on the headset**
(standalone Android build). That makes the Quest's mobile GPU the binding budget for the MetaHuman.

## Your setup steps

`docs/unity-setup.md` (headset, Unity, Unreal). The MetaHuman steps are in `docs/avatar-pipeline.md`.

## Architecture: brain decides, headset executes

```
Mac (Python, bot process)                                     Quest 3S (Unity 6.3 LTS, URP)
──────────────────────────                                    ─────────────────────────────
BrainProcessor ── Body/Emotion tags ─┐                        SilverhandConnection (LiveKit Unity SDK 2.1)
                                     ▼                          ├─ mic ───────────── audio up ──────────▶ MiniCPM hearing
MiniCPMSpeech: splits each chunk's audio at the tag's           ├─ her voice ◀────── audio down ───────── (AudioSource on her head,
  char-proportional offset → cue frames ride between            │                                          spatialized; uLipSync reads it)
  audio frames (in sync with what she's saying)                 └─ data channel (JSON, protocol/)
BodyDirector (CPU, asyncio): conversation state + WorldState    SceneReporter (MRUK anchors, seat poses) ── scene ──▶ WorldState
  → gaze, nods, placement, sit/stand when idle                  PoseReporter (head, 15 Hz)          ── pose ───▶ WorldState
  brain intents override; rate-limited, config-driven           BodyController (motor layer only):
WorldState → context fields `room`, `you`, `them`                 locomotion · gaze · gesture layers, NavMesh, sit/lean,
                                                                  idle life, lip-sync, emotion → face, speech beats
```

The client contains **no decision logic** (CLAUDE.md: headset-independent AI). It reports what it sees and does, and
executes layered intents. The director runs on the CPU, never the LLM, so it costs no GPU.

## Phases

**Order of work.** Claude first writes `docs/unity-setup.md` and `docs/avatar-pipeline.md` so the user can start
installing (Phase 0, Phase 2 step 1), then builds Phase 1 on the server while they do. Once Unity is installed:
Phase 3 (transport gate) with a placeholder body, the face-bake spike and perf gate, then Phases 4–6. One commit per
completed task (no Claude attribution, per CLAUDE.md); `docs/milestones.md` gets the closing summary with latency,
fps and memory numbers.

### Phase 0 — Toolchain (the user's steps above; Claude saves them as `docs/unity-setup.md`)
1. Headset: developer mode, `adb devices` sees it (adb is already installed via Homebrew), Space Setup done.
2. **Unity 6.3 LTS** with Android Build Support. (Meta XR SDK 207 needs ≥ 6000.0.66f2; Meta's URP doesn't support
   6.5 yet; 6.0 LTS support ends this month.)
3. Claude creates the project in batchmode at `client-unity/` (URP, Android, OpenXR, Vulkan, Multiview, IL2CPP arm64)
   with `Packages/manifest.json`: Meta XR Core SDK 207 + MRUK 207 (Meta's npm registry), OpenXR, AI Navigation,
   Animation Rigging, Newtonsoft JSON, LiveKit Unity SDK 2.1.0 (git URL), uLipSync (git URL).
4. User opens it once, runs Meta's Project Setup Tool "Fix All", confirms the passthrough sample scene runs on the headset.
5. From then on Claude builds and deploys from the terminal: `make quest-build` (Unity batchmode,
   `Silverhand.Editor.Build.Quest`), `make quest-install` (`adb install -r`), `make quest-logs` (`adb logcat -s Unity`).
   The user only has to close the Editor during builds and put the headset on.
6. Git LFS for binary assets under `client-unity/` (fbx, png, tga, wav, asset bundles); Unity's Library/Temp/Logs ignored.

### Phase 1 — Server side (Claude; testable with no headset)
1. **Protocol.** `server/protocol/messages.py` (pydantic) + `protocol/README.md` data-channel section.
   `scripts/gen_csharp.py` emits `client-unity/Assets/Silverhand/Scripts/Protocol/Messages.g.cs`; a test fails if
   it's stale. Coordinates: Unity world space (metres, Y up) on the MRUK floor.
   - client → server: `hello` (client, version, avatar height), `pose` (head pos/rot, ~15 Hz, lossy), `scene`
     (anchors: id like `couch_1`, label, centre, size, yaw, seat poses), `body_state` (her root pos/yaw, posture,
     seated anchor, ~5 Hz), `intent_status` (id, started | arrived | failed | interrupted).
   - server → client: `intent` (id, **layer** locomotion | gaze | gesture, action walk_to | sit_on | lean_on | stand |
     turn_to | look_at | gesture | nod | idle, target anchor | point | user, speed, source brain | director),
     `emotion` (name, intensity), `speaking_state` (started | stopped | interrupted, utterance id).
     A new intent replaces the current one **on its layer only**, so a glance never cancels a walk.
2. **Transport switch.** `transport.kind: webrtc | livekit` in `server/config.yaml`; `server/voice/bot.py` builds
   SmallWebRTC (browser, unchanged) or Pipecat `LiveKitTransport` (headset). Add `pipecat-ai[livekit]` (and bump to
   1.12 if needed). `livekit-server --dev --bind 0.0.0.0` via `brew install livekit` (native, ~<100 MB);
   `make livekit`. A tiny token endpoint in the bot mints a room token for the headset. Client config holds the Mac's
   LAN IP.
3. **Body bridge.** `BrainProcessor._push_events` (`server/voice/brain.py:170`) stops discarding tags: it pushes a
   `BodyCueFrame(event, reply_char_offset)`. `MiniCPMSpeech` (`server/voice/speech.py`) holds cues for the chunk
   they fall in, splits that chunk's PCM at the char-proportional sample offset (after the WSOLA stretch), and yields
   the cue as an `OutputTransportMessageFrame` between the audio frames. Pipecat's output transport queues
   non-urgent messages in the same queue as audio (`MediaSender.handle_sync_frame`, checked in the installed 1.11),
   and that queue plays at real-time pace, so a shrug lands within about a word of where she wrote it. Cues are
   dropped on interruption.
   `speaking_state` comes from Bot{Started,Stopped}Speaking and interruption frames.
4. **`server/body/`** (new):
   - `world.py` `WorldState`: anchors, user head pose (+ sitting/standing from head height), her body state.
   - `intents.py`: tag `Body`/`Emotion` → `Intent`/`emotion`; validates anchor ids (unknown → dropped + logged);
     splits `walk_to:couch_1`.
   - `director.py` `BodyDirector`: watches conversation frames (user speaking, Smart-Turn pauses, thinking gap, she
     speaking, lull) and WorldState, and emits director intents:
     - gaze: at them while they talk with brief aversions; looks away while "thinking", back when she starts;
       during lulls looks at room objects and back at them;
     - nods at their mid-turn pauses (rate-limited; never on questions) — the `nod` listening intent from M3 #8;
     - placement: social distance 1–2.5 m; in view when the conversation is active, drifting 30–60° off their gaze
       in lulls; minimum dwell per spot; after a long lull, sits on a seat anchor; brain move intents lock out the
       director for a while.
     All thresholds in a new `body:` section of `config.yaml`; every director decision logged to `data/sessions/`.
   - Context: `room` (anchor ids + labels), `you` ("sitting on couch_1", "standing by table_1, ~2 m from them"),
     `them` (sitting/standing, moved) added at `server/voice/brain.py:188` through `ChangedContext` with coarse keys.
     `standing_rules.md` gets two sentences: she moves on her own too, and `you` is where her body is.
5. **Fake headset.** `scripts/body_smoke.py` (`make body-smoke`): a Python LiveKit participant sends `hello` +
   a canned room + poses, plays scripted WAVs ("come sit with me on the couch"), and asserts: her audio arrives,
   `speaking_state` brackets it, a `sit_on couch_1` intent arrives during her reply, director gaze/nod intents
   arrive while it talks. Records per-stage timing via `server/metrics/recorder.py`.
6. Tests: protocol round trip + C# freshness, intent mapping/validation, cue offset → sample split, director
   rules on a simulated world (placement band, dwell, override lock, nod rate limit), context rendering.

### Phase 2 — Avatar pipeline: MetaHuman → Unity → Quest (perf gate)
Research findings (2026-10-16): the MetaHuman licence (UE EULA since June 2025) allows Unity use, free for this project.
MetaHuman Creator runs inside **UE 5.8 on macOS** (since 5.7); autorig and texture synthesis need internet. There's
**no official Unity path** and no report of a MetaHuman on standalone Quest. The blocker is the face: at mobile LODs
expressions are pure RigLogic joints (669 blendshapes exist on LOD0 only), and Unity has no RigLogic. Expect
roughly LOD2–3 fidelity with ~52 baked blendshapes, not the UE cinematic look. All steps run on the Mac; the Windows
PC is only a fallback for any Mac-disabled authoring feature.

1. **Author (user, Claude writes `docs/avatar-pipeline.md`).** Epic Games Launcher → UE 5.8 (~60–100 GB, one-off;
   436 GB free) → MetaHuman plugin → MetaHuman Creator → a stock early-20s woman preset → assemble with
   "UE Optimized" (2K textures, card hair). Export FBX: head LOD3 (~2.5k verts, 283 face joints), body LOD1
   (try LOD2 if heavy), hair/brow/lash **cards** LOD3, eyes, teeth; plus the DCC export (DNA + textures).
2. **Face-bake spike (Claude, scripted).** Bake ARKit-52 shapes into the low-LOD head, two candidate routes, keep the
   first that gives clean shapes:
   - A: in UE, play one ARKit pose per frame through the face rig (MetaHuman's ARKit mapping pose asset), export that
     animation as FBX; `scripts/blender/frames_to_shapekeys.py` turns each frame into a shape key.
   - B: Blender + Poly Hammer **Character DNA** (free GPLv3 base edition, Apple Silicon, open beta): evaluate the DNA
     rig per pose and store shape keys.
3. **Optimize (Claude, Blender headless, `blender -b -P`).** `scripts/blender/build_avatar.py`: strip face joints to
   jaw/eyes/head, reduce the body skeleton to the Humanoid set (+ twist), merge into ≤3 skinned meshes (body+head,
   hair, eyes), 2K texture atlas, export one FBX to `client-unity/Assets/Silverhand/Avatar/`. Target ≤50k tris,
   ≤~120 bones, 4 influences. Install Blender with `brew install --cask blender` (free).
4. **Unity import.** Humanoid rig; Mixamo clips retargeted (user downloads with a free Adobe ID; Claude lists which).
   `AvatarDefinition` ScriptableObject maps ARKit names → blendshape indices and head/eye bones, so all motor/face
   code is avatar-agnostic. Shaders: pre-integrated skin Shader Graph adapted from Unity's free URP Defender demo,
   double-sided alpha-cutout hair cards, a simple parallax eye shader — each including the Depth API occlusion HLSL.
5. **Perf gate on the headset** before Phases 4–5 depend on her: her + passthrough + occlusion + idle anim + blendshapes
   animating, OVR Metrics Tool ≥72 fps stable. Cut in order: hair LOD, body LOD, textures to 1K, simpler skin. If it
   still fails or looks uncanny at LOD3, stop and let the user choose the fallback (MetaPerson Creator, then Rocketbox).
- Phase 3–4 work doesn't wait for this: it uses a placeholder Humanoid (Mixamo Y Bot) until the gate passes.

### Phase 3 — Unity client skeleton + transport gate (= the M4.5 checks)
`client-unity/Assets/Silverhand/Scripts/`:
- `Net/SilverhandConnection.cs`: LiveKit room join (token from the Mac), mic publish, her track →
  `AudioStream(track, audioSource)` on her head bone (spatial blend 1), data send/receive, reconnect.
- `World/SceneReporter.cs` (MRUK scene loaded → anchors with stable ids, `SeatPoses` for couches) and
  `World/PoseReporter.cs`.
- Gate on the headset, recorded in `docs/transport-spike.md`: (1) audio both ways, spatialized; (2) round-trip
  latency on Wi-Fi; (3) her voice from the headset speakers doesn't trigger VAD/barge-in (LiveKit 2.1 added echo
  cancellation on the Unity audio path); (4) pose up at 15 Hz and intents down, timed. If LiveKit fails on Quest,
  fall back to Pipecat's WebSocket transport (plan B in PLAN.md).

### Phase 4 — Motor layer (Unity)
- `Body/BodyController.cs`: three layers (locomotion, gaze, gesture) with replace-on-layer semantics; reports
  `body_state` + `intent_status`.
- Locomotion: MRUK `SceneNavigation.BuildSceneNavMesh()` at runtime; NavMeshAgent moves her, its velocity drives a
  speed blend tree of in-place Mixamo clips (idle, walk, turn-in-place, start/stop); `NavMesh.SamplePosition` snaps
  director points, failures reported back.
- Sit/lean: approach MRUK seat pose, turn, sit-down clip aligned with `MatchTarget`, seated loop, stand-up; lean on
  wall/table edges the same way. Custom work (no Meta sample sits a character).
- Gaze: Animator humanoid IK (`SetLookAtWeight`) for head/body, eye bones aimed separately with saccades; Animation
  Rigging only if needed (profile first; it may run on the main thread on Quest).
- Gestures: Animator triggers on an upper-body layer (shrug, nod, shake_head, wave, point) — Mixamo + hand-tuned.
  Since 2026-10-22: her motion vocabulary in `protocol/motions.yaml`, bone gestures plus right-arm clips played by
  their phases, a point aimed by IK (`docs/animations.md`, decisions row 30).
- Idle life: breathing additive, blink, weight shifts; speech beats + head motion from her voice loudness.

### Phase 5 — Face
- uLipSync on the same AudioSource as LiveKit's `AudioStream`; profile calibrated on her p056 voice (Claude renders
  vowel calibration clips through MiniCPM). Phonemes → the face blendshapes from Phase 2.
- `emotion` → blendshape presets crossfaded by intensity (warm/amused → smile; irritated → brow down; sad → inner
  brow up + frown; curious → brow raise; tired → heavier lids).

### Phase 6 — Presence polish
- Depth API occlusion (supported on 3S via stereo tracking cameras): her shaders include `EnvironmentOcclusionURP.hlsl`
  so the real couch hides her legs.
- Contact shadow on MRUK's floor/furniture mesh with a transparent shadow-catcher material (grounding matters more
  than polygon count).
- Realistic ↔ holographic material toggle (already in PLAN.md M5).

## Files (representative)
- New: `server/protocol/messages.py`, `server/body/{world,intents,director}.py`, `scripts/gen_csharp.py`,
  `scripts/body_smoke.py`, `docs/unity-setup.md`, `docs/avatar-pipeline.md`, `docs/transport-spike.md`,
  `client-unity/` (Unity project; `Assets/Silverhand/{Scripts,Editor,Animations,Avatar}`), `tests/test_protocol.py`,
  `tests/test_body_*.py`.
- Changed: `server/voice/bot.py` (transport switch, data channel), `server/voice/brain.py` (cues, context fields),
  `server/voice/speech.py` (cue timing), `server/config.yaml` (`transport.kind`, `body:`), `server/brain/standing_rules.md`,
  `protocol/README.md`, `Makefile` (`livekit`, `body-smoke`, `quest-build`, `quest-install`, `quest-logs`),
  `pyproject.toml`, `.gitignore`/`.gitattributes`, `CLAUDE.md` + `PLAN.md` + `docs/decisions.md` (avatar order,
  M4.5/M5 merge, autonomy slice), `docs/memory-budget.md` (livekit-server).

## Verification
- `make test` (all new unit tests) and `make body-smoke` (fake headset over LiveKit, end to end) on the Mac.
- `make bench`: voice-to-voice over LiveKit vs SmallWebRTC; no regression beyond network cost.
- Editor: MRUK prefab rooms + Meta XR Simulator (macOS) for walking/sitting without the headset.
- Headset (user reports): transport gate (Phase 3); OVR Metrics Tool fps ≥ 72 stable with her in view, speaking,
  occlusion on; she stands on the real floor, lips match, nods while you talk, looks away while thinking, walks to and
  sits on the real couch when asked and on her own after a lull, drifts to your periphery when idle.
- Server memory: unchanged models; add livekit-server RSS to `docs/memory-budget.md`.

## Risks and fallbacks
1. LiveKit native libs on Quest aren't officially supported → spike in Phase 3 first; WebSocket transport fallback.
2. MetaHuman face bake is manual and lossy (free Blender tool is beta), mobile skinning/hair/skin shading may miss
   72 fps, and a LOD3 face may look uncanny → Phase 2 spike + perf gate; body code is avatar-agnostic (Humanoid rig +
   `AvatarDefinition`), so MetaPerson Creator or Rocketbox drop in. The user decides the fallback at the gate.
3. uLipSync reading LiveKit's AudioSource on Android → verify early in Phase 3; fallback: server-sent viseme timing.
4. Sitting needs custom animation alignment → budget time; start with a simple sit/stand pair.
5. Echo on the headset speakers → LiveKit 2.1 AEC; fallback: server ignores VAD below a threshold while she speaks.
6. MetaHuman cloud autorig/texture timeouts (reported outside the US) or a Mac-disabled feature → the Windows PC for
   that one-off step only; nothing runtime depends on it.
