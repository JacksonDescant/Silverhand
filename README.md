# Silverhand

**A virtual person who shares your room. She stands in your real space through a mixed-reality headset, hears your voice, answers out loud in about a second, and moves, looks and gestures like someone who is actually there. All of her AI runs on a laptop, with no cloud.**

> Built in the spirit of Joi from *Blade Runner 2049* and Johnny Silverhand from *Cyberpunk 2077*. It's also an HCI course project asking whether a fully local, always-present embodied agent can hold conversations that feel natural.

AI companions today live in apps you open and close. Silverhand explores the alternative: someone who stays in the room between conversations. **The measure of success is how human she feels, not how useful she is.** She isn't an assistant. When those goals conflict, natural conversational timing comes first, then personality, memory, body behaviour and, last, visual fidelity.

<p align="center">
  <img alt="Her full body in eight frames of conversation motion, seen from the front and the side" src="docs/images/her-standing.jpg">
</p>
<p align="center">
  <img alt="Her face at rest, smiling and speaking, rendered at the headset's resolution" src="docs/images/her-face.jpg" width="720">
</p>
<sub>Rendered from the Unity project at the Quest's pixel density. Her MetaHuman model is built for free tools and a standalone headset, and visual fidelity is still a work in progress.</sub>

## What she does

| | |
|---|---|
| **Talks like a person** | One model hears your audio, decides what to say and speaks it. Nothing passes through a transcript on the way, so she reacts to how you sound: *"Wait, are you good? You sound kinda down."* |
| **Takes turns** | She waits for you to finish a thought, doesn't jump in on a pause, and stops the moment you interrupt her. Her gestures let go at the same time, the way a person yields the floor. |
| **Knows your room** | The headset's room scan labels your couch, chairs, tables and windows. She can walk to them, sit, lean, look or point at them by name. |
| **Has a body language of her own** | Her replies carry tags for gestures and movement, so what she does comes from what she means. *"I'm coming…"* arrives with a walk to the couch. |
| **Behaves between sentences** | She looks away while thinking and back when she speaks, nods at your pauses, glances around the room in lulls, and sits down on her own after a long one. |
| **Speaks with real lips** | Her mouth is driven by phonemes taken from her own voice, shaped with coarticulation and timed to the sound on the headset. |
| **Stays private** | Every model runs on the Mac. The headset is a thin client: mic, head pose and rendering. |
| **Remembers between sessions** | Explicit facts and searchable conversations persist locally, with correction and forgetting controls. This first version uses keyword retrieval; see [memory details](docs/memory.md). |

<p align="center">
  <img alt="Her face speaking side by side: loudness-driven jaw on the left, phoneme lip-sync on the right" src="docs/images/lipsync.gif" width="640">
</p>

## A conversation with her body

From the end-to-end smoke test, which runs a fake headset over the real transport and checks what comes back:

| You say | She says | What her body does |
|---|---|---|
| "Come sit with me on the couch" | "I'm coming…" | Walks to `couch_1`, sits, nods |
| "What do you think of that table?" | *(her opinion of it)* | Looks at `table_1` |
| "You can get up now" | "I'm fine right here" | Shrugs and stays seated |

The model writes those movements inline with its words:

```text
I'm coming <move=sit_on:couch_1> <gesture=nod>
```

The server strips the tags out of her voice, validates each target against the room, and times the gesture so its stroke lands on the word rather than starting on it. An unknown target is dropped, and repeated gestures are filtered (she once shrugged 12 times in 16 turns).

## How it works

The Mac is the brain and the headset is a thin client, so the AI stays independent of the headset and can later move to AR glasses.

```mermaid
flowchart LR
    subgraph Q["Quest 3S (Unity)"]
        mic[Mic + echo cancellation]
        pose[Head pose + room scan]
        render[Her body, lips<br/>and spatial voice]
    end
    subgraph M["MacBook Pro (one Python process)"]
        turn[Turn-taking<br/>Silero VAD + Smart Turn]
        omni[Qwen3-Omni<br/>hears, writes, speaks]
        ear[Parakeet<br/>history and log]
        lips[Phonemes to visemes]
        dir[Body director<br/>gaze, nods, placement]
        world[World state]
    end
    mic -->|WebRTC audio| turn --> omni
    turn --> ear
    pose -->|data channel| world --> omni
    world --> dir
    omni --> lips
    omni -->|her tags| dir
    omni -->|WebRTC audio| render
    lips -->|mouth tracks| render
    dir -->|intents| render
```

| Part | What it uses | Why |
|---|---|---|
| **Her mind and voice** | [Qwen3-Omni 30B-A3B](https://huggingface.co/mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit) on MLX, or MiniCPM-o 4.5 in a cloned voice with `MODEL=minicpm` | A single model can hear tone and choose its own delivery. It replaced a two-model pipeline in which one model wrote and another read aloud. |
| **Turn-taking** | Silero VAD + Pipecat Smart Turn v3.2 on the CPU | Turn endings are judged from audio, with a hard cap of 1 second of silence |
| **Her words on record** | Parakeet-TDT v2, about 20 ms per utterance | Conversation history and logs. It also listens back so her voice stops at her last written word. |
| **Lips** | wav2vec2 phonemes on the CPU, 30–40 ms per second of voice | Visemes with coarticulation, anchored to voice onsets on the headset |
| **Body** | A CPU director for gaze, nods and placement, plus real conversation mocap (BEAT) | Her brain picks what and at what; recorded motion does the moving |
| **Transport** | LiveKit (Unity SDK + a local `livekit-server`), or SmallWebRTC in Chrome for development | Spatial audio both ways, with a typed data channel for everything else |
| **Her look** | MetaHuman, baked in Blender and brought to Unity (URP, OpenXR, Meta XR SDK, MRUK) | Free tools, and realistic enough to test presence on a standalone headset |

Everything on the data channel is a typed message: pydantic on the server, generated C# on the client. See [`protocol/README.md`](protocol/README.md).

## Numbers

Latency is voice to voice: from the end of your speech to the first sound of her reply. Every pipeline stage logs its timing.

| Measure | Result |
|---|---|
| Scripted median, Qwen3-Omni | **0.74 s** (p90 1.08 s, 30 turns) |
| Scripted median, MiniCPM-o | 0.77 s (p90 1.12 s, 20 turns) |
| Scripted median, the old two-model pipeline | 1.17 s |
| Live conversation, Qwen3-Omni | about 1.2 s median (25 turns) |
| First headset build, for comparison | 3.4 s |
| Memory, full stack | about 25 GB with Qwen, 17 GB with MiniCPM, on a 64 GB M5 MacBook Pro |
| Echo cancellation on the headset speakers | 0 self-interruptions in 16 turns |
| Tests | 162 tests collected; current validation and native runtime limits are documented in [memory details](docs/memory.md) |

For scale, people typically start replying within about 200 ms of a turn ending ([Stivers et al., 2009](https://doi.org/10.1073/pnas.0812867106)). There's still a gap to close.

## What building her taught us

The project keeps a running log of what breaks the illusion, in [`docs/design-lessons.md`](docs/design-lessons.md). A few entries:

- **Waiting breaks it before anything else does.** At 3.4 s, slow answers were the first complaint, ahead of how she looked. A good body doesn't survive 3-second silences.
- **Constant eye contact is off-putting.** A locked-on stare reads as surveillance, not attention. Social gaze needs aversion.
- **Acted animation kills immersion; real conversation motion doesn't.** Mocap of real people replaced canned clips. Acted motion is legible but reads as performance.
- **A speaker's rest isn't a listener's rest.** An always-present agent spends most of its time not talking, so the idle pose sets the impression.
- **Silent failures read as her ignoring you.** "Always present" is a reliability requirement as much as a behaviour.
- **A check that skips the real path proves nothing.** Lip-sync passed every laptop test while her mouth barely moved in the headset.
- **One mind, not a writer and a reader.** Hearing and speaking with the model that thinks lets tone flow both ways. A transcript in the middle drops it.

## Getting started

You need an Apple Silicon Mac with about 64 GB of memory, [uv](https://docs.astral.sh/uv/), and about 35 GB of disk for models. The headset path also needs a Quest 3S in developer mode, Unity 6000.3 and `brew install livekit`.

**Talk to her in the browser.** No headset needed:

```bash
make setup
make models
make voice
```

Then open http://localhost:7860 in Chrome.

**Bring her into the room:**

```bash
make quest-build
make quest-install
make up
```

`make up` restarts LiveKit and the bot together in one terminal. First-time headset setup is in [`docs/unity-setup.md`](docs/unity-setup.md), and building her avatar is in [`docs/avatar-pipeline.md`](docs/avatar-pipeline.md).

### Everyday commands

**No headset:** use the [Meta XR Simulator setup](docs/simulator-setup.md) on Apple Silicon macOS.
`make sim-check` checks client prerequisites, `make sim-setup` configures desktop OpenXR, and `make sim-open`
opens the existing scene with a local JPG passthrough configuration for Play Mode. Live conversation uses
the same local server (`make up`).
Measured local voice-buffer, microphone and lip-sync trials are in [voice simulator testing](docs/voice-simulator-testing.md).

| Command | What it does |
|---|---|
| `make up [MODEL=qwen\|minicpm]` | Everything for the headset: LiveKit and the bot |
| `make voice` | The voice loop in Chrome |
| `make voice-smoke` | Scripted end-to-end voice test with timings |
| `make body-smoke` | A fake headset over real LiveKit: room, poses, speech in; audio, intents and timing checked |
| `make omni-ab` | Scripted A/B of the two models, with a blind rating page |
| `make persona-check` | Measures assistant tells, pushback and coherence |
| `make bench` | Summarises latency by stage |
| `make quest-faces`, `quest-poses`, `quest-mouth` | Render her at the headset's resolution to check changes without putting it on |
| `make quest-perf` | Headset frame rate |
| `make memory-list` | Inspect saved facts for the active local profile |
| `make memory-smoke` | Synthetic cross-session memory checks and lookup timing; no models |
| `make sim-baseline` | Model-free walking/sitting checks in Meta XR Simulator |
| `make test` | The unit tests |

Model IDs, ports and thresholds live in [`server/config.yaml`](server/config.yaml). Her personality lives in [`persona/character.md`](persona/character.md), loaded at runtime and never hardcoded. It's behavioural by design: how she talks and thinks, with no backstory or scripted roleplay.

## Project layout

```
server/          the brain: voice pipeline, her prompt and tags, body director, typed protocol, metrics
client-unity/    the Quest app: connection, room and pose reporting, her body, lips and gaze
protocol/        message and motion specs shared by both sides
persona/         who she is, and her reference voice
scripts/         smoke tests, A/B runs, model download, avatar and Blender tooling
docs/            decisions, design lessons, milestones, setup guides
tests/           the unit tests
```

[`docs/decisions.md`](docs/decisions.md) records every significant choice, with the numbers and alternatives behind it.

## Limitations and what's next

- **Memory is an initial implementation.** Local facts and conversations persist across sessions, but semantic retrieval, a diary and relationship summaries are still to come. See [memory controls and limits](docs/memory.md).
- **She only speaks when spoken to.** Unprompted comments, with strict rules for when she may speak, are still to come.
- **Her face and sitting need work.** On the headset she loses detail and shows little emotion, and sitting on real furniture still looks stiff.
- **She can't see yet.** Answering questions about what you're looking at, through the headset's cameras, is planned.
- **Interruptions and crashes aren't fully measured.** Interruptions work in headset testing, but stop times and crash-free session length aren't logged yet.
- **Qwen3-Omni trades some quality for speed and tone.** It writes less well than the larger model it replaced, and it can't clone a voice. MiniCPM-o keeps the cloned voice.
- **It needs serious hardware.** The full stack only runs on a high-memory Apple Silicon Mac, and Apple Silicon only by design.

Further out: true full-duplex conversation, generated body motion, and a port to lightweight AR glasses.

## Privacy

Everything stays on the Mac. Session logs and transcripts are written to `data/`, which is git-ignored and never leaves the machine.

## License

This is a personal, non-commercial project and the repository is private, with no open-source license. It includes third-party work under its own terms, some of it non-commercial: the reference voice is EARS speaker p056 ([CC BY-NC 4.0](persona/voice/README.md)), and the model weights, MetaHuman and motion data each carry their own licenses. See [`docs/decisions.md`](docs/decisions.md) and [`docs/animations.md`](docs/animations.md).
