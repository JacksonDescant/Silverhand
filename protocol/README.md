# Protocol

This is the spec for everything that crosses a boundary:
- **LLM output markup**, parsed by `server/brain/tags.py`.
- **Data-channel messages**, defined as pydantic models on the server with matching C# classes on the client.
- **Her motion vocabulary** (`protocol/motions.yaml`), shared by the server and the client.

Update this file whenever a message changes.

## LLM output markup

The brain's reply is streamed as plain speech with inline tags. The model learns the tags from `server/brain/standing_rules.md`. `server/brain/tags.py` splits the stream into **text** (spoken by MiniCPM-o) and **events** (for her body and face, sent between her audio frames where she wrote them; see "Timing" below).

| Kind | Syntax | Example | Event |
|---|---|---|---|
| Vocal sound | `[name]` | `[laugh]` | `Vocal(name)` |
| Tone | `<emotion=name>` at a clause start (`tone=` and `mood=` are accepted as aliases) | `<emotion=wry>` | `Emotion(name)`, which applies until the next one |
| Gesture | `<gesture=name>` or `<gesture=name:target>` | `<gesture=shrug>`, `<gesture=point:window_frame_1>` | `Body("gesture", "point:window_frame_1")` |
| Look | `<look=target>` | `<look=user>`, `<look=couch_1>` | `Body("look", target)` |
| Move | `<move=action:target>` | `<move=walk_to:couch_1>` | `Body("move", "walk_to:couch_1")` |

**Vocabularies.** The standing rules list the preferred names; the gesture list in them is filled from `protocol/motions.yaml`. The parser accepts any lowercase `[a-z_]` name, so new emotions and gestures don't need a parser change. The body takes only gestures in her motion vocabulary, by name or alias (`nodding` plays `nod`) and drops the rest, with the reason, in the session's body log. Spaces by a colon are dropped (`point : window_1` is `point:window_1`).

| Kind | Known names |
|---|---|
| Vocal | `laugh`, `chuckle`, `sigh`, `gasp` |
| Emotion | `neutral`, `wry`, `warm`, `amused`, `irritated`, `tired`, `excited`, `sad`, `curious` |
| Gesture | `shrug`, `nod`, `shake_head`, `wave`, `point` (and `laugh`, `chuckle`, `sigh`, `gasp`, from her sounds). `wave` and `point` take a target; a wave without one is at the user. |
| Move actions | `walk_to`, `sit_on`, `lean_on`, `stand`. A move written as a gesture is read as the move, and a look written as one (`<gesture=look:user>`) as the look. |
| Targets | `user` (`them`, `you`, `me`), an anchor id from the context block, a bare word for the nearest of that kind (`couch`, `window`), or the word her context reads with the id's index (`window_1` for `window_frame_1`). A made-up index (`couch_9`) is dropped. `walk_to:user` comes over to them. |

**Robustness rules** (the model will sometimes get the syntax wrong):

| Input | Handling |
|---|---|
| A tag split across stream chunks | Buffered until it completes. |
| A stage direction in brackets or asterisks, e.g. `*laughs*`, `[light chuckle]`, `[shrugs]`, `*shakes her head*` | `Vocal` when one of its first three words is a known sound; else a `gesture` when its words name one of her gestures (`protocol/motions.yaml`, aliases included); else dropped and never spoken (`Dropped(raw)`, logged). Qwen3-Omni writes these about as often as the tags themselves (2026-10-23). |
| A sound written as a tag, e.g. `<sigh>` | `Vocal`. |
| Markdown bold markers `**` | Stripped. |
| Closing tags such as `</emotion>`, and unknown `<key=value>` tags | Dropped. |
| `<` or `[` that can't start a tag (e.g. `x < 5`), or one with no closer within 48 characters | Kept as literal text. |
| Whitespace left where a tag was removed | Collapsed, so her voice never gets double spaces. |

With `omni.model: qwen` the same parser also runs inside the model's own loop (`server/voice/omni.py` Reading), so its talker only ever reads her clean words.

## Dynamic context block

The stable system prompt (the persona plus the standing rules) never changes during a session. That keeps it byte-identical, so the prefix cache stays warm.

Per-turn context goes at the top of the user's message:

```
<context>
time: Thursday evening, 9:14 pm
</context>
what the user actually said
```

Fields are sent **only when they change** (`ChangedContext`). The time is sent at the start of a session and again when the part of day changes. Repeating unchanged fields every turn made the model treat them as topics.

Some fields are per-turn rather than persistent, and are sent only on the turn they apply to, such as `event: they just got here` when someone connects. How they sounded isn't a field: since 2026-10-23 the model hears their turn's audio itself, in place of their words (`server/voice/brain.py`); history keeps the transcript.

History keeps each message exactly as it was sent, context included, so each prompt extends the previous one exactly; the persona before it is cached once per session. Later fields are memories (M4) and what the camera sees (M6). The body fields (`room`, `you`, `them`) are below.

### Body context

When a headset is connected, `server/body/world.py` adds three fields, each sent only when it changes at a coarse
granularity (so walking a step isn't news):

```
room: couch_1 (couch), table_1 (table), window_frame_1 (window)
you: standing near table_1, a couple of metres from them
them: sitting on couch_1
```

- `room` lists the labelled things from the headset's Space Setup, without walls, floor and ceiling. These ids are
  the only targets her tags may use.
- `you` is where her body is: sitting on / leaning on an anchor, walking, or standing near one, plus how far from
  them (close, a couple of metres, across the room).
- `them` is the user's posture from their head height against their standing height, and the seat they're on.

## Data channel (client ↔ server)

JSON objects over the transport's data channel (LiveKit data packets for the headset). Every message has a `type`.
The pydantic models in `server/protocol/messages.py` are the source of truth; the Unity client's C# classes
(`client-unity/Assets/Silverhand/Scripts/Protocol/Messages.g.cs`) are generated from them by
`uv run python -m scripts.gen_csharp`, and `make test` fails if that file is stale. Protocol version: 1.

**Coordinates:** the client's world space. Metres, Y up, Unity's left-handed axes, origin on the room floor. Yaw is
degrees around Y, 0 = facing +Z. Fields left empty are omitted rather than sent as `null`.

### Client → server

| Type | When | Fields |
|---|---|---|
| `hello` | on connect | `client`, `version`, `avatar_height` (m) |
| `pose` | ~15 Hz, lossy | `head_position` (Vec3), `head_rotation` (Quat), `t` (client seconds) |
| `room` | when the headset's scene loads, and on change | `anchors`: `id` (e.g. `couch_1`), `label` (MRUK label, lowercased), `center`, `size`, `yaw`, `seats` (`position`, `yaw`) |
| `body_state` | ~5 Hz and on posture change | `position`, `yaw`, `posture` (standing, walking, sitting, leaning), `anchor` (what she sits on or leans against) |
| `intent_status` | as an intent progresses | `id`, `status` (started, arrived, done, failed, interrupted), `reason` |

Anchor ids are what the brain uses in `<move=sit_on:couch_1>` and `<look=couch_1>`, so the client keeps them stable
for the whole session (label plus index, in a deterministic order).

### Server → client

| Type | Fields |
|---|---|
| `intent` | `id`, `layer`, `action`, `target` (`kind`: user, anchor, point; `anchor` or `point`), `name` (gesture), `speed` (slow, normal, brisk), `duration` (s; gaze: 0 = until replaced; gesture: how long its stroke is held), `lead` (s; gesture: until its stroke should land, 0 = no word to land on), `source` (brain, director) |
| `emotion` | `name`, `intensity` (0–1). Applies until the next one. |
| `mouth` | `fps`, `onsets` (s into the chunk's audio where a sound starts after a pause), `shapes` (face shape names), `frames` (base64, one byte per shape per frame, 0..255 = 0..1), `gap` (s of silence between the reply's previous chunk and this one; -1 for its first; 0 between a chunk's sections), `section` (0 for a chunk's first). A few per chunk of her voice, sent while it's being made; see "Mouth" below. |
| `speaking_state` | `state`: started, stopped, interrupted |

**Layers.** Each action belongs to one layer, and a new intent replaces the current one **on its layer only**, so a
glance never cancels a walk:

| Layer | Actions |
|---|---|
| locomotion | `walk_to` (an anchor, a point, or the user: the headset picks a spot ~1 m in front of them), `sit_on`, `lean_on`, `stand`, `turn_to`, `idle` |
| gaze | `look_at` (with `duration` > 0 it's a glance; then her gaze returns to the user) |
| gesture | `gesture` (`name` from `protocol/motions.yaml`; `target` for a wave or a point) |

The client can't always do what it's asked (no path, no seat): it reports `failed` with a reason and stays put.

**Timing.** Intents and emotions that come from tags in her reply are sent between her audio frames at the point
where she wrote the tag (char-proportional within each spoken chunk; `server/voice/speech.py`). A gesture goes its
preparation (`prep`) earlier, as far back as the start of its chunk, with the lead it got in `lead`, so its stroke
lands on the word: the headset stretches or squeezes the preparation to fit. Director intents (gaze, nods,
placement) and `speaking_state` go out immediately. The headset's audio playout delay isn't measured yet, so strokes
may land a little early.

**Cut off.** On `speaking_state: interrupted` the headset lets every gesture go (0.2 s), and her body stops talking.

## Mouth

Her lips follow the sounds she makes (`server/voice/mouth.py`). While a chunk of her voice is being made on the Mac
(much faster than it plays, a second of it at a time), a phoneme recogniser runs over the audio made so far on
the CPU (`bookbot/wav2vec2-ljspeech-gruut`, exported to ONNX by `make models`; ~30-40 ms per second of voice). Each
sound becomes a viseme, a mouth target over her face shapes: her ARKit-named shapes plus speech shapes baked for this
(`mouthLowerLipBite` for f/v, `mouthLipsTowards`, `mouthLipsTighten`, `mouthCornerNarrow`, `tongueTipUp`,
`tongueOut`). Targets blend by dominance (Cohen-Massaro): lips close fully for p/b/m and touch the teeth for f/v,
rounding starts early, tongue consonants borrow their lips from the vowels around them. The mouth leads the sound by
`senses.mouth.lead` (0.04 s). Each chunk's lips go out in sections, as urgent messages (`LipSections` in
`server/voice/speech.py`): once a second of its audio is made, again each time the audio made has doubled, and the
rest when it's complete, each up to 0.4 s before the end of the audio so far (`mouth.SETTLE`: the recogniser and the
blending look ahead), its first frames eased from where the last left off. The first carries `gap`, the pause put in
before the chunk. Most sections reach the headset before it plays that far; a reply's first lands about 0.3 s after her
first sound. (Whole chunks, sent once complete, arrived after they'd started playing: a reply's first by 0.2-0.9 s.)

Messages and audio reach the headset by different paths, so the headset (`MouthTracks`) never plays a track from
when it arrives, but on its audio clock. `VoiceMeter` marks each moment a sound starts by the same rule as the Mac
(`onsets()`: a 10 ms frame 30 dB under her voice's peak after 0.15 s of quieter ones). A reply's first track starts
at the reply's first sound (less how late that sound tends to be heard: 0-0.14 s, learnt from the next correction),
each later one where the one before it ended plus its `gap`, whether or not its first sound is heard (chunks are
about 0.15 s apart, so often not; a chunk's later sections start mid-sound), and every onset a track lists pulls it
back in step. Without a track her jaw
follows her loudness. `make quest-mouth` renders her face on her recorded replies, before and after, with her voice;
`make quest-mouth-timing` replays a session captured by the fake headset (`body_smoke.py --recorded --capture`)
through the headset's own code and scores how much of her voice had lips in time.

## Motions

`protocol/motions.yaml` is her motion vocabulary, after HandProxy (Liang et al., IMWUT 2025) and BML's sync points:
each gesture is annotated with its phases (preparation up to the stroke, an optional hold, retraction), whether it
takes a target, which joint aims it, and how soon it may repeat. The file's header documents every field.

- The server loads it in `server/body/motions.py`: names and aliases for tags, `prep` for cue timing, `cooldown` for
  repeats, and the brain's gesture list.
- `uv run python -m scripts.gen_csharp` writes the same table to
  `client-unity/Assets/Silverhand/Scripts/Protocol/Motions.g.cs` (`Motions.All`, as `MotionSpec`); `make test` fails
  if it's stale.
- On the headset, `BoneGestures` plays the `bone` motions and `HumanoidBody` the `clip` motions on the right-arm
  Gestures layer, whose states `make quest-animations` builds from the same table (mirrored where `mirror` is set).
  A point's hand is aimed along the line to its target by IK, and she looks where she points or waves.

To add a gesture: an entry in `motions.yaml` (a Mixamo clip in `client-unity/Imports/Mixamo` for a `clip` motion, or a
case in `BoneGestures.Apply` for a `bone` one), `make csharp`, `make quest-animations`.
