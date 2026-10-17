# Protocol

This is the spec for everything that crosses a boundary:
- **LLM output markup**, parsed by `server/brain/tags.py`.
- **Data-channel messages**, defined as pydantic models on the server with matching C# classes on the client.

Update this file whenever a message changes.

## LLM output markup

The brain's reply is streamed as plain speech with inline tags. The model learns the tags from `server/brain/standing_rules.md`. `server/brain/tags.py` splits the stream into **text** (spoken by MiniCPM-o) and **events** (for the body from M5; the voice doesn't take them yet, see PLAN.md M3).

| Kind | Syntax | Example | Event |
|---|---|---|---|
| Vocal sound | `[name]` | `[laugh]` | `Vocal(name)` |
| Tone | `<emotion=name>` at a clause start (`tone=` and `mood=` are accepted as aliases) | `<emotion=wry>` | `Emotion(name)`, which applies until the next one |
| Gesture | `<gesture=name>` | `<gesture=shrug>` | `Body("gesture", name)` |
| Look | `<look=target>` | `<look=user>`, `<look=couch_1>` | `Body("look", target)` |
| Move | `<move=action:target>` | `<move=walk_to:couch_1>` | `Body("move", "walk_to:couch_1")` |

**Vocabularies.** The standing rules list the preferred names. The parser accepts any lowercase `[a-z_]` name, so new emotions and gestures don't need a parser change; consumers map names they don't recognise to a default.

| Kind | Known names |
|---|---|
| Vocal | `laugh`, `chuckle`, `sigh`, `gasp` |
| Emotion | `neutral`, `wry`, `warm`, `amused`, `irritated`, `tired`, `excited`, `sad`, `curious` |
| Gesture | `shrug`, `nod`, `shake_head`, `wave`, `point` |
| Move actions | `walk_to`, `sit_on`, `lean_on`. Targets must be anchor ids from the context block. |

**Robustness rules** (the model will sometimes get the syntax wrong):

| Input | Handling |
|---|---|
| A tag split across stream chunks | Buffered until it completes. |
| An unknown bracket tag, e.g. `[smiles]` | Dropped and never spoken. The parser emits `Dropped(raw)` for logging. |
| Stage directions in asterisks, e.g. `*laughs*`, `*sighs softly*` | Mapped to `Vocal` when the first word is a known sound; otherwise dropped. |
| Markdown bold markers `**` | Stripped. |
| Closing tags such as `</emotion>`, and unknown `<key=value>` tags | Dropped. |
| `<` or `[` that can't start a tag (e.g. `x < 5`), or one with no closer within 48 characters | Kept as literal text. |
| Whitespace left where a tag was removed | Collapsed, so TTS never sees double spaces. |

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

Some fields are per-turn rather than persistent, and are sent only on the turn they apply to. For example, `hearing: their last words were hard to make out…` is added when MiniCPM-o's transcript confidence is under `senses.hearing.unclear_below`, so she can say "sorry, what?" (see `server/voice/hearing.py`, `UNCLEAR_MARKER`). Likewise, `their voice: sounds down, quieter than usual` is added when their tone of voice stood out against their own usual (`server/voice/tone.py`; at most two notes). Sounds they made are written inline in their message instead, the way a transcriber would: `(laughing) no way`, `(sighing)`, `(crying)`.

History keeps each message exactly as it was sent, context included. Each prompt therefore extends the previous one exactly, which is what lets the MLX prefix cache reuse work on sliding-window models like Gemma 4. Later fields are memories (M4), room anchors (M5), and what the camera sees (M6).

## Data channel (client ↔ server)
To be defined in M5, after the M4.5 transport spike.
