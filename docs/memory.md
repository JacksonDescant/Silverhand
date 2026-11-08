# Persistent local memory

This branch adds the first working persistent-memory layer. It is enabled in `server/config.yaml` and uses
`data/companion.db`, which is ignored by Git. No cloud calls, additional model weights, GPU allocation or Docker
are introduced. The implementation uses the SQLite/FTS fallback allowed in PLAN M4 rather than Mem0/Qdrant.

## What it remembers

After a completed voice turn, the brain queues a local background write of what the user said and what the
companion actually spoke (including whether it was interrupted). The store keeps two kinds of memory:

- **Facts:** conservative extraction from explicit statements such as “My name is Alex,” “I live in Austin,”
  “I moved to Denver,” “I work as a designer,” “I like coffee,” and “My cat's name is Nova.” “Remember that …” can
  save an explicit note. Assistant guesses never become profile facts.
- **Episodes:** searchable user statements and the companion's replies, for details that do not fit those fact
  patterns. Only the user's words are indexed; the AI's invented claims cannot make an episode match a query.

Facts survive restarts. A supported correction updates the current fact rather than leaving two competing
values. The old source episode is retained for inspection but excluded from recall. Hypothetical statements,
questions and “used to” statements are not promoted to current profile facts.

Before each reply, the current user transcript selects up to six relevant facts/episodes. They enter the dynamic
context as dated notes; the stable persona remains unchanged. A greeting can retrieve the user's name, and an
explicit “What do you remember about me?” can retrieve recent facts. Unrelated questions do not receive a dump
of personal information. Context is bounded to 3,000 characters. Recalled notes are escaped and marked as data,
not instructions; the current conversation takes priority over an old claim.

## Controls

Run from the repository root:

```bash
uv run python -m server.memory.cli list
uv run python -m server.memory.cli list episodes
uv run python -m server.memory.cli search "where do I live"
uv run python -m server.memory.cli show facts 1
uv run python -m server.memory.cli delete facts 1
uv run python -m server.memory.cli export > data/memory-export.json
uv run python -m server.memory.cli wipe --yes
```

`--db PATH` and `--user PROFILE` go before the subcommand if you need an explicit database/profile. Normal voice
sessions use `memory.user_id`, default `local-user`. This is a single-person profile, not speaker recognition.
Change the id before letting another person use a separate memory history, or disable collection with
`memory.enabled: false`.

In conversation, “Forget my name,” “Forget where I live,” “Forget about coffee,” and “Forget everything” remove
matching persistent memories. Fact deletion also removes its source turns, including sources of older corrected
versions, so forgotten information cannot reappear through episodic retrieval. If several facts came from the
same source turn, deleting that turn removes those facts too. Voice deletion also clears the current model
history so earlier recalled blocks do not retain the deleted information. After CLI deletion, start a new
conversation to discard the already-loaded context.

These controls operate on the memory database. The project's existing diagnostic transcripts in `data/sessions/`
are separate files and remain until you remove them; old logs are not automatically imported back into memory.

## Latency and failure behavior

Retrieval is local and has a 60 ms deadline. A timeout or database error supplies an explicit “memory unavailable”
context and lets the conversation continue. Learning runs in a background CPU thread; session shutdown flushes
pending writes. Explicit deletion waits for completion instead of falsely claiming that a timed-out deletion
succeeded. Each turn logs `memory_search` timing with the existing session/metrics machinery.

`uv run python -m scripts.memory_smoke` runs 50 synthetic cross-session cases (recall, correction, forgetting),
then measures 100 searches over 5,000 synthetic records in a temporary database. It does not read personal data or
load models. Use `--output data/memory-smoke.json` to retain its summary.

On Diwakar's Mac, the first synthetic run passed 150/150 checks. Retrieval over 5,000 records measured 2.84 ms
median, 3.28 ms p90, 3.84 ms maximum. These are storage/search measurements, not live voice-to-voice latency.

## Limits and remaining M4 work

Retrieval currently uses keywords, a small set of query expansions, and recency. It is not vector/semantic
retrieval; distant paraphrases may miss a memory. Fact extraction uses explicit patterns, not an LLM, so broad
experiences remain episodes and unsupported corrections may need manual review/deletion. For example, “I moved
to Denver” updates residence; an indirect story about a move is not guaranteed to update it automatically.

The diary, rolling relationship summary, self-notes, embedding search and model-assisted consolidation from PLAN
M4 remain future work. This implementation does not rewrite the personality or infer a relationship identity.

Tests cover disk persistence, cross-session context delivery with a fake voice model, corrections, relevance,
profile isolation, assistant hallucinations, source-linked deletion, queued-write deletion, timeouts and CLI
controls. Live Qwen/MiniCPM conversations and multi-day naturalness are still to be evaluated after model setup.

### Validation status on 2026-11-05

The full 162-test suite passed earlier in this development session. A later complete repeat aborted inside the
existing native MLX cache/vocoder tests while creating Metal events, including when run in isolation after XR
was closed. The latest bounded regression run passed **152 tests**, including all new memory and voice-brain
integration tests, with `tests/test_omni.py` and `tests/test_token2wav.py` excluded for that native failure. The
standalone memory suite passed 26 tests. This is an unresolved environment/runtime limit, not a claim of complete
live model validation. The memory layer itself does not allocate Metal resources.

### Reconnect follow-up — 2026-11-05

After the macOS update, the full suite runs successfully with native Metal access: **177 tests passed**.
Six fresh real LiveKit sessions verified learn/recall/correct/forget on an isolated synthetic profile. A repeated
trial correctly recalled the negative preference after correction; some replies still invented shared-history
details. Recall context now omits historical assistant answers and gives current corrections priority.
Spoken “Actually” / “Correction” prefixes are recognized by the conservative fact parser. Topic forgetting now
covers all matches rather than one 20-record page, including superseded sources and matching recall episodes.
See [the detailed evidence and open issues](seated-fit-and-session-validation.md).

### Factual-reply refinement — 2026-11-08

Corrections now mask the stale saved value before the acknowledgement is generated, without persisting the new
statement early or presenting a first-time detail as shared history. Historical questions are labeled separately.
Qwen uses the configurable `memory.factual_temperature` (0.2) for fact updates/retrieval and completed deletion;
ordinary conversation retains `omni.temperature` (0.7), with no shared-model default mutation. Prompt guidance
now distinguishes unknown information from a negative fact and requires truthful deletion confirmation.
These changes reduce some observed failures; they do not guarantee hallucination-free conversation. See
[the controlled tests, voice results and remaining limits](refinement-2026-11-08.md).

Factual voice turns also retain the recognized transcript beside the audio. Deletion acknowledgements use known
success/failure text based on the completed store operation, voiced through the usual speech path, rather than
letting the model verbally refuse a deletion that already happened. The isolated six-reconnect repeat passed
all eight checks; a focused reply recording was independently transcribed as “Okay, I've cleared those saved
memories.” Free-form replies still sometimes invent prior details and need further work.
