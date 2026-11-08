# Lip timing and factual memory refinement — 2026-11-08

Candidate work remains isolated to `DiwakarVersion/meta-xr-simulator`. No PR or merge to main is part of this work.

## Changes

- Mouth recognition checks again after 0.6 seconds of newly generated audio instead of doubling its intervals.
  The decoder's audio chunks can still make actual intervals longer. Recognition retains two seconds of left
  context instead of repeatedly processing the entire reply. Pending mouth work is discarded on interruption;
  an already-running CPU call may finish in its thread, but its cancelled result cannot become a new section.
- The Unity mouth scheduler now remembers the speaking-start boundary. If its first section arrives after that
  section's audio played, it preserves the real first onset and section end, allowing later sections to retain
  their clock. It clears the previous reply on a new speaking start. Replay runs assert late-start recovery,
  interruption reset and monotonic track IDs using the actual C# implementation.
- Memory retrieval masks a fact being corrected before generating the acknowledgement. The fact is persisted
  after the turn as before. New details are not echoed as saved history; historical questions are explicitly
  distinguished from assertions, and previous assistant answers remain outside recall context.
- Qwen uses temperature **0.2** for turns with explicit fact updates, retrieved facts, or completed memory deletion.
  Ordinary conversation retains **0.7**. This is a per-call override, so one session cannot mutate another
  session's model default. This does not retrain model weights or alter the talker's voice sampling.
- Factual voice turns retain the recognized transcript alongside audio to ground exact details; ordinary chat
  still uses audio without repeating its transcript. Memory deletion acknowledgements come from the actual
  control result, with fixed success/failure text voiced by the normal Qwen talker. The generative model cannot
  verbally refuse a deletion that has already succeeded. Standing rules also address invented shared events and
  unknown versus negative answers. The user-owned persona file is unchanged.

## Controlled mouth-scheduler test

Both fixtures use the identical SHA-256 source waveform: a 47.68-second generated synthetic reply from the local
model. Timing is modeled: generation takes 0.9 seconds per audio second, audio buffering is 0.2 seconds, and
recognition/data delay is fixed at 50 ms. Actual recognition produces the sections, and Unity's real
`OnsetDetector`/`MouthTracks` replays them. Direct source-waveform matching avoids the old phoneme scorer's
ambiguous short-track matches. Weak or repeated matches remain unverified.

| Cadence, with the corrected Unity scheduler | In time (<60 ms) | Out of time | Loudness fallback | Unverified |
|---|---:|---:|---:|---:|
| Previous doubling intervals | 21.9% | 0.0% | 77.9% | 0.2% |
| Bounded intervals and recognition context | 86.1% | 0.0% | 13.4% | 0.5% |

The scored voiced duration was 33.51 seconds. This demonstrates scheduler behavior under stated assumptions;
**it is not a measured Quest or live simulator performance improvement**. Source-clock alignment also does not
establish the recogniser's viseme accuracy or the quality of the rendered face.

## Live captures and limits

A loopback legacy-cadence capture with Unity closed received interruption and follow-up audio. Direct matching
scored 91.2% in time, 0.4% out of time, 5.0% fallback and 3.3% unverified across 37.79 voiced seconds. The first
bounded-cadence run received interruption/follow-up too, but the model answered the long-story request with
“Okay.” Its 3.86 voiced seconds are not a valid long-reply comparison; its 30.9% in-time / 18.0% out-of-time /
43.2% fallback / 7.9% unverified result is retained rather than treated as an improvement. The probe now requires
at least eight voiced seconds in the follow-up and an actual speaking-stop event before accepting that trial.
Inputs were local Apple Samantha speech, with matching input PCM hashes between those runs. Replies were
independent, unseeded generations, and there was no Unity rendering load.

Replaying the **original failing simulator-load capture** with the revised client alone still scores roughly
10% in time, 39% out of time and 51% fallback under the old phoneme scorer. The client fix cannot change the
late messages already recorded from the old server. Fresh capture with both the new server and real XR load
is still required. Short utterances arriving before recognition remain a weakness; no global lip-lead change
or voice-buffer promotion was made.

## Memory evaluation

Eight synthetic cases, two seeds each, compare new-detail acknowledgement, positive/negative recall, a current
correction, false shared trips, historical questions, corrected residence and missing favorite-trail details.
The real Qwen thinker's written replies were retained for review; text evaluation is not a voice benchmark.

At 0.7, prompt/context changes improved correction acknowledgement but did not consistently prevent invented
prior details or explanations. A 0.2 trial gave direct positive/negative/residence answers and did not invent
specific favorite trails in these samples. However, lowering temperature globally also made unknown visits
sound confidently negative. Consequently ordinary and question-only/empty-evidence turns retain 0.7; 0.2 is
applied only when updating/retrieving facts or confirming deletion. Explicit missing-evidence guidance was
added. This is a small evaluation and **does not establish that hallucinations are eliminated**.

A spoken reconnect trial exposed a separate verbal failure: deletion succeeded in SQLite while the model
claimed it had kept the memory. Prompt guidance alone did not fix this. The final implementation uses result-driven success/failure text.
Do not treat storage checks as proof that every spoken answer is correct.

## Reproduce

Use the configured Python environment and local model weights. Raw speech/captures are synthetic and live under
ignored `data/refinement-2026-11-08/`; the user's normal memory profile is not used by these probes.

```bash
uv run python -m scripts.memory_recall_eval --baseline-ref 327bfc1 --output data/memory-eval.json
uv run python -m scripts.memory_recall_eval --temperature 0.2 --output data/memory-temp02.json
uv run python -m scripts.memory_voice_probe --output data/memory-spoken-new
# Local LiveKit must be running for the spoken probes; they own and stop their separate test bot.
uv run python -m scripts.voice_lip_probe --output data/lips-new
uv run python -m scripts.voice_lip_probe --legacy-lips --output data/lips-old
```

To generate a deterministic schedule fixture, use a synthetic mono 24 kHz int16 source PCM:

```bash
uv run python -m scripts.lip_schedule_replay --source SOURCE.pcm --output data/stress-new
uv run python -m scripts.lip_schedule_replay --source SOURCE.pcm --output data/stress-old --legacy
```

Close Unity before replay. Supply the absolute Unity executable, project and capture paths as documented in
`seated-fit-and-session-validation.md`. After running `Silverhand.Editor.MouthTiming.Run`:

```bash
uv run python -m scripts.source_lip_timing data/stress-new
```

Run the spoken memory probe serially, without other session-producing tests, so the diagnostic file accounting
is unambiguous. Inspect the actual replies as well as storage/retrieval checks. No microphone is recorded by
these synthetic probes.

## Final validation

- Full Python regression suite: **186 passed**, with two dependency deprecation warnings. A targeted repeat
  also verified factual-audio transcript retention and ordinary-chat behavior.
- Unity compiled and executed the late-first-section and interrupted-reply assertions, plus both fixed-waveform
  stress replays. No native XR Play Mode or Quest test was performed in this round.
- The final isolated six-session voice run passed all eight storage/retrieval/isolation checks. Corrected recall
  said “You said you dislike hiking”; deletion said “Okay, I've cleared those saved memories.” The next session
  had no deleted context and said it did not remember the preference. The normal user's profile was unchanged.
- Earlier spoken trials still invented previous posts/trail details even with the lower temperature. Retaining
  the transcript did not fully eliminate an invented prior mention on first learning. This remains an open
  model-grounding problem; the mechanical correction/deletion behavior is stronger than free-form recall.

Next: capture a long interrupted reply with the revised server and client under actual simulator rendering,
verify face motion visually, and ask Jackson to repeat on Quest. Broader factual/unknown-question voice cases
are needed before calling memory response accuracy complete.

A focused deletion-only repeat also passed removal, audio-reply and profile-isolation checks. Independent
Parakeet transcription of the captured reply audio read: “Okay, I've cleared those saved memories.” This checks
the generated speech rather than relying solely on the assistant's written transcript. Repeat it with
`python -m scripts.memory_voice_probe --deletion-only --output data/deletion-audio-new`.
