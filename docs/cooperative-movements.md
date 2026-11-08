# Cooperative movement candidate

This work stays on `DiwakarVersion/meta-xr-simulator`. Rebuild both the server and Unity client together; the Hello capability `action_sequences_v1` gates ordered plans.

## Try these requests

- “Raise your right arm, then stretch both arms in the air.”
- “Put your arms out to the sides, then lower your arms.”
- “Do a squat, then hop twice, then dance slowly.”
- “Walk to the TV, then look at the floor.”
- “Do a split.”
- “Stop moving.”

The eleven procedural routines are squat, side split, slow dance, small hop, left/right arm raise, both arms overhead, overhead stretch, arms out, arms forward, and lower arms. These are initial IK routines, not authored performance animations. The navigation root stays fixed during exercise. A split aborts if the avatar cannot reach its foot targets cleanly.

Explicit named movement requests use a bounded grammar and deterministic spoken acknowledgements. Unknown instructions explain what is missing; ambiguous room objects ask for clarification. Unsupported steps reject the entire proposed sequence before it starts. A pillow is not silently replaced by a couch. Ordinary conversation still uses the language model. This does not implement arbitrary exercise descriptions or simultaneous choreography.

## Execution and space checks

Plans contain at most twelve steps, at most five repeats per named movement, and an estimated maximum of ninety seconds. Individual holds support up to twenty seconds (shorter than a routine's minimum duration uses that minimum). Each step waits for the client's completion acknowledgement. A failed step stops the remaining plan. Speech interruption, stop, replacement requests, disconnect and client shutdown cancel the plan. Autonomous director movement is suppressed while a plan is pending.

The client checks navigable floor samples and rays, scanned furniture bounds, and ceiling height before each exercise. Different routines require different envelopes; raising an arm can fit where dancing or a split cannot. A failed movement includes the actual reason in the next conversation context. The initial “I'll do that” acknowledges a request, not its successful completion.

These conservative checks cover loaded static room geometry. They do not guarantee avoidance of unscanned or moving objects. Quest room scans, avatar scale, visual animation quality and real headset performance still need Jackson's verification.

## Conversation compaction

With memory enabled, the active prompt compacts after six committed turns, 5,000 history characters, or three minutes (when enough turns exist). It keeps three recent turns and up to 1,800 characters of quoted earlier user remarks. Room, time and memory context are resent after compaction. Settings live in `server/config.yaml` under `conversation`.

Compaction waits for durable local memory writes. A write failure disables eviction for that session rather than silently losing the source. Complete archived turns are retained in SQLite; the old 12,000-character source truncation is removed. Existing fact correction, profile isolation, keyword retrieval, and explicit forgetting remain in effect. Recall is bounded and relevance based: preserving the archive does not guarantee perfect recall of every detail. Extractive reminders are quoted data, not new instructions or invented summaries.

## Verification

`python -m pytest -q` covers ordered parsing, unsupported/ambiguous requests, transport acknowledgement, capability gating, completion state, compaction, archive failures, old-detail retrieval and forgetting.

`Silverhand.Editor.ExerciseValidation.Run` runs eleven pose checks with the real avatar and controller on a diagnostic flat stage and writes images/metrics. It explicitly bypasses room clearance; it is not a room-safety test.

`Silverhand.Editor.ExerciseRoomValidation.Run` runs the actual Main-scene controller with MRUK geometry. Load a furnished simulator environment first, run in the normal Editor, and set `SILVERHAND_EDITOR_NO_MIC=1` for a microphone-free run. It validates ordered completion, interruption recovery and whole-plan preflight rejection. `SILVERHAND_EXERCISE_REPORT_DIR` selects the local report directory. No brain/server is required for this native test.

### Local results — 2026-11-08

- Python suite: **215 passed**, two upstream deprecation warnings.
- Real-avatar flat-stage test: **11/11 routines passed and recovered to neutral**. Split target error about 2.1 cm, squat hip drop 24 cm, hop lift 14 cm. This is pose evidence, not a user-rated animation result.
- Main-scene Meta simulator run: **7/7 checks passed**, including right-arm raise → hop → arms overhead, whole-plan interruption, navigation recovery and invalid-plan rejection. No AI or microphone was involved in that native test.
- The room correctly rejected slow dance at the narrower spot used for the first arm test, with “need a clearer floor area for slow dance.” Clearance limits differ by routine.
- External SDK selection was saved through the normal Editor and a separate launch without `ANDROID_SDK_ROOT` completed without the Android SDK dialog. The existing XR configuration was retained.

Remaining: live voice acceptance of these new routines, more polished dance/squat transitions, additional layouts, and Quest validation. Earlier measured lip synchronization and long-reply latency issues remain separate open work.
