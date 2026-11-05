# Seating and reconnect validation — 2026-11-05

This work is isolated to `DiwakarVersion/meta-xr-simulator`. It is a candidate for Jackson to review on Quest,
not a merge to his main branch. Tests ran on macOS 27.2, Unity 6000.3.28f1 and Meta XR Simulator 207.1.

## Seated pose fitting

`SeatedPoseFitter` adjusts the animated pelvis to the reported cushion plus 0.08 m and uses the reported floor
for foot IK. It blends in/out over 0.25 s, caps pelvis adjustment at 0.25 m and marks unreachable targets rather
than stretching the legs. The navigation root remains controlled by the existing movement code. Standing can
now recover from an interrupted sit-down before the reported posture has reached `sitting`.

| Check | Result |
|---|---:|
| LivingRoom native seat baseline | 5/5 |
| Temporary seat poses: 0.35 / 0.45 / 0.55 m, yaw 0 / 90 / 180 degrees, recovery and invalid target | 22/22 |
| GameRoom native lower seat baseline | 5/5 |

The sweep temporarily replaces runtime seat poses on a clear floor patch and restores them afterward. It does
not move a physical cushion mesh. At completed sits, measured pelvis, sole-height estimates and foot IK target
errors were all below 1 mm, with no reach/height limit hit. These are skeleton/IK checks, not proof that the
rendered shoe mesh touches the floor or that the thighs clear a real cushion. Quest visual review is required.
The horizontal feet offset remains 0.30 m; approach distance remains 0.55 m. No prefab, imported clip, saved scene
or NavMesh settings were changed by this work.

Run `make sim-seat-sweep` with the documented Unity/simulator paths and a furnished room loaded. Close the Editor
before starting that command. The tuning window also exposes fit enablement and pelvis clearance for comparison.

## Voice while the real Unity avatar moves

`scripts.simulator_voice_probe` joins the actual Unity room and publishes synthetic Apple Samantha speech. Unity
must be launched with `SILVERHAND_EDITOR_NO_MIC=1`; this switch applies only in the Editor. The test refuses a
Unity participant that publishes microphone tracks. Movement intents are explicitly supplied by the controller;
only terminal acknowledgements from the native Unity participant count, never fake-headset acknowledgements.

Walk, sit and stand all completed with received voice overlapping movement (69, 399 and 162 voiced frames).
Observed action times were 1.013 s, 6.832 s and 2.268 s. Response starts were 3551 / 1475 / 1398 ms. The
interruption signal arrived about 421 ms after the first non-silent synthetic input sample. These are observer
network times, not physical speaker latency. All five transport/movement checks passed; they do not test the
AI's choice of movement. The capture had no received-frame scheduling gap over 50 ms, which does not rule out
silence inserted by the sender during generation. A later prompt also cut off a long reply; not every spoken
response completed naturally.

**Open lip-timing regression:** replaying this capture through Unity's real onset/track code scored approximately
10% within 60 ms, 39% outside that window and 51% loudness fallback over 22 s of voice. The earlier uninterrupted
capture scored 83 / 2 / 15%. Short interrupted tracks can match the phoneme reference ambiguously (one short
track matched much later speech), so 10% is not a precise live visual score. Longer tracks also showed drift;
the result cannot be dismissed as only a scoring problem. Track IDs remain monotonic across interruption, and
replay audio-clock drift was below 6 ms, ruling out those two simple explanations. No lip lead or voice-buffer
default was changed to hide this failure. Next work: instrument generated audio offsets against playback and
separate generation stalls from phoneme-reference ambiguity, then repeat the same interruption capture.

## Memory reconnects and corrections

`scripts.memory_voice_probe` runs six fresh LiveKit sessions on a unique synthetic profile: learn hiking, recall,
correct to dislike hiking, recall again, forget hiking, then ask again. It uses the real configured model and
transcriber, flushes background writes and verifies the normal user's profile is unchanged.

The first run passed all eight storage/retrieval/isolation checks but the model still answered a correction
recall as if hiking were liked. The implementation now recognizes spoken correction prefixes such as
“Actually,” omits previous assistant answers from recalled episode context, and states that current corrections
override old conversations/questions. A fresh repeat answered the corrected recall: “No, you don't enjoy it.”
This remains a small natural-language trial, not a general guarantee of faithful recall. The model still invents
occasional shared-history details during other replies, which needs further prompt/model evaluation.

Forgetting now deletes every matching record, including superseded sources and old recall episodes, instead of
only the first 20 search matches. Deletion stays profile scoped. New regressions cover 45 matching episodes,
other-profile preservation, old location answers, assistant assumptions and spoken correction forms.
Diagnostic session logs remain separate from the memory database, as documented in `memory.md`.

Full Python regression suite: **177 passed**, two dependency deprecation warnings. Unity compiled and executed
the seating sweeps and live movement test. No Quest hardware validation has been performed.

## Repeat the automated probes

With local LiveKit/bot running and Unity joined without publishing its microphone:

```bash
uv run python -m scripts.simulator_voice_probe --output data/simulator-voice-probe
```

Stop Play and close Unity before batch replay. Use absolute project/capture/log paths:

```bash
SILVERHAND_MOUTH_CAPTURE_DIR="$PWD/data/simulator-voice-probe" "$UNITY" \
  -batchmode -nographics -quit -projectPath "$PWD/client-unity" \
  -executeMethod Silverhand.Editor.MouthTiming.Run -logFile "$PWD/data/mouth-replay.log"
uv run python -m scripts.mouth_timing --capture-dir data/simulator-voice-probe
```

For memory, leave local LiveKit running; the probe owns its separate loopback bot on port 7862 and stops it:

```bash
uv run python -m scripts.memory_voice_probe --output data/memory-voice-probe
```

The probes write synthetic audio and diagnostic logs under ignored `data/`. Inspect spoken responses as well as
JSON storage checks. Do not run both model probes concurrently when comparing performance.
