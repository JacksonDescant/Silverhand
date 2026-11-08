# Live room-command failures and corrections — 2026-11-08

A microphone session under actual XR Simulator rendering exposed valid targets being rejected because Qwen
emitted `target:screen_1` and `target=window_frame_1` inside its tags. Exact TV/window anchors were present.
Target resolution now strips only that explicit wrapper and still requires a real known anchor. Synonyms map
TV/television/display to screen and sofa to couch. The floor is exposed for explicit gaze commands. Unlabelled
objects stay unidentified, and non-seat unknown anchors are rejected for sitting; reported seats and supported
chair/bed/couch labels remain valid.

All 194 Python tests passed, including the exact live tag forms and continued unknown-target rejection. A
real-model text-only evaluation on the same synthetic room generated valid TV/floor/window intents in 6/6 cases
(two seeds). It is not a physical movement or microphone comprehension score. Pillow requests still substituted
couch actions in both evaluated replies, and color questions still produced guesses: those remain failures.
The map supplies labels, not camera images or reliable identities for pillows, rugs and drapes. Spatial relations
such as “beside the window near the drapes” need explicit grounding/disambiguation and navigable target points.
The current gaze implementation also limits head reach, so a behind-the-body target may need a torso turn.

A separate fresh native-Unity voice/movement probe passed all five integration checks: walk/sit/stand completed
with voice overlap, interruption signal arrived, and mouth messages arrived. Response starts were
1268 / 1261 / 1343 ms; interruption signal was about 458 ms. The observed signal is not physical audio-stop latency.
The fresh rendering-load lip replay against source waveforms scored 7.7% in time, 73.9% out of time, 16.3%
loudness fallback and 2.2% unverified over 20.68 voiced seconds. Lip timing remains unresolved under actual load.

The human conversation had 15 user turn records, 12 timed replies: median 2664 ms, p90 3912 ms, maximum 5278 ms.
Prompt tokens grew 3219 -> 7316 while cached tokens stayed 2723; prefill grew 599 -> 2626 ms. This identifies
uncached history growth as a contributor. Bound/cache active history while preserving current room state,
corrections and durable memory, then repeat a paired dialogue and the longer stability test.

Reproduce the text-only command check using a synthetic capture containing Unity's room/body messages:

```bash
uv run python -m scripts.room_command_eval --capture data/SYNTHETIC/capture.json --output data/room-command-eval.json
```

Review unknown-object and appearance replies manually. A valid intent only proves target generation and
validation; it does not establish that the physical motion succeeded. No personal transcript is committed.
