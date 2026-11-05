# Simulator motor tuning

For measured speech-buffer trials, LiveKit checks and the user microphone test, see [voice simulator testing](voice-simulator-testing.md).

Work on `DiwakarVersion/meta-xr-simulator`. These experiments are separate from the Quest baseline on `main`.
Do not treat a simulator preference as a validated headset value.

## Run a repeatable baseline

Use the existing scene with a furnished synthetic room and no AI server connection. In Unity choose
**Silverhand > Simulator Tuning > Start Scene and Baseline**. With the Editor closed, `make sim-baseline` does
the same thing. Supply `UNITY` and `ANDROID_SDK_ROOT` as described in `simulator-setup.md` for custom installations.

The runner waits for room anchors and a NavMesh, then requests:

1. Stand.
2. Walk to a nearby reachable point on a complete path.
3. Sit on a detected seat.
4. Stand again.
5. Attempt to sit on an unknown anchor; rejection is the expected result.

Requests enter the existing message subscribers, and the runner observes the body's outgoing intent statuses.
This exercises the actual motor and animation controller. It does not exercise network transport, speech, the
model's choice of actions, or lip-sync. Local injection is excluded from player builds and refuses to run while
the client is connected to a server.

For sitting and standing from a seat, a successful status must also correspond to the expected settled base
animation state. A result can therefore fail even when the client reports `arrived`: that distinction catches
premature completion and overlapping transitions.

Reports are JSON files in `data/simulator-tuning/`, deliberately ignored by Git. They include exact trial values,
action durations, root and hip positions, animation state/clip diagnostics, pass/fail results and your notes.
Each action now captures its own parameter values at request time, so changing a slider before exporting cannot
relabel earlier actions. Foot/toe bone positions and the nearest reported seat pose are included for successful
seating diagnostics. These are joint measurements, not measured sole or cushion contact. The top-level `values`
field still describes the values present at export time.
Reports also include floor-anchor planes, the root's signed distance from each plane, and navigation agent/build
settings. Use floor-relative distances when comparing rooms; world Y values alone can be misleading.
Each action has a 40-second deadline; startup has a 90-second deadline. These deadlines detect failed runs and
are not recommended behavior timings.

## Compare values without changing the shared defaults

Open **Silverhand > Simulator Tuning > Open Panel** during Play Mode. Adjust one value at a time, repeat an
action or the baseline, write visual observations, then export. Live fields modify the scene instance during
Play Mode. Stopping Play Mode restores the scene's saved values; do not save trial values into the scene or prefab
until a result has been reviewed. The panel disables value editing while an action is running.

Begin with these existing values, rather than assuming they need changing:

| Parameter | Current scene value | What to inspect |
|---|---:|---|
| `seatedFeetForward` | 0.30 m | Hips over the cushion, feet in front of the seat, no floating or clipping |
| `seatApproach` | 0.55 m | Reachable approach, room to turn, smooth move into the seat |
| `walkClipSpeed` | about 1.436 m/s | Foot sliding while the NavMesh moves her; depends on avatar scale |
| `faceUserBeyondDegrees` | 55° | Body turns without chasing every small head movement |
| `quietArms` | 0.90 | Relaxed listening pose without frozen arms |
| `talkingArms` | 0.80 | Rest between speech gestures |
| `gesturingArms` | 0.35 | Gesture size and readability |
| `relaxedFingers` | 0.75 | No splayed or overextended resting fingers |
| `talkHangover` | 1.20 s | Transition to listening after real voice playback |

Speech-driven arm settings and `talkHangover` need live voice before they can be judged. The panel's wave and
interruption buttons only check the explicit gesture path. They are not a voice interruption latency test.

A useful first seating comparison is 0.25 / 0.30 / 0.35 m for feet-forward, with approach fixed at 0.55 m. This is
a proposed experiment, not a recommendation to ship any of those values. Keep the room, seat, avatar, camera
position and animation controller constant. Inspect the seated pose after it settles, and compare at least one
other seat height before deciding whether an offset is general enough to retain.

## First measured offset comparison (2026-11-05)

On Unity 6000.3.28f1 / OpenXR 1.19.0 / Meta Simulator 207.1, with JPG passthrough and macOS 27.2,
the LivingRoom `couch_1` seat surface was reported at world Y = 0.4647 m. Approach stayed at 0.55 m.

| Feet-forward | Motor checks | Hip joint forward of seat pose | Left/right toe bone world Y |
|---|---|---|---|
| 0.25 m | 5/5 | 0.158 m | 0.142 / 0.144 m |
| 0.30 m (existing) | 5/5 | 0.208 m | 0.142 / 0.144 m |
| 0.35 m | 5/5 | 0.258 m | 0.142 / 0.144 m |

All three reached the expected animation states. Forward placement changed as expected, while vertical foot
positions stayed effectively identical. Visual inspection at 0.25 and 0.35 m still showed apparent foot clearance
above the floor. Changing this forward offset cannot resolve a vertical pose issue. Do not lower the whole body
without checking cushion contact; seat-height-aware leg posing needs a separate investigation.

Keep 0.30 m as the shared default for now. 0.25 m is a candidate for deeper cushion placement to inspect on other
seats and on Quest, not a validated replacement. Only one seat height was tested. Approach and initial position
also affect total sitting time, so the 5.64 s first run and 4.33 s later runs are not evidence of an offset speedup.

## How to interpret the checks

### Follow-up in GameRoom and floor-relative measurements

The 0.25 / 0.30 / 0.35 m sweep also passed 15/15 motor checks in GameRoom. A fresh LivingRoom baseline with the
same floor diagnostics passed 5/5 after restoring the original environment. At the existing 0.30 m offset:

| Measurement | LivingRoom | GameRoom |
|---|---:|---:|
| Reported floor world Y | 0.0000 m | 0.0835 m |
| Seat pose above floor | 0.4647 m | 0.4099 m |
| Root above floor plane | 0.0367 m | 0.0367 m |
| Seated left/right toe joint above floor | 0.1418 / 0.1443 m | 0.1419 / 0.1444 m |
| Hip joint above seat pose (world vertical) | 0.0784 m | 0.1332 m |

GameRoom's seat is about 5.5 cm lower relative to its floor, while the seated joint heights above the floor stay
effectively fixed. Changing the forward offset there again left toe height essentially unchanged. The agent's
base offset was 0 and reported build voxel size was 0.1667 m with voxel override disabled; these settings are
diagnostic observations, not tested replacement values or proof of a navigation bug.

`HumanoidBody.SitDown` sets the root's X/Z from the seat but retains the approach's Y. The current animation thus
does not fit its vertical position to different seat heights. Investigate seat-height-aware pelvis/leg posing
before recommending a universal forward offset or lowering the whole avatar. These joint distances cannot
establish exact sole or cushion contact. No placement, navigation or animation defaults changed in this follow-up.

### Limits

A pass establishes that a requested action completed and (for posture transitions) reached its animation state.
It cannot establish naturalness, cushion contact or foot clearance by itself. Root/hip positions are diagnostic
measurements, not an anatomical contact test. Review simulator visuals, then re-test selected values on Jackson's
Quest before proposing a merge.

## Measured animation timing issue (2026-11-05)

The first status-only run passed all five requests, but adding pose-state checks exposed two false completions.
The stand-to-sit clip is about 2.23 s and the sit-to-stand clip about 2.27 s. The motor previously reported success
after root slides of 1.2 s and 1.3 s, respectively, before the relevant base animation settled.

The motor now retains its busy state until `Sitting` or `Locomotion` is reached without an active transition.
An eight-second safety deadline reports an animation failure if that state never arrives. This deadline is not
an animation speed setting. With the same room and placement values, the pose-aware five-action baseline changed
from 3 passes / 2 failures to 5 passes / 0 failures. The walk still took about 0.99 s; sit completion changed from
about 4.25 to 5.64 s including approach, and standing from the seat from about 1.29 to 2.26 s. Those longer completion
times reflect the actual animation finishing rather than a deliberately slower clip.

**Stop Play Mode before editing C# scripts.** During development on this Mac, a script assembly reload while XR
was active caused a native crash in Meta's `OVRPlugin.dylib` OpenXR event handler. A fresh Editor run works. This
is an observed limitation of the current simulator/SDK setup; do not treat successful motor checks as a
crash-free-session result. Crash dump files are excluded from Git.

## Seated fitting and recovery follow-up

The runtime fitter now adapts pelvis/feet to a reported seat and floor, with blended release when standing.
`make sim-seat-sweep` runs nine height/yaw combinations plus invalid-target and interrupted-sit recovery checks;
all 22 passed. LivingRoom and GameRoom each passed their separate native-seat baselines (5/5).
See [measurements, limits and the Quest checklist](seated-fit-and-session-validation.md) before adopting the
0.08 m hip clearance / 0.25 s blend / 0.25 m adjustment cap on another avatar or physical seat.
