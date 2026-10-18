# Headset transport check (PLAN.md M4.5, M5 Phase 3)

**Result (2026-10-16): LiveKit passes on the Quest 3S.** The WebSocket fallback isn't needed.

Setup: Quest 3S on Horizon OS v207, Unity 6000.3.26f1, LiveKit Unity SDK 2.1.0 (OpenUPM), `livekit-server` 1.13.10
(`make livekit`) and Pipecat 1.11 `LiveKitTransport` (`make headset`) on the M5 Pro, on the same home Wi-Fi. The app
asks the bot for a session (`POST /start {"transport": "livekit"}`), joins the room, and plays her voice from a
placeholder orb (`client-unity/Assets/Silverhand/Scripts/`). Session: `data/sessions/20261016-234502*`, 16 turns.

| Check | Result |
|---|---|
| Audio both ways, spatialized | **Pass.** The user heard her from the orb's position, and the sound stayed there when they turned their head. MiniCPM heard them clearly, including sound cues ("(sighing)"). |
| Latency | Voice-to-voice median **2.86 s** (2.42–3.32 s, n=9) in the bot's log. Endpointing median 1.2 s. `make body-smoke` puts LiveKit's own share at ~0.15 s. The headset's playout delay isn't measured yet: the meter that times it read nothing in this session, and is instrumented for the next one. |
| Echo cancellation | **Pass.** 0 self-interruptions in 16 turns on the headset speakers, with LiveKit 2.1's processing on the Unity mic ("audio processing on" in the app log). |
| Data channel | **Pass.** Poses go up at 15 Hz (lossy). Intents, emotions and speaking_state come down and are acted on: the orb sat on the couch, walked to the door and the table, and nodded. 37 anchors arrived from Space Setup. |

## What it took

- **Controllers.** Meta's default "controllers only" made Horizon OS refuse to launch the app while the user had
  their hands free. It's now "controllers and hands" (`SceneBuilder.MetaFeatures`).
- **Plain http.** Meta's network security config forbids cleartext, and Unity's "allow http" setting doesn't add
  the manifest flag. Both are fixed (`enableNSCConfig = false`, `Editor/AllowLanHttp.cs`).
- **Git LFS.** The LiveKit SDK's git URL needs Git LFS for its native libraries; the OpenUPM package ships them.
- **Two Mac addresses.** The Mac is on both wired (.69) and Wi-Fi (.70). The bot and `make livekit` both use the
  default route's address now.

## What the session showed about her body (fixed the same day)

- She wrote `<move=walk_to:them>` twice ("come right in front of me"), which was dropped because only furniture
  was a valid target. `walk_to:user` is now a move: the headset picks a spot about a metre in front of the user.
- She once wrote a move as a gesture (`<gesture=sit_on:couch_1>`). It's now read as the move.
- She shrugged 12 times in 16 turns. The same gesture within 20 s is now dropped (`body.repeat_gesture_secs`), and
  the standing rules say a gesture is occasional.

## Paused mid-connect (2026-10-17)

LiveKit's native layer breaks for good if the app is paused while it connects ("FFI panic: … timed out waiting for
ReadyForRoomEventRequest … native SDK state is unrecoverable"). It happened when the app started connecting as the
headset woke, then Horizon OS put its own screens up for ~20 s. The room joined, but the microphone never
published, so she couldn't hear. `SilverhandConnection` now connects only after the app has had focus for 2 s,
and restarts the app if the panic happens anyway (at most once a minute).

## A silent microphone after the headset wakes (2026-10-17)

A second way the headset lost its voice: the room joined and the microphone track published, but LiveKit's capture
never started, so the bot received silence. The headset's audio log showed Unity open the mic, then LiveKit's own
recording never begin. When the app resumes, LiveKit gives the microphone 2 s to produce audio and then gives up
for good, and while the headset wakes, the system keeps the mic muted longer than that.
`SilverhandConnection.WatchMicrophone` now restarts the microphone whenever its capture position hasn't moved for
3 s, checked every frame. The first version checked once a second and fired falsely: the capture buffer loops once
a second and its position moves in blocks, so readings a second apart often matched exactly. It restarted a working
mic every few seconds and chopped up what the user said. Publishing the mic has a 10 s timeout, after which the app leaves the room and reconnects. Routine Unity logs
carry no stack traces any more, so the headset's log buffer holds about ten times as much.
