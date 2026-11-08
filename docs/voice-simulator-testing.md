# Voice and simulator trials — 2026-11-05

Tests used the configured local Qwen3-Omni 4-bit model, Parakeet and the exported phoneme recogniser on an
M5 Pro / macOS 27.2. LiveKit 1.13.11 was built from its official release tag with Go 1.27.3 and bound to loopback.
Unity used the JPG simulator configuration described in [simulator-setup.md](simulator-setup.md).

## Measured voice trials

Both five-turn runs used the same locally generated Apple Samantha input clips, not human recordings. Replies
were generated independently, so wording, duration, model/cache state and run order were not controlled.

| Qwen initial frames (`code_first`) | Replies | Median response | Slowest response | Audio gaps over 50 ms | Largest gap |
|---|---|---|---|---|---|
| 6 (existing default) | 5/5 | 1.135 s | 7.653 s | 10 | 334 ms |
| 10 (trial) | 5/5 | 0.899 s | 2.361 s | 0 | none recorded |

The round-trip transcription comparison was about 3.2% word error in both runs. That metric includes the
transcriber's own errors and is not a human speech-quality score. Peak MLX memory was about 23.3 GB.

The initial `code_first=10` result was promising, but follow-up testing below did not establish it as a clear
replacement. The original 6-frame run also had Unity rendering, whereas the original 10-frame run had Unity
closed. That load difference is a confound, alongside different generated replies and startup/cache state.

## Follow-up: 12-frame candidate and consistent rendering conditions

Thirty further synthetic turns tested 6, 10 and 12 frames in two conditions. All 30 received audio replies.
Input WAV SHA-256 hashes matched across all six runs. Each trial used a new synthetic memory profile.

| Condition | Initial frames | Median response | Slowest response | Gaps >50 ms | Largest gap |
|---|---:|---:|---:|---:|---:|
| Unity closed | 6 | 707 ms | 2387 ms | 0 | — |
| Unity closed | 10 | 825 ms | 2424 ms | 0 | — |
| Unity closed | 12 | 959 ms | 1701 ms | 0 | — |
| Unity rendering GameRoom | 6 | 958 ms | 2701 ms | 5 | 305 ms |
| Unity rendering GameRoom | 10 | 1166 ms | 1638 ms | 4 | 244 ms |
| Unity rendering GameRoom | 12 | 1401 ms | 1897 ms | 4 | 426 ms |

The XR condition kept the same avatar visible, headset pose and room throughout the three voice runs, with 72 fps
selected and no live AI server/microphone session. It exercised the voice pipeline alongside rendering, not the
network transport. Runtime logs continued to report about 72 fps. Python, NumPy and MLX used seed 20261105 for
the headless runs and 20261106 for XR. Order was 12/6/10 headless and 6/10/12 in XR. Runs were not randomized;
generated replies and durations differed. Seeds make a trial auditable, not identical across chunk settings.

**Recommendation:** retain 6 as the default. It had the lowest median response in both conditions. 10 remains an
optional smoothness candidate: under XR it reduced the gap count only from 5 to 4 and the largest gap from
305 to 244 ms, while adding about 208 ms to median response. 12 offered no additional gap-count benefit over
10, had the largest observed gap and the slowest median. Do not promote it based on these trials. None of these
small samples establishes population-level latency or subjective speech quality. No VAD, speech rate, lip lead
or committed buffer default changed.

## LiveKit and Unity checks

A synthetic fake-headset run received all three replies over real LiveKit, with 858 / 1009 / 1980 ms response
times, and passed all four checks: audio arrived, speaking start/stop messages arrived, director gaze arrived,
and referenced anchors existed. Lip messages arrived too. The fake headset simulates motor completion; this
does not validate actual avatar movement by itself.

In a separate real Unity microphone session, logs confirmed joining the room, microphone publication, voice
playback, phoneme tracks, an interruption and a `sit_on:couch_1` request. The user confirmed hearing replies,
movement, and that speaking over a reply stopped it. No word-for-word script was required. Interruption latency
was not measured. The microphone/Play Mode session was stopped afterward.

The captured synthetic LiveKit run was replayed through Unity's real `OnsetDetector` and `MouthTracks` code.
Against the existing phoneme-reference scorer, approximately 20 s of voiced audio scored 83% within 60 ms,
2% outside that range and 15% loudness fallback. This is a replay estimate from one capture, not a visual
measurement on Quest or proof of perfect lip sync. Keep `senses.mouth.lead=0.04` for now; some short/early tracks
arrived after speech began. A fixed lead change cannot recover already elapsed audio.

## Repeat a comparison

Prepare model weights and input clips first. The voice smoke script uses `data/voice-smoke/user-*.wav` if present;
its existing fallback generates missing clips with MiniCPM and therefore needs that extra model. The fixtures
used here were generated locally with macOS `say` and labeled in `input-provenance.txt`. Do not label synthesized
clips as human recordings.

```bash
uv run python -m scripts.voice_smoke --code-first 6 \
  --reply-dir data/voice-smoke/first6 --report data/voice-smoke/first6.json
uv run python -m scripts.voice_smoke --code-first 10 \
  --reply-dir data/voice-smoke/first10 --report data/voice-smoke/first10.json
```

Use `--seed 20261105` (or another unsigned 32-bit value) to record a repeatable seed. Reports include hashes of
the input WAVs. Hold Unity state, room, headset pose and background workload consistent when comparing values;
record these conditions separately because the script does not detect them automatically.

These options affect only that process. JSON records parameters, input provenance, per-turn response/gap metrics
and the test memory profile. Separate WAV directories preserve comparisons. Scripted smoke facts now use
`voice-smoke-synthetic`, rather than the user's `local-user` memory profile; `--memory-profile` selects another
test profile. Memory writes are flushed when the run closes.

For a local interactive session, run these in separate terminals (with `uv` and `livekit-server` on PATH):

```bash
livekit-server --dev --bind 127.0.0.1 --node-ip 127.0.0.1
LIVEKIT_URL=ws://127.0.0.1:7880 uv run python -m server.voice.bot --headset --host 127.0.0.1
make sim-open
```

Load a furnished environment before Play. Use headphones, then test a brief exchange, interrupt mid-reply and
request sitting/standing. Stop Play before editing C# or finishing microphone testing. Simulator timing is not
Quest performance. See [the measured seating comparison](simulator-tuning.md#first-measured-offset-comparison-2026-11-05)
for the 0.25 / 0.30 / 0.35 m trials; shared placement and arm weights remain unchanged.

## Follow-up with real Unity movement

The combined recorded-speech test completed real Unity walk/sit/stand actions during voice playback and received
an interruption signal after approximately 421 ms. The interrupted capture's lip replay scored substantially
worse than the earlier uninterrupted capture. Keep the previous buffer and lip-lead defaults pending diagnosis.
See [the full results, reproducible probe and unresolved lip-timing issue](seated-fit-and-session-validation.md).

## Lip scheduling follow-up — 2026-11-08

The candidate uses bounded mouth-update intervals, a rolling recognition context and late-first-section recovery
at the client. A fixed-waveform scheduler stress test improved in-time source-clock coverage from 21.9% to 86.1%
under explicitly modeled timing. This is not a live XR or Quest performance claim. The original recorded XR
capture still fails under its old server-delivery timing; a fresh capture with both changes is needed.
See [the complete measurements and failed/limited trials](refinement-2026-11-08.md).
