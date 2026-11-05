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

**Candidate:** repeat `code_first=10` with human speech and longer replies. It eliminated the observed startup
gaps in this small sample. It is not a demonstrated universal latency improvement: larger initial chunks can
delay the first sound, and the first default run included a much slower first reply. The committed default stays
at 6 until repeated comparisons and listening support a change. No VAD, speech rate or lip lead was changed.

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
