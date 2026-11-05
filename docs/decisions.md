# Decisions log

Architecture and model decisions, with the reasoning and sources behind each one. Add a row whenever a choice in `CLAUDE.md` or `PLAN.md` changes.

## 2026-09-24 — Options review before M0

**Machine:** Apple M5 Pro (20-core GPU), 64 GB, ~307 GB/s memory bandwidth, macOS 27.0.

**User decisions:**
- No prior Unity or 3D experience; will learn Unity for the best result.
- The avatar should be a realistic human first, with a holographic look as a secondary mode.
- The first milestone to aim for is "talking feels real".
- Memory uses Mem0.
- Strictly personal project, so non-commercial model licenses are OK.
- Free avatar tools only.
- Spike LiveKit first for the headset transport.

| # | Area | Was | Now | Why |
|---|---|---|---|---|
| 1 | LLM serving | `mlx_lm.server` | `mlx_vlm.server` with automatic prefix caching (APC). oMLX is the fallback. | `mlx_lm.server` is text-only, so M6 would have needed a second ~15 GB vision model. mlx-vlm 0.7.2 does OpenAI-style chat with images, continuous batching, and prefix caching. |
| 2 | Brain model | Gemma 4 26B-A4B, 4-bit | Same model, QAT 4-bit build. M1 bake-off against Qwen3.6-35B-A3B and Gryphe StyleTune-V2. | On an M5 Pro 20-core: 71.5 tok/s, 761 ms cold TTFT at 1K context, 14.3 GB. Qwen3.6 manages 74 tok/s, 520 ms, 20.5 GB. Users say Gemma 4 is "too agreeable". StyleTune-V2 keeps vision and reports 52% fewer clichés. |
| 3 | Memory | Graphiti + Neo4j/FalkorDB in Docker | Mem0 in local mode, Qdrant embedded, Qwen3-Embedding-0.6B on MLX, and `data/companion.db` for the diary and relationship summary. No Docker. | Graphiti with local LLMs: extraction takes many LLM calls, open bugs drop dates and episodes, and one test took ~34 s per ingest on an M5. Docker Desktop idles at 2.5–4 GB. |
| 4 | Headset transport | Pipecat SmallWebRTC | M4.5 spike: LiveKit Unity SDK 2.x + Pipecat `LiveKitTransport` + local `livekit-server`. WebSocket is the fallback. SmallWebRTC stays for the browser dev client. | Pipecat has no Unity SDK. `com.unity.webrtc` is deprecated and breaks on Unity 6.4+, and Android XR glasses need Unity 6.5+. LiveKit's Unity SDK 2.0 is production-ready (July 2026) and has shipped on Quest. |
| 5 | Spike timing | Start of M5 | New M4.5, running alongside M2–M4 | It's the riskiest integration, and the user is new to Unity. |
| 6 | Avatar | Unspecified; Ready Player Me implied | MetaPerson Creator, then MetaHuman (low LOD), then Rocketbox. Holographic material as a toggle. | Ready Player Me shut down 2026-01-31, and the Meta Avatars SDK is end-of-feature. Free tools only, per the user. |
| 7 | Lip-sync | uLipSync / Meta Audio To Expression | uLipSync first; later, face curves generated on the server | Audio To Expression only reads the headset mic, so it can't lip-sync TTS. |
| 8 | TTS | Qwen3-TTS 1.7B with emotion via `instruct` | M3 bake-off: Higgs TTS 3, Chatterbox-Turbo, Qwen3-TTS Base, CSM/Marvis, with Pocket TTS as the fallback. One reference voice designed with VoiceDesign. | Qwen3-TTS can't clone a voice and take `instruct` at the same time, because Base ignores `instruct`. Higgs TTS 3 does cloning, emotion, and nonverbals, and its non-commercial license is acceptable here. |
| 9 | Full duplex (M8) | PersonaPlex-7B MLX | Watch-list. The value moves to "duplex-lite" in M3 (backchannels, fillers, speculative prefill). | At 8-bit it runs slower than real time on an M2 Max, and the M5 Pro has less bandwidth. 4-bit is garbled. It only has preset voices. |
| 10 | Turn-taking | Smart Turn v3 | Smart Turn v3.2 (`LocalSmartTurnAnalyzerV3`, CPU) | v3.2 is the latest version, and the CoreML analyzer is deprecated. |
| 11 | M2 audio I/O | Laptop mic/speakers | SmallWebRTC + prebuilt client in Chrome | Chrome's echo cancellation stops self-interruption on laptop speakers. |
| 12 | Persona | The user writes a character | Claude's draft of `persona/character.md` describes **behavior only**: no backstory, no roleplay, not an assistant. From M4, self-notes let the identity grow out of the relationship. | The user doesn't want a scripted roleplay character or an assistant. An empty prompt falls back to assistant behavior, which breaks human-likeness. |
| 13 | Uncensored brain | Stock Gemma 4 QAT 4-bit | `mlx-community/gemma-4-26B-A4B-it-heretic-4bit` is the **primary** brain. Stock Gemma, Qwen3.6 and StyleTune are downloaded only if Heretic disappoints. | The user asked for it and chose Heretic over a two-model bake-off. Heretic removes refusals with less damage than crude abliteration (KL 0.05; refusals 11/100 vs 100/100) and keeps vision. **Risk:** a model that never refuses may also push back less. The M1 persona check scores disagreement, and a poor score brings stock Gemma in for comparison. Sources: https://huggingface.co/coder3101/gemma-4-26B-A4B-it-heretic, https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-heretic-4bit |
| 14 | Dense brain test | — | Tested the dense Gemma 4 31B Heretic (QAT, vision kept) with Google's MTP drafter. Now a toggle: `brain.profile: fast|dense` (default fast), or `make server BRAIN=dense`. The user will compare them by ear at the end of M2. | **Dense:** ~690 ms typical warm TTFT, ~6.5 s cold, 18–20 tok/s with the drafter (14 without). It caught false premises every time ("I didn't say anything about hair") and actually fulfilled requests. **MoE:** ~200 ms TTFT, 72 tok/s, and it plays along with false premises more often. Estimated voice-to-voice is ~1.8 s dense vs ~1.0 s MoE, against the 1.2 s target. |
| 15 | Voice flow (2026-09-24) | One TTS call per sentence; 3 s silence fallback; she waits to be spoken to | First sentence alone, then the rest in one TTS call. Silence fallback 1.5 s. She greets you on connect. If she's cut off before speaking, your two halves merge into one message, and her unspoken reply is dropped from history. | The user found the first voice session "not really there" and not fluid, and prioritizes natural flow over latency. Per-sentence synthesis resets intonation at every full stop. |
| 16 | STT model | Parakeet-TDT-0.6B v3 | **v2** (English-only) | v3 transcribed a lone "okay" as Russian "Окей". v2 matches v3 on the test clips. |
| 17 | TTS candidates | Higgs TTS 3, Chatterbox-Turbo, Qwen3-TTS, CSM | Added **Fish Audio S2 Pro**, which has rich inline tags ([pause], [inhale], [chuckle], [low voice]…). Higgs moved to `bosonai/higgs-tts-3-4b`, and mlx-audio 0.5.5 needs a model-type override and a torch-free codec shim to load it (in `scripts/tts_bakeoff.py`). | Measured on the M5 Pro: Fish S2 Pro runs at 1.07× real time and can't stream, so it's too slow to be the live voice. Higgs runs at ~0.8× but doesn't stream yet in mlx-audio. |
| 18 | Live TTS engine | Qwen3-TTS 1.7B Base | **Higgs TTS 3** (`tts.engine: higgs-tts-3`; Qwen3 remains a switch) | The user picked it blind (engine C) as the best sounding. It performs her emotion, laugh, sigh and pause markup, which the brain now passes through inline. mlx-audio doesn't stream Higgs, so `server/voice/higgs.py` decodes in rolling windows. With 8 frames of lookahead the output is identical to a one-shot decode (60 dB SNR). Cost: voice-to-voice median ~1.6 s (Qwen3: 0.7 s), and ~10 GB in the voice process. |
| 19 | Her pace (2026-09-25) | Emotion tokens only; curious → Higgs `contemplation` | Pace per emotion as Higgs speed tokens (`tts.engines.higgs-tts-3.pace`); curious has no Higgs emotion | The user wanted her a little quicker, or paced by what she's saying. Measured on her voice (paired, 3 seeds × 4 lines): almost every Higgs emotion slows her (contemplation −20%, sadness −12%, helplessness −10%, affection/amusement/enthusiasm −7%); only bitterness speeds her up (+7%). She tags most replies, so live she ran slower than her own voice. The speed tokens are gentle: fast +3–8%, very_fast +12%, slow −10%, a little stronger when repeated per sentence; they don't move affection. Her replies from the 2026-09-24 session came out 10–42% quicker. |
| 20 | Hearing and voice (2026-10-16) | Parakeet-TDT v2 STT; Higgs TTS 3 (Qwen3-TTS as a switch); a voice designed with Qwen3-TTS VoiceDesign | **MiniCPM-o 4.5** (`openbmb/MiniCPM-o-4_5`, Apache-2.0), converted to MLX 8-bit by `make models` and run in-process with mlx-vlm 0.7.2. It hears and voices her; **Gemma still writes every word**. The voice is a placeholder, MiniCPM's own default (`persona/voice/reference.wav`) | The user's call: MiniCPM-o for voice and senses, Gemma for the brain, a generic voice for now, and every old sample scrapped. Details in the 2026-10-16 section at the end. |
| 21 | Her hearing their tone (2026-10-16) | Words only | Three signals reach Gemma: inline sound cues from MiniCPM ("(laughing)", "(sighing)", "(crying)"), plus a `their voice` context note from prosody and audeering's arousal/valence model, both read against the user's own baseline. Details in the 2026-10-16 tone section at the end. |
| 22 | Body and avatar (2026-10-16) | M4.5 transport spike, then M5 with MetaPerson Creator first, MetaHuman as a stretch; she moves only on brain tags | **One M5** (`docs/m5-body.md`) folding in the M4.5 spike. **MetaHuman** is the primary avatar (stock preset first), MetaPerson Creator then Rocketbox the fallbacks at a Quest perf gate. **Directed + autonomous** movement: a CPU `BodyDirector` on the Mac moves her between turns; brain tags override it. Mac-only at runtime; the user's Windows PC only for one-off authoring if needed. | The user's choices. MetaHuman Creator runs in UE 5.8 on macOS and its licence allows Unity, but there's no official Unity path and mobile LOD faces are joint-only (RigLogic), so the face is baked to ARKit shapes in Blender. Quest Link is Windows-only, so she renders on the headset. Details in the 2026-10-16 body section at the end. |
| 23 | Headset transport (2026-10-16) | LiveKit first, pending the M4.5 spike; WebSocket as fallback | **LiveKit, confirmed.** Unity SDK 2.1.0 from OpenUPM (no git LFS), `livekit-server` 1.13.10 from Homebrew, Pipecat `LiveKitTransport`; the headset gets its token from the runner's `/start`. | It passed all four checks on the Quest 3S: spatialized audio both ways, 0 self-interruptions in 16 turns with echo cancellation on, intents acted on, voice-to-voice median 2.86 s. Details: `docs/transport-spike.md`. |
| 24 | How her body moves (2026-10-17) | — | **Mixamo clips** for all body motion for now (`docs/animations.md`), driven by the motor layer; the AI decides what and when. **Generated motion is watch-listed** (PLAN.md M8b). | The user wanted the AI to control the body directly, without animations. An LLM can't drive ~60 joints at 72 Hz, and even research "AI bodies" learn from motion capture. The real version is generated motion (FloodDiffusion: streaming text to motion; LiveGesture, CVPR 2026: speech to gestures), but it's CUDA-oriented and unverified on Apple Silicon, not scene-aware, and research-grade. The user chose clips now and to revisit later. |
| 25 | Response speed (2026-10-17) | Laugh/sigh question on; Smart Turn waits 1.5 s on turns it judges unfinished | **Laugh/sigh question off** (`senses.hearing.listen_for_sounds: false`, ~0.3 s per turn); **1.0 s** wait (`turn.smart_turn.max_silence_secs`). | The user found her replies too slow in the headset: median 3.4 s (turn end and hearing ~1.4 s, brain 0.43 s, voicing her first sentence ~1.5 s). They chose these two; they declined MiniCPM 4-bit and thinking sounds for now, and asked for more detail on a fast transcriber (Parakeet). Fake headset: turn-end wait 1.72 to 1.24 s on unfinished-sounding turns; voice-to-voice median 2.78 s (3 turns). The tone-of-voice note stays. |
| 26 | Hearing engine, and a memory cap (2026-10-17) | MiniCPM-o transcribes them (~0.48 s) | **Parakeet-TDT v2** transcribes (`senses.hearing.engine: parakeet`, the user's choice for speed); MiniCPM-o stays one line away (`engine: minicpm`) and still voices her. **MLX buffer cache capped at 2 GB** in the voice process (`senses.mlx_cache_gb`). | Parakeet: 35-56 ms per utterance on the smoke clips, all 8 lines right, confidence 0.95-1.00 (the same geometric-mean score drives "may have misheard", threshold 0.5 as before 2026-10-16); +1.2 GB. With a recorded real voice through the fake headset, turn end to brain went ~1.4 s -> ~0.3 s on turns that clearly ended, and voice-to-voice median 2.29 s (was 3.4 s in the headset). The cache: active memory stayed at 12.3 GB, but MLX's cache of freed buffers grew with every differently-sized utterance (8.8 GB after two replies) and reached 50 GB in one headset session, swapping the brain out (replies 4-14 s). |
| 27 | Her voice streamed (2026-10-17) | Each chunk voiced whole: hidden states over the full prompt, every speech token, a one-shot token2wav decode, then the speed-up; her first sound waited for all of it | **Streamed:** token2wav decoded in rolling windows as the speech tokens arrive (`server/voice/token2wav.py`), the speed-up on a stream, the speech prompt's fixed start kept as a KV cache. `first_chunk_min` stays 15. | The user wanted faster replies, and voicing the first chunk was the biggest piece left. `make voice-smoke`, 10 turns each, old and new alternated: speech start (brain first token to her first sound) median 2.00 → 0.97 s, voice-to-voice 2.77 → 1.56 s, stalls 4 → 0. `make body-smoke --recorded`, 2 runs each: speech start 2.61 → 0.91 s, MiniCPM time to first audio 2.31 → 0.63 s, all checks pass. The ~0.6 s target isn't met: what's left is the brain writing its first sentence (~0.3–0.4 s) and ~0.45 s of voicing while the brain shares the GPU. Same words: identical speech tokens transcribe the same streamed or one-shot. +0.3 GB. Details in the 2026-10-17 section at the end. |
| 28 | Her standing body (2026-10-17) | Mixamo idle clips, fidgets, and a Mixamo talking clip at 25% over her upper body | **Real conversation mocap** while she stands still: 16 talking and 16 calm clips from two BEAT recordings of one speaker (Sophie), crossfaded by her voice on a full-body Stance layer, arms eased 40% toward rest while she's quiet (`docs/animations.md`). Sitting stays Mixamo for now. | The user found the animations killed immersion (sitting, standing idle, talking body language) and chose real mocap. BEAT is free, records real conversations with word timings, and its skeleton maps straight to Unity's Humanoid. Its speaker barely pauses (longest 1.6 s), so listening uses her calmest stretches (about half her average arm motion). Rendered checks on her (`make quest-poses`): grounded, facing forward, natural weight shifts, gestures clear of her body. |
| 29 | Her voice quality (2026-10-17) | Speed-up by WSOLA on the audio; chunks played back to back; "..." reached her voice as ".. ." | **Speed-up in the codec's mel** before the vocoder (`senses.speech.pace: mel`, CosyVoice's own speed control; `wsola` stays as a switch), **at least 0.2 s between two chunks' sentences** (`senses.speech.sentence_gap`), and the ellipsis kept whole. | The user found her voice robotic in the headset. Each stage switched on and off on the same speech tokens: WSOLA added rough, aperiodic voiced frames (14.4% -> 17.0%, in all 5 replies; the mel speed-up added none), and chunk joins sometimes left 20-50 ms between sentences where MiniCPM pauses 0.15-0.6 s inside a call. Streaming, pitch range (wider than the reference), flow steps, guidance, token temperature and the LiveKit path (0 loss, no concealment) weren't the cause. The largest gap is the vocoder itself (resynthesizing the human reference makes ~75% more frames rough), which needs another model. First audio unchanged (~110 ms after its tokens); voice-smoke 0 stalls, 0% word error. Before/after WAVs in data/voice-quality/. |
| 30 | How the AI directs her body (2026-10-22) | Gesture names hardcoded in three places (standing rules, `HumanoidBody`, `BoneGestures`); a gesture started on its word; gestures took no target; nothing on her body reacted to being cut off | **A phase-annotated motion vocabulary** (`protocol/motions.yaml`), after HandProxy (Liang et al., IMWUT 2025) and BML: her brain picks a gesture and, for a point or a wave, a target (`<gesture=point:window_frame_1>`); the server sends it its preparation early so the stroke lands on the word; the headset aims a point's hand by IK, looks where she points, holds a stroke, and lets every gesture go when she's cut off. **Generated motion stays watch-listed**, with one offline experiment for her talking body. | The user brought HandProxy and asked whether it, or generated motion, should replace the animation system. HandProxy doesn't generate motion: an LLM fills a few slots (gesture, target, spatial, temporal) from a closed list, and recorded clips annotated with their phases do the moving, retargeted to the target. That's the realistic version of row 24's "the AI drives the body", and it fits what exists (tags are the deliberate layer, the director the fast one). Unlike HandProxy, the user never commands the body; her brain does, and there's no second LLM call. Generated motion, October 2026: nothing runs her whole body here (no released listener model; text-to-motion needs a 15 GB encoder and isn't real time on a busy GPU; scene-aware models are offline CUDA research). Speech-driven gesture (StreamTalk, GestureLSM) is plausible and is the experiment. Found on the way: Mixamo's point is a left-arm clip on a right-arm layer, so her point never showed; it now plays mirrored. Server tests and the fake headset pass; voice-to-voice unchanged (body-smoke median 2.60 s with it, 2.79 s at the commit before). Not yet seen in the headset. Details in the 2026-10-22 section at the end. |
| 31 | Her lips (2026-10-22) | Her jaw opened with her voice's loudness; her lips never shaped her words | **Phonemes from her own audio on the Mac** (wav2vec2 fine-tuned on LJSpeech's phonemes, Apache-2.0, ONNX on the CPU, ~30-40 ms per second of voice, ~1 GB) → visemes blended by dominance → one `mouth` track per voice chunk, over her ARKit shapes plus 6 speech shapes newly baked from her rig (lower-lip bite, lips forward, lips tight, corners narrow, tongue tip up, tongue out). The headset anchors each track to the onsets of its chunk's sound on its audio clock (`MouthTracks`, `VoiceMeter`), falling back to the loudness jaw. | The user: "her mouth does not match text". MiniCPM-o makes her voice faster than it plays, so a whole chunk's audio is ready before most of it is heard, and alignment adds nothing to reply time (body-smoke median 2.48 s, as before). Data-channel messages and audio take different paths to the headset (it logged ~1-1.5 s from `speaking_state` to audible voice), so tracks follow the audio itself, not arrival. Fake headset: the first chunk's track lands 0.0-0.36 s after her first sound (the real headset's playout delay usually covers that); later chunks' long before. Rejected: uLipSync (vowels only, no closures, can't anticipate), Rhubarb (cartoon mouths), MFA (conda), OVRLipSync (end of life), Audio To Expression (headset mic only), Audio2Face-3D's SDK (CUDA-only; its ONNX model stays a candidate to A/B). Before/after videos: `make quest-mouth`. **2026-10-23:** on the headset no track had ever played: its onset rule (a sample over 0.02 after 0.15 s of samples under 0.006) never fires on a voice, which rises through 0.006 first. Replaying a captured session through the headset's code (`make quest-mouth-timing`): 0% of her voice with lips. Now the headset finds onsets by the Mac's own rule, places a reply's first chunk at its first sound and each later one after the one before plus its `gap`: 65% in time (within 60 ms), 24% just off (mouth up to 83 ms early), 10% loudness (before a reply's first track arrives). Then each chunk's lips are sent in sections while its audio is still being made (`gap` and `section` on the message): 81% in time, 13% off, 6% loudness (the first ~0.3 s of each reply). |

**Estimated memory budget:** ~22–30 GB total, against a 45 GB cap.

| Component | Est. memory |
|---|---|
| Brain | ~15–18 GB |
| STT | ~1–2 GB |
| TTS | ~4–8 GB |
| Embeddings | ~1 GB |
| YOLOE | <0.5 GB |

**Estimated voice-to-voice latency:** ~0.9–1.1 s.

| Stage | Est. time |
|---|---|
| VAD | 200 ms |
| Smart Turn | ~20 ms |
| STT | ~80 ms |
| Warm TTFT | ~200 ms |
| First clause | ~150 ms |
| First TTS chunk | ~250 ms |

These are estimates. M2 and M3 measure the real numbers.

### Sources
- Gemma 4 26B-A4B model card: https://huggingface.co/google/gemma-4-26B-A4B-it
- M5 Pro benchmarks (oMLX): https://omlx.ai/benchmarks/performance/rs90o04m (Gemma 4) and https://omlx.ai/benchmarks/appocraz (Qwen3.6)
- Gemma 4 roleplay discussion: https://huggingface.co/google/gemma-4-26B-A4B-it/discussions/15
- StyleTune-V2: https://huggingface.co/Gryphe/Gemma-4-26B-A4B-StyleTune-V2
- mlx-vlm (APC, continuous batching): https://github.com/Blaizzy/mlx-vlm/blob/main/README.md
- oMLX: https://github.com/jundot/omlx
- llama.cpp mmproj disables cache reuse: https://github.com/ggml-org/llama.cpp/issues/21468
- MLX on M5 neural accelerators: https://machinelearning.apple.com/research/exploring-llms-mlx-m5
- Graphiti local-model issues: https://github.com/getzep/graphiti/issues/1909 and https://renezander.com/guides/graphiti-without-neo4j/
- Docker Desktop vs OrbStack memory: https://sliplane.io/blog/orbstack-vs-docker
- Mem0 local companion guide: https://docs.mem0.ai/cookbooks/companions/local-companion-ollama
- Qwen3-Embedding MLX: https://github.com/jakedahn/qwen3-embeddings-mlx
- Pipecat client SDKs: https://docs.pipecat.ai/client/introduction
- `com.unity.webrtc` breakage on Unity 6.4: https://github.com/Unity-Technologies/com.unity.webrtc/issues/1123
- LiveKit Unity SDK 2.0: https://livekit.com/blog/unity-sdk-production-launch and https://github.com/livekit/client-sdk-unity
- Meta Passthrough Camera API: https://developers.meta.com/horizon/documentation/unity/unity-pca-overview
- Meta Audio To Expression: https://developers.meta.com/horizon/documentation/unity/move-face-tracking
- Avatar platforms in 2026: https://avatarsdk.com/blog/2026/08/31/avatar-platforms-2026-whos-alive-whos-gone/
- MetaPerson Creator: https://avatarsdk.com/metaperson-creator/ and https://github.com/avatarsdk/metaperson-oculus-unity-sample
- Unity Android XR glasses support: https://unity.com/blog/unity-android-xr-wired-glasses-support
- Qwen3-TTS: https://github.com/QwenLM/Qwen3-TTS and clone-vs-instruct discussion https://github.com/QwenLM/Qwen3-TTS/discussions/231
- mlx-audio Qwen3-TTS: https://github.com/Blaizzy/mlx-audio/blob/main/mlx_audio/tts/models/qwen3_tts/README.md
- Chatterbox tags in MLX: https://github.com/resemble-ai/chatterbox/issues/557
- Higgs TTS 3: https://huggingface.co/bosonai/higgs-audio-v3-tts-4b
- Pocket TTS: https://github.com/kyutai-labs/pocket-tts
- parakeet-mlx: https://github.com/senstella/parakeet-mlx
- FluidAudio: https://github.com/FluidInference/FluidAudio
- Smart Turn v3.2: https://www.daily.co/blog/smart-turn-v3-2-handling-noisy-environments-and-short-responses/
- Local macOS voice agents: https://github.com/kwindla/macos-local-voice-agents
- PersonaPlex MLX: https://github.com/soniqo/speech-swift/blob/main/docs/models/personaplex.md

## 2026-10-16 — MiniCPM-o 4.5 for hearing and voice (row 20)

**Speech.** Teacher forcing: Gemma's reply is written into MiniCPM's assistant turn between `<|tts_bos|>` and `<|tts_eos|>`, and the speech head, conditioned on the LLM hidden states over those words, voices it. Her replies transcribed back matched Gemma's text word for word (WER 0, 5 replies, bf16/8-bit/4-bit). At 8-bit it generates ~510 speech tokens/s and the whole utterance at ~0.15× real time, so it isn't streamed: a reply goes out as its first sentence, then chunks up to 3× the last.

**Short openers wait for the next sentence (later on 2026-10-16).** An opening sentence under 15 characters (`first_chunk_min`) now goes out together with the next one. On its own, "Not much." or "I don't know." plays in 0.7–1 s, which is less time than the next chunk takes to voice (~0.7 s per call, mostly the codec, plus ~10 ms per character), so it left gaps of up to 1 s mid-reply. Over three `make voice-smoke` runs with each rule, stalls went from 4 to 0. Replies that open short now start ~190 ms later (speech-start median 892 → 1082 ms), and the rest are unchanged. Voice-to-voice median rose from 2121 to 2487 ms over 15 turns each (mean 2455 → 2625 ms), because 7–10 of the 15 smoke replies open short. Simulated over 89 logged replies, where a third open short, the median moves ~80 ms.

**Hearing.** The model card's ASR prompt with the TTS template and thinking off gives 3% WER on the smoke clips, in ~0.48 s per utterance at 8-bit (bf16 0.78 s, 4-bit 0.32 s). Without the TTS template, half the clips came back as dataset IDs. The geometric mean token probability separates heard-right (0.81–0.97) from garbage (0.37–0.72), so it drives `unclear_below: 0.75`.

**What didn't work.** Emotion and pace instructions moved delivery at random, so her markup isn't passed to the voice. Asking for a tone note while transcribing is ignored. A separate tone pass costs ~0.26 s and misread half the clips; it's deferred to M3.

**Rejected.** llama.cpp-omni (Metal, streaming, duplex) has no teacher forcing, so MiniCPM's own Qwen3-8B would pick her words. The mlx-community 4/5-bit ports lack the speech weights.

**Measured end to end** (`make voice-smoke`, fast brain): voice-to-voice median 1.97 s (1.2–2.8 s), no stalls mid-reply, her words vs Gemma's 0% WER. Memory: voice process 12.3 GB MLX peak + brain 15.8 GB, ~28 GB total.

Sources:
- Model card: https://huggingface.co/openbmb/MiniCPM-o-4_5
- Paper: https://arxiv.org/abs/2604.27393
- mlx-vlm MiniCPM-o support (speech out, non-streaming): https://github.com/Blaizzy/mlx-vlm/pull/2193
- llama.cpp-omni (Metal, duplex, no teacher forcing): https://github.com/tc-mb/llama.cpp-omni
- mlx-community port without speech weights: https://huggingface.co/mlx-community/MiniCPM-o-4_5-4bit

## 2026-10-16 — Hearing their tone of voice (row 21)

The user asked how to convey their emotions to the brain, and chose all three signals.

**Sounds (MiniCPM, ~0.3 s, GPU).** After transcribing, MiniCPM is asked one question: laughing, sighing, crying,
or none. On EARS's real nonverbal recordings it caught both laughs and the crying, and it found the sigh in a
smoke-test clip. Screaming and yelling also came back as "laughing", which is rare in conversation. Asking about
sound and mood in one question made both worse, and a cached follow-up turn saved nothing.

The AudioSet tagger tried first (AST, int8 and fp32 ONNX) missed every real laugh at any gain. Its features
matched transformers' reference fbank to 1e-6, so the fault is the model on this audio, not the input.

**Prosody (CPU, NumPy, ~ms).** YIN pitch, pitch range, loudness, and words per second, compared with the user's
running median. It only flags a change past a fixed bar *and* twice their own median absolute deviation, after
5 utterances of at least 1.2 s and 4 words.

**Affect (CPU, ONNX, ~125 ms per 4 s, run while MiniCPM transcribes).** audeering w2v2-L-robust-12
(MSP-Podcast, CC BY-NC-SA 4.0, ONNX from Zenodo record 6221127). On EARS emotional freeform speech from 3 speakers:
- valence was 0.12–0.18 for sad, disappointed or in pain, against 0.48 neutral;
- arousal was 0.77–0.80 for angry or ecstatic, against 0.34 neutral;
- speakers differ a lot (neutral valence ranged 0.28–0.58), hence the per-person baseline.

**How the signals combine.** At most two notes per turn: the feeling first, then the biggest change. In a
simulation with a 5-utterance baseline per speaker:
- sadness read as down 3/3;
- anger as tense or energized 3/3;
- ecstasy as excited 2/3;
- one disappointment read as upbeat;
- neutral speech drew a pitch note in 2/3.

The standing rules tell her it's a reading of a voice, and that their words count for more.

**Cost.** Voice-to-voice median 2.2 s, up from 1.97 s without it. About 1 GB more RAM in the voice process.
`senses.hearing.listen_for_sounds: false` drops the 0.3 s sound question.

**Her voice (2026-10-16, later).** The user wanted a real woman's recording, not a synthetic voice. 13 candidates
came from EARS (Meta, CC BY-NC 4.0): women aged 18–25, native American English, recorded for speech research. Each
voiced 4 of her lines through MiniCPM; all 13 kept the words exact, at 142–191 wpm. The user picked **p056** (166 wpm)
and the other candidates were removed.

**Her speaking rate (2026-10-16).** The user said p056 sounded like "half speed" and meant words per minute, not
gaps. MiniCPM takes no speed instruction, so the audio is time-compressed with WSOLA, which keeps the pitch
(`server/voice/pacing.py`, `senses.speech.speed`). On 3 of her lines:
- as is: 160 wpm;
- 1.15×: 184 wpm;
- 1.3×: 208 wpm;
- 1.45×: 233 wpm.

Her words were heard back exactly at every speed. Speeding up the reference clip instead only reached 174–188 wpm.
The user set 1.2× (~192 wpm).

## 2026-10-16 — Her body (row 22)

The user wants her in the room through the Quest 3S: a MetaHuman in passthrough, with "full locomotion". They chose
**directed + autonomous** movement over brain-tags-only and over a physics-simulated body, a stock MetaHuman preset
now (they'll design her later), and Mac-only at runtime (their Windows PC with an RTX 4070 is fine for one-off
authoring, never for anything that has to run alongside the Mac).

**Rendering.** Quest Link is Windows-only and would need both machines live, so she runs as a standalone Android app
on the headset. The Quest's mobile GPU is the budget: ≥72 fps, under 200 draw calls, under 1.5M triangles per frame;
for one character about 30–50k triangles, ≤~120 bones, 2K textures.

**MetaHuman.** Licence: the Unreal EULA since June 2025 allows other engines; free for this project. MetaHuman
Creator runs inside UE 5.8 on macOS (since 5.7); autorig and texture synthesis are cloud services. No official Unity
path and no public report of one on standalone Quest. The face is the hard part: blendshapes exist only on LOD0, and
mobile LODs (LOD3: head 2.5k vertices, 283 joints) are pure RigLogic joints. Plan: bake ARKit-52 shapes into the LOD3
head (Unreal pose export, or Blender with Poly Hammer's Character DNA, free since July 2026), strip the skeleton to
Humanoid, merge meshes, card hair. If she misses 72 fps or looks uncanny, the user picks MetaPerson Creator or
Rocketbox; the body code is avatar-agnostic.

**Client stack** (versions checked 2026-10-16): Unity 6.3 LTS + URP (Meta XR Core SDK / MRUK 207 need ≥ 6000.0.66f2;
Meta's URP doesn't support 6.5 yet), OpenXR, MRUK `SceneNavigation` for a runtime NavMesh and `SeatPoses` for
couches, Depth API occlusion (works on 3S from the tracking cameras), LiveKit Unity SDK 2.1.0 (adds echo cancellation
on the Unity audio path; Android supported, Quest not officially), uLipSync on the same AudioSource, Mixamo clips.

**Autonomy.** The director runs on the CPU in the bot process, never the LLM: gaze while listening and thinking,
nods at their mid-turn pauses, keeping a social distance, drifting to their periphery in lulls, sitting after a long
lull. It's the first slice of M7's placement. Brain move tags lock it out for a while.

Sources:
- MetaHuman licence: https://www.cgchannel.com/2025/06/you-can-now-sell-metahumans-or-use-them-in-unity-or-godot/
- MetaHuman 5.7 (macOS): https://dev.epicgames.com/documentation/metahuman/metahuman-5-7-release-notes
- MetaHuman LODs: https://dev.epicgames.com/documentation/metahuman/platform-support-and-lod-specifications-for-metahumans
- Character DNA (free): https://digitalproduction.com/2026/07/22/character-dna-goes-free/
- Meta XR Core SDK 203 (Unity minimum): https://developers.meta.com/horizon/downloads/package/meta-xr-core-sdk/203.0/
- MRUK NavMesh sample: https://developers.meta.com/horizon/documentation/unity/unity-sample-mruk-navmesh
- Depth API: https://developers.meta.com/horizon/documentation/unity/unity-depthapi-occlusions-get-started
- LiveKit Unity SDK: https://github.com/livekit/client-sdk-unity
- livekit-server local: https://docs.livekit.io/home/self-hosting/local
- Quest performance targets: https://developers.meta.com/horizon/resources/device-optimization-comparison/

## 2026-10-17 — Her voice streamed (row 27)

**Why.** In the 2026-10-17 headset session her first chunk took 0.77–1.6 s to voice (median ~1.0 s), and speech start (brain first token to her first audio) was 1.5 s median, the biggest piece of a ~2.8–3.4 s reply. A chunk's audio came out only once all of it was done.

**The codec can stream, but mlx-audio doesn't.** mlx-audio 0.5.5 has only a one-shot `StepAudio2Token2Wav.decode`, and every call ran the 10 s reference clip (502 mel frames) through the flow model's DiT again: ~0.35 s of fixed cost, then ~2.8 ms per speech token. `server/voice/token2wav.py` decodes the same model the chunk-causal way Step-Audio2's own streaming does:
- The reference frames are denoised once at startup, attending only to each other. Every DiT block's keys and values at each of the 10 Euler steps are kept (float16: 318 MB; against float32 the mel differs by −73 dB).
- Windows of 20, then 25, speech tokens, each waiting for 3 more, attend to that cache and the last 100 frames she has said.
- HiFT re-vocodes the previous window's last 8 frames with the same excitation and crossfades over them. The excitation's sine phase carries on across windows, matching the original's band energies.
- First window: ~0.1 s after its tokens, against 0.4–1.3 s for a whole chunk.

**Fidelity.** The DiT reimplementation matches the original to 79 dB SNR on a full-attention pass. Streamed is not bit-identical to one-shot, because the reference can't attend to what follows it, nor a window to the next one:
- **Mel:** 23–24 dB SNR against one-shot on the same tokens. One-shot against itself with a different starting noise gives 21 dB.
- **Seams:** the waveform steps match one-shot's at the same spots. Mel frame jumps there are 10–15% larger than one-shot's, but no bigger than an average frame-to-frame change. Spectral flux was higher in one clip and lower in the other.
- **Level:** streamed speech level is steadier across reply lengths (speech RMS 0.019–0.023, one-shot 0.019–0.029; the reference clip is 0.013). No gain correction.
- **Words:** 16 utterances decoded from identical tokens both ways and heard by Parakeet came out the same: 1.6% WER, from one miss in both ("up late" → "a blade"), so it comes from the speech tokens, not the windowing.

**Other changes.**
- **MiniCPM prompt cache.** The speech prompt's fixed start (the voice-cloning system turn with the reference clip, 129 tokens) is now a KV cache, so each chunk runs only the user turn on. The decoder input is the same (cosine 1.00000), and the hidden-state pass dropped from 224 ms to 94–135 ms. +18 MB.
- **Speech tokens one at a time** (the `tts.generate` loop as a generator).
- **Streaming WSOLA.** `pacing.Stretch` gives output bit-identical to the old `stretch()` wherever the stream is cut.
- **Warm-up at load.** The voice speaks "Hi." when it loads; the first call after loading took ~2 s longer.
- **Body cues.** Each cue is placed at its share of the chunk's length. That length is estimated at ~2 speech tokens per character (±20% median, 13 chunks) until MiniCPM's last token, then known exactly.

**Measured** (fast brain; UnrealEditor held 36 GB, with 19–25 GB of swap in use):

| | old | streamed |
|---|---|---|
| voice-smoke speech start, median (10 turns each) | 2004 ms | 972 ms |
| voice-smoke voice-to-voice, median | 2769 ms | 1558 ms |
| voice-smoke stalls mid-reply | 4 (174–955 ms) | 0 |
| body-smoke speech start, median (12 turns each) | 2606 ms | 913 ms |
| body-smoke MiniCPM time to first audio, median | 2.31 s | 0.63 s |
| body-smoke voice-to-voice over LiveKit, run medians | 3.50, 3.96 s | 1.70, 2.24 s |
| voice process MLX peak | 13.8–14.1 GB | 13.6–14.3 GB |

The smoke test's word error for the new code (mean 4.5%) is all the transcriber's spelling: "some one" for "someone", "going to" for "gonna", "two hundred" for "2:00". One dropped "you eat" couldn't be replayed, so it was checked with the same-token test above.

**Where the rest of speech start goes.** Traced per chunk:
- **Brain idle:** ~0.27 s from text to first sound (hidden states 100 ms, 23 speech tokens 45 ms, first window 100 ms).
- **First chunk of a reply,** while the brain still writes the rest: ~0.45 s (150–180, 95 and 180 ms).
- **Outliers of 1–1.6 s** were the hidden-state pass paging in under swap; the old code's outliers reached 5 s.
- **The brain's own share:** the rest of the ~0.9 s median, writing a first sentence of at least 15 characters, often after an emotion tag.

**first_chunk_min stays 15.** With streaming, `first_chunk_min: 0` gave a speech start median of 0.88 s against 0.97 s, but replies that open short weren't faster (median 1.20 s over 8 replies, against 0.92 s over 5), and one 130 ms gap came back in 15 replies. Held back, a short opener now costs only the brain's time to write the next sentence.

Sources: Step-Audio 2 (chunked token2wav streaming with flow and vocoder caches): https://github.com/stepfun-ai/Step-Audio2 · CosyVoice 2 (chunk-aware causal flow matching): https://arxiv.org/abs/2412.10117

## 2026-10-17 — Her voice quality (row 29)

**Why.** After testing her MetaHuman body on the Quest 3S, the user said her voice "still just sounds robotic". Today's five headset replies were voiced again with the same seeds and speech tokens, and each stage was switched on and off one at a time (`data/voice-quality/`, with the scripts that made it).

**What was measured.** Each test is on her voiced frames: the share that are rough (normalized autocorrelation under 0.8 in 10 ms windows), mean periodicity, pitch spread, and pauses.

| | rough voiced frames | periodicity |
|---|---|---|
| raw model (one-shot decode, no speed-up) | 14.4% | 0.917 |
| + WSOLA 1.2x (one-shot / streamed: the headset) | 17.0% / 16.5% | 0.906 / 0.907 |
| + mel speed-up 1.2x | 14.4% | 0.917 |
| human reference recording | 8.4% | 0.951 |
| the reference resynthesized by the vocoder | 14.8% | 0.917 |
| the reference + WSOLA 1.2x | 8.5% | 0.951 |

- **WSOLA:** harmless on the clean human recording, but on her vocoded, less periodic speech its splices land worse. It added rough frames in all five replies.
- **Chunk joins:** MiniCPM leaves 10–30 ms of silence at a chunk's ends. Joined back to back, two sentences were sometimes 20–50 ms apart (two of five replies), where inside one call she pauses 0.15–0.6 s.
- **Not the cause:**
  - Streamed decoding (row 27).
  - Pitch: she varies more than the reference (3.0 vs 2.3 semitones SD; 95–5% range 9.5 vs 7.1).
  - 20 flow steps instead of 10, guidance 0.5 or 1.0, speech-token temperature 0.5–1.0: none cleaner, and the defaults are about the best.
  - The LiveKit path on this Mac: a receiver got 0 lost packets, no concealment and 240 samples of jitter-buffer stretch in 97 s. Opus, stereo with in-band FEC, came to ~80 kbps on the wire including RED redundancy.
- **Not checked:** Wi-Fi to the Quest (the headset's WebRTC stats would show concealment and stretching) and the Quest's speakers. Her voice plays through Unity's built-in panner (no HRTF spatializer).

**What changed.**
- **Speed-up in the mel domain** (`token2wav.MelPace`): output frame k is input position (k + 0.5) × speed − 0.5, interpolated linearly. That's CosyVoice's own `F.interpolate` speed control, streamed with the same result as all at once. First audio is unchanged, ~110 ms after its tokens.
- **Sentence pause at chunk joins:** a later chunk waits until the gap is at least `sentence_gap` (0.2 s). Over the five replies her rate goes from 162 to 154 wpm; speech itself stays 1.2×.
- **Whole ellipses:** Pipecat ends a sentence inside "..." ("just.." then "."), so the halves are joined back together, and a chunk is never released mid-ellipsis.

**Result** on the five replies: rough frames 16.4% → 14.9%, periodicity 0.908 → 0.916, back to the raw model's level. `make voice-smoke`: 0 stalls, 0% word error, voice-to-voice median 1.06 s. The remaining gap to a human voice is the vocoder (HiFT): resynthesizing the human reference through it makes ~75% more voiced frames rough, and her generated speech sits right at that ceiling. Closing it means another model (VoxCPM2 is the listed fallback), which is the user's call.

Source: CosyVoice speed control (mel interpolated in time before HiFT): https://github.com/FunAudioLLM/CosyVoice

## 2026-10-22 — How the AI directs her body (row 30)

The user shared *HandProxy: Expanding the Affordances of Speech Interfaces in Immersive Environments with a Virtual
Proxy Hand* (Liang, Liu, Mott, Guo; Proc. ACM IMWUT 9(3), Art. 107, Sept 2025, https://doi.org/10.1145/3749484) and
asked whether it, or AI-generated motion, could replace her animation system.

**What HandProxy does.** A user's speech goes to GPT-4o, which writes JSON steps from four primitives: gesture (which
motion), target (which object, resolved from scene metadata and relative position), spatial (move, rotate, place)
and temporal (stop, hold, faster, slower, undo). Recorded hand poses (FPHAB, LeapMotion) do the moving. Each is
annotated with its phases (preparation, stroke, retraction, after McNeill), the frame of contact and the joint that
makes it, and is shifted so that joint lands on the target. Stop and undo take a keyword path in under 1 ms; the LLM
path takes 1.4–1.7 s. 20 participants: 100% of tasks completed, 91.8% of commands executed correctly.

**What we took, and what we didn't.** The machinery: a closed, phase-annotated vocabulary, targets resolved against
the room, holds, and a fast path for stopping. Not the control: in HandProxy the user commands the hand; here her
brain chooses what her body does, in the inline tags it already writes (no extra LLM call), and the fast path reacts
to conversation (being cut off), not to the user's words. BML's sync points (Kopp et al., SAIBA) set the timing: the
stroke lands on the word, so the cue goes `prep` seconds early.

**Generated motion, as of October 2026** (checked against repos, licenses, issues and one Mac benchmark; nothing was
run here):

| Kind | Best candidates | On this Mac |
|---|---|---|
| Speech to gesture | StreamTalk (ECCV 2026, MIT, 71M, streaming, hands; BEAT2, which includes Sophie); GestureLSM (ICCV 2025, MIT, 1-step); EMAGE | No custom CUDA kernels, but shipped with hardcoded `.cuda()`; nobody has run them on a Mac. Authors report jitter on female BEAT speakers and drift. Only a speaker standing in place, and they can't be told to wave or point. **The experiment (PLAN.md M8b).** |
| Listening | SARAH (Meta, 2026: causal, faces the user, gaze control, built for a VR headset, trained on real conversation) | Paper only, no code. Audio2Photoreal is archived (4 identities, custom skeleton). Nothing released. |
| Text to motion | ARDY (NVIDIA, SIGGRAPH 2026: text plus keyframe and joint constraints), FloodDiffusion, DART | ARDY has a Mac port: 4 s of motion in 1.9–3.6 s on an *idle* M5 Max, 15 GB text encoder (precomputable for a fixed list), no fingers, foot skating per its model card. FloodDiffusion needs a flash-attention patch, outputs positions only, drifts when idle. |
| Sitting on real furniture | DIMOS, TRUMANS, LINGO, DART's scene mode | Need voxel or SDF scenes, run offline, CUDA research code. A bad interaction with the room is worse than none (design lessons). |

**The experiment, same day** (`make gesture-spike`, `scripts/gesture_spike.py`; the user chose to use the SMPL-X
model copy hosted at Hugging Face `H-Liu1997/emage_evaltools`, under the SMPL-X non-commercial terms, because the
official site's sign-up wasn't working for them). StreamTalk, all-speaker checkpoint, as BEAT2's Sophie (speaker 7),
on her five `make voice-smoke` replies (3.8–16.4 s each):

| | CPU | GPU (MPS) |
|---|---|---|
| Generation, seconds per second of her voice (median) | 0.92 (31–33 fps) | **0.24** (105–129 fps; the first reply 0.28 while kernels compile) |
| Memory | 7.5 GB peak RSS | 3.8 GB held on the GPU while generating, 5.8 GB peak RSS at start-up |

- It ran with no change to StreamTalk's code: a shim sends its `.cuda()` calls to the CPU or MPS (float32 on MPS,
  autocast off). Two of its costs were avoidable and are avoided here: it rebuilt its index of Sophie's 154k poses on
  every run (14 GB on the CPU, 17–20 GB on the GPU), now built once and cached; and its retrieval compared each
  2-second window with every pose at once (a ~3 GB tensor), now in chunks, with the same result.
- **Contention** (`make voice-smoke`, recorded real voice, brain loaded): alone, voice-to-voice median 1,173 ms, max
  1,401 ms, no stalls. With StreamTalk generating on the GPU nonstop (about half the time busy, a worst case),
  median 1,189 ms, no stalls, but the first turn took 2,727 ms (one run: it may have met the generator loading).
  StreamTalk held 104–119 fps under that load.
- **Retargeting**: StreamTalk's SMPL-X rotations go straight onto SAMP's SMPL-X armature (identity rest frames), which
  Unity maps as Humanoid (`BodyAnimation.SmplxBones`) and retargets onto her. Clean in the rendered frames: no
  twisted wrists or fingers.
- **For the user to judge**: `data/gesture-spike/ab-reply-0.mp4` … `ab-reply-4.mp4`, her voice with the generated
  motion (left) beside what she does now (BEAT talk clips crossfaded, right); no face or gaze on either.
- Not run: GestureLSM. Its custom-audio path needs the Montreal Forced Aligner (conda), fastText vectors and a face
  checkpoint that isn't in its Hugging Face repo, and its current configs are trained on one speaker (Scott).
- Live, the open questions would be: generating per voice chunk as MiniCPM makes it (StreamTalk works in 2-second
  windows, so motion would trail her first words unless the chunk's audio is ready ahead of playback), streaming the
  pose to the headset in step with the audio, and the first-turn slowdown.
- Found on the way: her BEAT clips mapped her little fingers as "Pinky", a name Unity's humanoid doesn't have, so
  they never moved with the mocap. Now "Little".

Sources: HandProxy (above); StreamTalk https://github.com/Xiangyue-Zhang/StreamTalk; GestureLSM
https://github.com/andypinxinliu/GestureLSM; EMAGE https://github.com/PantoMatrix/PantoMatrix; SARAH
https://arxiv.org/abs/2602.18432; ARDY https://github.com/nv-tlabs/ardy and its Mac port
https://github.com/trev222/ardy-macos-tools; FloodDiffusion https://github.com/AlayaLab/FloodDiffusion; DART
https://github.com/zkf1997/DART; SAMP https://github.com/mohamedhassanmus/SAMP.

## 2026-10-23 — One model instead of two: the omni A/B

The user: "our current setup with two models is not working. we need one model that will be able to handle talking
back and forth with the user natively and in the future have a long running memory and the ability to understand
vision. importance is in that order."

| # | Area | Was | Now | Why |
|---|---|---|---|---|
| 32 | One model hears, writes and speaks (A/B, not yet decided) | Gemma 4 writes every word, MiniCPM-o voices them by teacher forcing, Parakeet transcribes | **Both candidates run standalone behind the same turn-taking, persona and logging** (`server/voice/omni.py`, `make omni MODEL=minicpm\|qwen`, `make omni-ab`): **MiniCPM-o 4.5** hears their audio, writes its own reply and voices it in the cloned p056 voice; **Qwen3-Omni 30B-A3B** (`mlx-community/…-Instruct-4bit`, Apache-2.0) hears, writes, and speaks while still writing, in a preset voice (Chelsie). The Gemma pipeline is unchanged and stays the default until the user decides. | Scripted A/B on the voice smoke test's recorded lines, after fixes below; voice-to-voice pooled over all runs: **MiniCPM median 770 ms, p90 1.12 s (n=20); Qwen median 741 ms, p90 1.08 s (n=30)**, against **1.17 s median** for the Gemma pipeline on the same lines (last 15 `voice-smoke` turns, 2026-10-17 to 10-22). No stalls for either; her speech transcribed back matched her text within 0–3% word error, except that Qwen sometimes says a word or two after its text ends ("…You? Hey."). Peak memory 15 GB (MiniCPM) and 23 GB (Qwen), both inside the 45 GB budget with room for memory. Both see (one image question, outside the pipeline). Content: both ramble at times and invent experiences. Asked "why did you say you hate cats earlier" (she hadn't), Qwen pushed back clearly in 4 of 6 runs; MiniCPM went along with it in at least 2 of 5 ("Whoa, sorry, my bad!", "That was a lie"). Qwen also answered tone of voice ("You sound kinda down"). Not yet judged by ear (`data/omni-ab/blind.html`) or live. |

How it got there, in order:
- **Mac speech output for Qwen3-Omni already existed:** mlx-vlm 0.7.2 has its talker and code2wav. Its `generate_stream` writes the whole reply before any audio and decodes 300 frames (24 s) at a time, so `QwenOmni` drives the talker itself: one text token per 80 ms frame as the thinker writes, audio in stretches of 6, 12, then 24–25 frames.
- **The code predictor ships in bf16 and took 49 of every 55 ms per frame.** Quantized to 8-bit at load (`omni.qwen.code_predictor_bits`) it takes 14 ms: her voice runs at ~0.3× real time instead of ~0.9×.
- **The persona (~1,900 tokens) is read once and cached** for both models: first token 1.2–1.3 s → 0.15 s (MiniCPM), first audio 2.9–5 s → 0.5–0.6 s (Qwen). Cached and uncached logits agree on the top token.
- **Both warm up on a second of noise** before the first turn (the audio encoder too): the first reply otherwise took 1.3–2.0 s.
- **A harness bug, not a model, made the "stalls":** a reply to half a line ("Okay.") that got cut off was written into the previous turn's stall list as a ~3 s stall. Fixed in `scripts/voice_smoke.py`, which `make voice-smoke` shares.

Sources: Qwen3-Omni https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct; MLX weights
https://huggingface.co/mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit; MiniCPM-o 4.5 https://huggingface.co/openbmb/MiniCPM-o-4_5.

## 2026-10-23 — Qwen3-Omni is her model; the two-model pipeline is removed

The user: "lets have a toggle for either of these models, make qwen the default model. when transitioning, lets
delete the models we are no longer using."

| # | Area | Was | Now | Why |
|---|---|---|---|---|
| 33 | Her model, and what's gone | Gemma 4 Heretic (`mlx_vlm.server`, `make server`, fast/dense profiles) wrote her words; MiniCPM-o voiced them; a tone-of-voice add-on (prosody + audeering wav2vec2) wrote a `their voice` note; `make omni` was a side mode | **One model is the voice loop** (`make up`, `make voice`, `make headset`, `make voice-smoke`, `make persona-check`): `omni.model: qwen` (default) or `minicpm`, or `MODEL=` per run. The brain stage (`server/voice/brain.py`) drives it; hearing keeps their audio for it, and Parakeet's transcript only drives turn-taking, history and the log. With Qwen the brain stage also sends her lips, as sections polled every 50 ms: the first reached the fake headset at +0.41-0.44 s after her voice started (MiniCPM's path: +0.05-0.19 s). **Deleted:** the three Gemma weight folders (15 GB, 17 GB, 0.3 GB), the tone model (0.6 GB), Gemma's SSD prefix cache (`data/kv-cache`, 7.5 GB), and `make server`, `make chat`, `server/brain/client.py`, `template_patch.py`, `server/voice/tone.py`. | The user's call after decisions row 32. Qwen: faster in the A/B, pushed back on false memories more often, heard tone; costs her cloned voice (Chelsie preset) and 23 GB. Kept for the toggle: MiniCPM-o and its codec and speech tokenizer. Kept for the pipeline: Parakeet, the lips model. The headset path was checked with `make body-smoke --recorded` (Qwen: ~1.0-1.1 s voice-to-voice over LiveKit, speaking brackets, barge-in, mouth tracks). Her body tags were briefly lost in this change and restored the same day (row 34). Not yet tried in the headset. |

| 34 | Her own movement, with one model | Row 33 dropped her tags: the standing rules no longer asked for them, and Qwen's talker would have read them aloud | **Her tags are back for both models**, as with Gemma: the standing rules list them again; the brain stage parses them out of what she writes and sends each to the body at its place in her speech (TagCueFrame); history keeps her raw text. With Qwen, the same TagParser runs inside the model's loop, so the talker reads only her clean words (`omni.Reading`), and `speech.SpokenCues` puts each cue between her audio frames where her voice reaches its word (~1 character per 80 ms frame, a gesture's lead kept). The parser also reads the forms Qwen writes instead of the tags: `[light chuckle]`, `<sigh>`, and stage directions that name a gesture (`[shrugs]`, `*shakes her head*`). | The user: "we need to make sure all pre existing movement is maintained". On the fake headset (`make body-smoke`, synthesized lines), Qwen's first run after the restore wrote only `[light chuckle]`, `<sigh>` and `[crosses arms]`, all dropped by the strict parser; with the new forms read, she walked to the couch, waved, sighed and shrugged (2 runs), and MiniCPM shrugged, came over and looked at them. `make voice-smoke`: no tag words in her audio (0 stalls, 5.2% word error, mostly a stray word after her reply). Not yet tried in the headset. |
| 35 | Saying she'll move without moving (2026-10-25) | The standing rules listed her tags but never tied them to what she says | **"Your body does only what your tags say"**, with two plain examples ("Okay. <move=sit_on:couch_1>", "Coming. <move=walk_to:user>"); the parser also takes a tag in square brackets (`[move=walk_to:table_2]`). | In the headset she answered every request to move with "I'm coming" / "I'm going" and stood still: no body tags in 6 turns, so no rescan was needed (her room had arrived: she glanced at couch_1, storage_3...). Replayed offline on that session's history (each of its turns, 5 samples), Qwen tagged ~8 of 20 explicit move requests; untagged replies in her history made the next ones untagged too. With the rule: 34 of 40 over two runs (sit on the couch 10/10, come over 10/10). Describing the rule without a quoted example: 12/30 replies tagged; one example she copied word for word ("Fine, fine." in 11 of 30). |
| 36 | Her voice running on past her words (2026-10-25) | Qwen's talker sampled at temperature 0.9 alone (as mlx-vlm does) and spoke until it chose to stop | **It listens back and stops at her last word:** near the end of a reply, Parakeet transcribes her voice so far; once her last written word is heard (contractions expanded; a close match for the last word, e.g. "You?" heard as "Yo"), her voice is cut 0.15 s after it, faded over 20 ms, before that audio goes out, and the talker stops. Also: the talker samples as Qwen's reference does (top-k 50, repetition penalty 1.05, its special codes blocked; read from the model's `generation_config.json`), and the warm-up runs through her first audio, since her text now comes first. | In the headset she "would either speak a little chinese after what she said or just jibberish". On 30 replies each, her audio transcribed back: 3/30 ran on past her text with either sampling ("…your mind? Mia Mia May one in"), so sampling wasn't the cause. Listening back: 0/30 ran on at the end, and her last word was never cut. Left: 1/30 garbled mid-reply ("chotufeto Famprater…"), which a cut at the end can't fix. `make voice-smoke`: median 801-817 ms, word error 1.1-1.8% (5.4% in one run). |

## 2026-11-05 — Diwakar's simulator and first persistent memory (separate branch)

On `DiwakarVersion/meta-xr-simulator`, use the existing PLAN M4 **SQLite/FTS fallback** for the first working
memory implementation. This avoids adding another resident model while the local voice environment is still
being set up. Explicit user facts and source-linked episodes persist locally; bounded retrieval enters the
voice brain's dynamic context, writes run in the background, and the CLI supports inspection/export/deletion.
Keyword retrieval and conservative extraction are deliberate initial limits. Mem0, semantic embeddings, a diary,
relationship summary and self-notes are not claimed complete. See `docs/memory.md` for the controls and tests.

The model-free simulator runner also exposed premature posture completion: a 1.2/1.3-second root slide was being
reported as a completed sit/stand while the roughly 2.23/2.27-second animation was still running. Completion now
waits for the settled base animation state with a bounded failure path. A measured five-action baseline changed
from three passes/two pose failures to five passes/zero failures. No seating offsets or Quest visual defaults
were changed; headset naturalness still needs Jackson's review. See `docs/simulator-tuning.md`.
