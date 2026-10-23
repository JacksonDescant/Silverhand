from server.voice.body import SpeechCueFrame
from server.voice.speech import CueTimer


def cue(offset: int, name: str, lead: float = 0.0) -> SpeechCueFrame:
    return SpeechCueFrame(message={"type": "intent", "name": name}, offset=offset, lead=lead)


def samples(n: int) -> bytes:
    return bytes(2 * n)


def flatten(parts):
    return [p["name"] if isinstance(p, dict) else len(p) // 2 for p in parts]


def test_cues_land_at_their_share_as_the_audio_streams():
    timer = CueTimer(10, 20, [cue(20, "mid"), cue(10, "first"), cue(25, "late")])
    # the chunk is 1000 samples long; "first" at 0, "mid" at 500, "late" at 750
    assert flatten(timer.place(samples(300), 1000)) == ["first", 300]
    assert flatten(timer.place(samples(300), 1000)) == [200, "mid", 100]
    assert flatten(timer.place(samples(400), 1000)) == [150, "late", 250]
    assert timer.rest() == []


def test_a_better_length_estimate_moves_the_cues_still_to_come():
    timer = CueTimer(0, 10, [cue(5, "half")])
    assert flatten(timer.place(samples(400), 1000)) == [400]  # estimated at 500
    assert flatten(timer.place(samples(400), 1500)) == [350, "half", 50]  # longer than thought: now at 750
    timer = CueTimer(0, 10, [cue(5, "half")])
    assert flatten(timer.place(samples(400), 1000)) == [400]
    assert flatten(timer.place(samples(100), 600)) == ["half", 100]  # shorter: already passed, so at once


def test_cues_after_her_last_word_wait_for_the_end():
    timer = CueTimer(0, 10, [cue(10, "end"), cue(40, "after")])
    assert flatten(timer.place(samples(500), 500)) == [500]
    assert flatten(timer.place(b"", 500)) == []
    assert [m["name"] for m in timer.rest()] == ["end", "after"]


def test_a_gesture_goes_its_preparation_early_so_its_stroke_lands_on_the_word():
    # 1000 samples a second, so samples read as milliseconds; the chunk is 1000 samples
    timer = CueTimer(0, 10, [cue(5, "shrug", lead=0.2), cue(5, "look"), cue(1, "nod", lead=0.3)], sample_rate=1000)
    parts = timer.place(samples(1000), 1000)
    assert flatten(parts) == ["nod", 300, "shrug", 200, "look", 500]
    assert parts[0]["lead"] == 0.1  # its word is 100 ms in: the chunk's start is as early as it can go
    assert parts[2]["lead"] == 0.2
    assert "lead" not in parts[4]  # not a gesture: exactly on its word


def test_quiet_edge_finds_the_silence_at_either_end():
    import numpy as np

    from server.voice.speech import quiet_edge

    audio = np.zeros(24000, np.int16)
    audio[4800:19200] = (8000 * np.sin(np.arange(14400) / 5)).astype(np.int16)  # 0.2 s quiet, 0.6 s voice, 0.2 s quiet
    assert quiet_edge(audio.tobytes()) == 4800
    assert quiet_edge(audio.tobytes(), from_end=True) == 4800
    assert quiet_edge(bytes(4800)) == 2400  # all silence


def test_a_later_chunk_waits_until_the_sentences_have_a_pause_between_them():
    import asyncio

    import numpy as np

    from server.voice import minicpm
    from server.voice.speech import MiniCPMSpeech

    voiced = (8000 * np.sin(np.arange(12000) / 5)).astype(np.float32) / 32768

    class Voice:  # each chunk: half a second of voice with 10 ms of silence at either end
        def stream(self, text, heard, said_before, speed):
            audio = np.concatenate([np.zeros(240, np.float32), voiced, np.zeros(240, np.float32)])
            yield minicpm.Spoken(audio, len(audio))

    async def chunk(speech, text):
        return [(len(pcm) // 2, total) async for pcm, total in speech._audio(text, "reply-1")]

    async def go():
        speech = MiniCPMSpeech(voice=Voice(), heard=lambda: "hi", sentence_gap=0.2)
        return await chunk(speech, "Hey. You're late."), await chunk(speech, "Or maybe I'm just early.")

    first, second = asyncio.run(go())
    assert all(total is not None for _, total in first)  # nothing put in before a reply's first chunk
    pause, total = second[0]
    assert total is None and pause == 4800 - 240 - 240  # 0.2 s, less the silence both chunks brought


def test_each_chunk_sends_its_mouth_track_from_its_own_audio():
    import asyncio
    import base64

    import numpy as np

    from server.protocol.messages import parse_server
    from server.voice import minicpm, mouth
    from server.voice.speech import MiniCPMSpeech

    class Lips:  # every chunk: "m" then "ah"
        def phones(self, audio, rate):
            return [mouth.Phone("m", 0.0, 0.1), mouth.Phone("ɑ", 0.1, 0.3)]

    speech = MiniCPMSpeech(voice=None, heard=lambda: "", lips=Lips(), lips_fps=50, lips_lead=0.0)
    audio = np.zeros(minicpm.SAMPLE_RATE // 2, np.int16)
    audio[2400:] = 8000  # 0.1 s quiet, then sound
    message = parse_server(asyncio.run(speech._mouth(audio.tobytes())))
    frames = np.frombuffer(base64.b64decode(message.frames), np.uint8).reshape(-1, len(message.shapes))
    assert message.onsets == [0.1] and len(frames) == 25  # 0.5 s at 50 fps
    jaw = message.shapes.index("jawOpen")
    assert frames[2, jaw] < 10 and frames[10, jaw] > 100  # closed on the m, open on the ah
    assert message.gap == -1  # a reply's first chunk
    assert parse_server(asyncio.run(speech._mouth(audio.tobytes(), gap=0.2))).gap == 0.2
    assert asyncio.run(MiniCPMSpeech(voice=None, heard=lambda: "")._mouth(audio.tobytes())) is None  # no lip-sync


def test_a_later_chunks_mouth_track_carries_the_pause_put_in_before_it():
    import asyncio

    import numpy as np

    from pipecat.frames.frames import OutputTransportMessageUrgentFrame
    from server.voice import minicpm, mouth
    from server.voice.speech import MiniCPMSpeech

    voiced = (8000 * np.sin(np.arange(12000) / 5)).astype(np.float32) / 32768

    class Voice:  # each chunk: half a second of voice with 10 ms of silence at either end
        def stream(self, text, heard, said_before, speed):
            audio = np.concatenate([np.zeros(240, np.float32), voiced, np.zeros(240, np.float32)])
            yield minicpm.Spoken(audio, len(audio))

    class Lips:
        def phones(self, audio, rate):
            return [mouth.Phone("ɑ", 0.0, 0.5)]

    async def nothing(*args, **kwargs):
        return None

    async def frames_of(iterator, **kwargs):
        async for _ in iterator:
            yield None

    async def go():
        speech = MiniCPMSpeech(voice=Voice(), heard=lambda: "hi", sentence_gap=0.2, lips=Lips())
        speech.start_tts_usage_metrics = speech.stop_ttfb_metrics = nothing
        speech._stream_audio_frames_from_iterator = frames_of
        gaps = []
        for text in ("Hey. You're late.", "Or maybe I'm just early."):
            async for frame in speech.run_tts(text, "reply-1"):
                if isinstance(frame, OutputTransportMessageUrgentFrame):
                    gaps.append(frame.message["gap"])
        return gaps

    assert asyncio.run(go()) == [-1.0, 0.18]  # the reply's first chunk; then 0.2 s less the 20 ms both chunks brought
