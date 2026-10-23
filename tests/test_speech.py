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


def test_a_chunk_streamed_in_windows_sends_its_lips_in_sections_as_they_settle():
    import asyncio
    import base64

    import numpy as np

    from pipecat.frames.frames import OutputTransportMessageUrgentFrame, TTSAudioRawFrame
    from server.voice import minicpm, mouth
    from server.voice.speech import MiniCPMSpeech

    second = (8000 * np.sin(np.arange(minicpm.SAMPLE_RATE) / 5)).astype(np.float32) / 32768

    class Voice:  # four windows of a second each
        def stream(self, text, heard, said_before, speed):
            for _ in range(4):
                yield minicpm.Spoken(second, 4 * minicpm.SAMPLE_RATE)

    class Lips:
        def phones(self, audio, rate):
            return [mouth.Phone("m", 0.0, 0.1), mouth.Phone("ɑ", 0.1, len(audio) / rate)]

    async def nothing(*args, **kwargs):
        return None

    async def frames_of(iterator, **kwargs):
        async for _ in iterator:
            yield TTSAudioRawFrame(b"", minicpm.SAMPLE_RATE, 1)

    async def go():
        speech = MiniCPMSpeech(voice=Voice(), heard=lambda: "hi", lips=Lips(), lips_fps=50, lips_lead=0.0)
        speech.start_tts_usage_metrics = speech.stop_ttfb_metrics = nothing
        speech._stream_audio_frames_from_iterator = frames_of
        out = []
        async for frame in speech.run_tts("Hey there, how are you doing today?", "reply-1"):
            out.append(frame.message if isinstance(frame, OutputTransportMessageUrgentFrame) else "audio")
            await asyncio.sleep(0.01)  # the section being worked out gets its turn, as it does while audio plays
        return out

    out = asyncio.run(go())
    sections = [m for m in out if m != "audio"]
    assert [m["section"] for m in sections] == list(range(len(sections))) and len(sections) >= 2
    assert sections[0]["gap"] == -1 and all(m["gap"] == 0 for m in sections[1:])
    assert out.index(sections[0]) < len(out) - 1 - out[::-1].index("audio")  # the first before the chunk's last audio
    frames = sum(len(base64.b64decode(m["frames"])) // len(m["shapes"]) for m in sections)
    assert frames == 4 * 50  # the whole chunk, each frame once


def test_a_section_is_the_whole_chunks_lips_where_they_have_settled():
    import numpy as np

    from server.voice import mouth

    class Lips:  # "m" then "ah" to the end of whatever audio there is so far
        def phones(self, audio, rate):
            return [mouth.Phone("m", 0.0, 0.1), mouth.Phone("ɑ", 0.1, len(audio) / rate)]

    rate = 16000
    audio = (0.3 * np.sin(np.arange(3 * rate) / 3)).astype(np.float32)
    audio[int(1.8 * rate):int(2.1 * rate)] = 0  # a pause, then a new sound at 2.1 s
    whole = mouth.track(Lips(), (audio * 32767).astype(np.int16).tobytes(), rate, fps=50, lead=0.0)
    first, end = mouth.section(Lips(), audio[:2 * rate], rate, 0, fps=50, lead=0.0)
    assert end == int((2.0 - mouth.SETTLE) * 50) and first.onsets == [0.0]
    rest, last = mouth.section(Lips(), audio, rate, end, fps=50, lead=0.0, final=True)
    assert last == len(whole.weights) and rest.onsets == [round(2.1 - end / 50, 3)]  # counted from its own start
    assert np.allclose(np.vstack([first.weights, rest.weights]), whole.weights, atol=0.02)
    assert mouth.section(Lips(), audio[: int(0.3 * rate)], rate, 0) is None  # nothing settled yet
    eased = mouth.ease_in(rest.weights, np.zeros(len(mouth.SHAPES)))
    assert np.all(eased[0] <= rest.weights[0] * 0.26) and np.array_equal(eased[3:], rest.weights[3:])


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
