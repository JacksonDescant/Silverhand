from server.voice.body import SpeechCueFrame
from server.voice.speech import CueTimer


def cue(offset: int, name: str) -> SpeechCueFrame:
    return SpeechCueFrame(message={"type": "intent", "name": name}, offset=offset)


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
