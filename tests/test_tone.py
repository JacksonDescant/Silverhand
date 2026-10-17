import numpy as np

from server.voice.tone import Measurement, Prosody, Reading, Thresholds, Tone, pitch_track, voice_note

RATE = 16000


def test_pitch_track_finds_the_fundamental_not_an_octave():
    t = np.arange(RATE) / RATE
    for hz in (110, 220, 330):
        x = 0.15 * np.sign(np.sin(2 * np.pi * hz * t)) + 0.2 * np.sin(2 * np.pi * 2 * hz * t)
        assert abs(np.median(pitch_track(x)) - hz) < hz * 0.02


def utterance(pitch=10.0, spread=6.0, loudness=-30.0, seconds=2.0, valence=0.5, arousal=0.5) -> Measurement:
    return Measurement(Prosody(pitch, spread, loudness, seconds), {"valence": valence, "arousal": arousal, "dominance": 0.5})


def tone_with_baseline() -> Tone:
    tone = Tone(affect=None)
    for i in range(5):  # their usual, being learned, with a little natural variation
        assert tone.read(utterance(pitch=10 + 0.3 * (i % 2), loudness=-30 - (i % 2)), words=6).notes == []
    return tone


def test_nothing_is_said_about_an_ordinary_utterance():
    assert tone_with_baseline().read(utterance(), words=6).note == ""


def test_quieter_and_slower_than_their_usual():
    reading = tone_with_baseline().read(utterance(loudness=-38.0, seconds=3.0), words=6)
    assert reading.notes == ["slower than usual", "quieter than usual"]  # the bigger change first


def test_flat_and_down():
    reading = tone_with_baseline().read(utterance(spread=3.0, valence=0.3, arousal=0.35), words=6)
    assert reading.notes == ["sounds down", "flatter than usual"]  # the feeling first


def test_sounds_become_inline_cues_not_notes():
    reading = tone_with_baseline().read(utterance(), words=6, sound="laughing")
    assert reading.cues == ["(laughing)"] and reading.notes == []


def test_before_a_baseline_only_clear_feelings_are_noted():
    tone = Tone(affect=None, thresholds=Thresholds())
    assert tone.read(utterance(valence=0.45), words=6).notes == []
    assert tone.read(utterance(valence=0.2, arousal=0.15), words=6).notes == ["sounds down"]


def test_at_most_two_notes():
    reading = tone_with_baseline().read(utterance(pitch=15, loudness=-20, seconds=1.2, valence=0.2, arousal=0.9), words=6)
    assert len(reading.notes) == 2 and reading.notes[0] == "sounds tense or upset"


def test_short_utterances_dont_count_for_pitch_or_rate():
    values = Tone(affect=None).read(utterance(seconds=0.6), words=2).values
    assert "rate" not in values and "pitch" not in values and "loudness" in values


def test_someone_who_varies_a_lot_isnt_flagged_for_it():
    tone = Tone(affect=None)
    for i in range(6):
        tone.read(utterance(loudness=-30 + (8 if i % 2 else -8)), words=6)  # a voice that swings ±8 dB
    assert tone.read(utterance(loudness=-37.0), words=6).notes == []


def test_a_turn_of_several_utterances_takes_the_longest_ones_note():
    readings = [Reading([], ["sounds energized"], words=6), Reading([], ["sounds a bit down"], words=2)]
    assert voice_note(readings) == "sounds energized"
    assert voice_note([Reading([], [], words=8), Reading([], ["quieter than usual"], words=2)]) == ""
    assert voice_note([]) == ""
