from server.brain.tags import Emotion, Vocal
from server.voice.markup import canonical, leading_higgs_emotion, strip_markup, to_higgs
from server.voice.tts import HiggsEngine


def test_canonical_markup_round_trips_through_the_parser():
    assert canonical(Vocal("laugh")) == "[laugh] "
    assert canonical(Emotion("warm")) == "<emotion=warm> "


def test_to_higgs_translates_emotion_sounds_and_pauses():
    assert to_higgs("<emotion=warm> Hey... you're back. [laugh] Come here.") == (
        "<|emotion:affection|>Hey <|prosody:pause|> you're back. <|sfx:laughter|>Haha, Come here."
    )


def test_to_higgs_drops_what_it_cannot_perform():
    assert to_higgs("<emotion=neutral> Fine. [gasp] Okay.") == "Fine. Okay."
    assert strip_markup("<emotion=warm> Hey. [sigh] Okay.") == "Hey. Okay."


def test_leading_emotion():
    assert leading_higgs_emotion("<|emotion:amusement|>Ha.") == "<|emotion:amusement|>"
    assert leading_higgs_emotion("Ha. <|emotion:amusement|>") is None


def test_higgs_carries_the_reply_emotion_into_its_second_chunk():
    engine = HiggsEngine.__new__(HiggsEngine)  # prepare() doesn't touch the model
    engine._emotion = {}
    assert engine.prepare("<emotion=amused> Okay, that's funny.", "reply-1") == "<|emotion:amusement|>Okay, that's funny."
    assert engine.prepare("I'm not laughing at you.", "reply-1") == "<|emotion:amusement|>I'm not laughing at you."
    assert engine.prepare("New reply.", "reply-2") == "New reply."
