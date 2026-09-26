from server.brain.tags import Emotion, Vocal
from server.voice.markup import canonical, leading_delivery, strip_markup, to_higgs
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


PACE = {"default": "fast", "excited": "very_fast", "sad": "none"}
FAST, VERY_FAST = "<|prosody:speed_fast|>", "<|prosody:speed_very_fast|>"


def test_pace_follows_emotion():
    assert to_higgs("<emotion=excited> No way! <emotion=sad> Oh. <emotion=wry> Sure.", PACE) == (
        f"<|emotion:enthusiasm|>{VERY_FAST}No way! <|emotion:sadness|>Oh. {FAST}Sure."
    )
    assert to_higgs("<emotion=curious> Why?", PACE) == f"{FAST}Why?"  # curious has no Higgs emotion, only a pace


def test_leading_delivery():
    assert leading_delivery("<|emotion:amusement|>Ha.") == "<|emotion:amusement|>"
    assert leading_delivery(f"<|emotion:amusement|>{FAST}Ha.") == f"<|emotion:amusement|>{FAST}"
    assert leading_delivery("Ha. <|emotion:amusement|>") is None
    assert leading_delivery("<|sfx:laughter|>Haha, ha.") is None


def higgs_engine(pace=None):
    engine = HiggsEngine.__new__(HiggsEngine)  # prepare() doesn't touch the model
    engine._delivery, engine._pace = {}, pace or {}
    return engine


def test_higgs_carries_the_reply_emotion_into_its_second_chunk():
    engine = higgs_engine()
    assert engine.prepare("<emotion=amused> Okay, that's funny.", "reply-1") == "<|emotion:amusement|>Okay, that's funny."
    assert engine.prepare("I'm not laughing at you.", "reply-1") == "<|emotion:amusement|>I'm not laughing at you."
    assert engine.prepare("New reply.", "reply-2") == "New reply."


def test_higgs_carries_pace_and_speaks_untagged_replies_at_her_default_pace():
    engine = higgs_engine(PACE)
    assert engine.prepare("<emotion=excited> Wait.", "reply-1") == f"<|emotion:enthusiasm|>{VERY_FAST}Wait."
    assert engine.prepare("That's huge.", "reply-1") == f"<|emotion:enthusiasm|>{VERY_FAST}That's huge."
    assert engine.prepare("Hey.", "reply-2") == f"{FAST}Hey."
    assert engine.prepare("[laugh] Okay.", "reply-3") == f"{FAST}<|sfx:laughter|>Haha, Okay."
