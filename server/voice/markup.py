"""Her vocal markup in the TTS text, translated into each engine's own controls.

The brain's markup is defined in protocol/README.md. Engines that can perform it (Higgs TTS 3) receive the vocal
events and emotions inline, in canonical form ("[laugh]", "<emotion=amused>"); engines that can't have them
stripped. Body tags (gesture, look, move) never reach TTS.
"""

import re

from server.brain.tags import Emotion, TagParser, Text, Vocal, parse_all

HIGGS_EMOTIONS = {
    "amused": "amusement",
    "excited": "enthusiasm",
    "sad": "sadness",
    "warm": "affection",
    "curious": "contemplation",
    "irritated": "bitterness",
    "tired": "helplessness",
}
# Each sound effect is paired with its written sound, as Higgs's model card requires.
HIGGS_SOUNDS = {"laugh": "<|sfx:laughter|>Haha,", "chuckle": "<|sfx:laughter|>Hehe,", "sigh": "<|sfx:sigh|>Ahh."}
HIGGS_EMOTION_TOKEN = re.compile(r"<\|emotion:[a-z_]+\|>")


def canonical(event) -> str:
    """How a vocal event or emotion travels inside TTS text."""
    if isinstance(event, Vocal):
        return f"[{event.name}] "
    if isinstance(event, Emotion):
        return f"<emotion={event.name}> "
    return ""


def strip_markup(text: str) -> str:
    return parse_all(text)[0]


def _events(text: str) -> list:
    parser = TagParser()
    return parser.feed(text) + parser.flush()


def _tidy(text: str) -> str:
    return re.sub(r"\s{2,}", " ", text).strip()


def to_higgs(text: str) -> str:
    """Higgs TTS 3: emotion tokens, sound effects with their written sounds, and '...' as an explicit pause."""
    out = []
    for event in _events(text):
        if isinstance(event, Text):
            out.append(event.text.replace("...", " <|prosody:pause|> "))
        elif isinstance(event, Vocal) and event.name in HIGGS_SOUNDS:
            out.append(f" {HIGGS_SOUNDS[event.name]} ")
        elif isinstance(event, Emotion) and event.name in HIGGS_EMOTIONS:
            out.append(f"<|emotion:{HIGGS_EMOTIONS[event.name]}|>")
    return _tidy("".join(out))


def leading_higgs_emotion(text: str) -> str | None:
    """The emotion token a Higgs chunk opens with, if any (delivery tokens belong at the start)."""
    match = HIGGS_EMOTION_TOKEN.match(text)
    return match.group(0) if match else None
