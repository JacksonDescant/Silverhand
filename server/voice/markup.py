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
    "irritated": "bitterness",
    "tired": "helplessness",
}
# No Higgs emotion for curious: its nearest, contemplation, is pondering and slows her ~20% (measured 2026-09-25).
# Her pace per emotion comes from config (tts.engines.higgs-tts-3.pace), as one of Higgs's speed tokens.
HIGGS_SPEEDS = ("very_slow", "slow", "fast", "very_fast")
# Each sound effect is paired with its written sound, as Higgs's model card requires.
HIGGS_SOUNDS = {"laugh": "<|sfx:laughter|>Haha,", "chuckle": "<|sfx:laughter|>Hehe,", "sigh": "<|sfx:sigh|>Ahh."}
HIGGS_DELIVERY = re.compile(r"(?:<\|(?:emotion:[a-z_]+|prosody:speed_[a-z_]+)\|>)+")  # sentence-level tokens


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


def higgs_speed(emotion: str | None, pace: dict | None) -> str:
    """Her speed token for an emotion (None = no emotion tagged), from the pace map; `default` covers the rest."""
    if not pace:
        return ""
    speed = pace.get(emotion, pace.get("default")) if emotion else pace.get("default")
    return f"<|prosody:speed_{speed}|>" if speed in HIGGS_SPEEDS else ""


def to_higgs(text: str, pace: dict | None = None) -> str:
    """Higgs TTS 3: emotion tokens, each followed by its pace (if a pace map is given), sound effects with their
    written sounds, and '...' as an explicit pause."""
    out = []
    for event in _events(text):
        if isinstance(event, Text):
            out.append(event.text.replace("...", " <|prosody:pause|> "))
        elif isinstance(event, Vocal) and event.name in HIGGS_SOUNDS:
            out.append(f" {HIGGS_SOUNDS[event.name]} ")
        elif isinstance(event, Emotion):
            if event.name in HIGGS_EMOTIONS:
                out.append(f"<|emotion:{HIGGS_EMOTIONS[event.name]}|>")
            out.append(higgs_speed(event.name, pace))
    return _tidy("".join(out))


def leading_delivery(text: str) -> str | None:
    """The emotion and speed tokens a Higgs chunk opens with, if any (sentence-level tokens belong at the start)."""
    match = HIGGS_DELIVERY.match(text)
    return match.group(0) if match else None
