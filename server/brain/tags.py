"""Streaming parser: brain token stream -> clean speech text + tag events.

The spec (syntax, vocabularies, robustness rules) lives in protocol/README.md.
Feed chunks as they arrive, then call flush() once the stream ends.
"""

import re
from dataclasses import dataclass

VOCAL_SOUNDS = ("laugh", "chuckle", "sigh", "gasp")
BODY_KEYS = ("gesture", "look", "move")
EMOTION_KEYS = ("emotion", "tone", "mood")  # models drift to synonyms; accept them
MAX_TAG_LEN = 48


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Vocal:
    name: str


@dataclass(frozen=True)
class Emotion:
    name: str


@dataclass(frozen=True)
class Body:
    kind: str
    value: str


@dataclass(frozen=True)
class Dropped:
    """Markup that was removed from speech: unknown tags, stage directions, closing tags, fragments."""

    raw: str


Event = Text | Vocal | Emotion | Body | Dropped

_ANGLE_TAG = re.compile(r"<\s*(/?)\s*([A-Za-z_]+)\s*(?:[=:]\s*([^<>]*?))?\s*>")
_BRACKET_FRAGMENT = re.compile(r"\[[A-Za-z _-]*")
_ANGLE_FRAGMENT = re.compile(r"</?[A-Za-z_]+\s*(?:[=:][^<>]*)?")
_SPACE_RUN = re.compile(r"[ \t]{2,}")
_SPACED_COLON = re.compile(r"\s*:\s*")
_SPECIALS = "[<*"


def _stem(word: str) -> str:
    return word[:-1] if word.endswith("e") else word


def _words(text: str) -> list[str]:
    return [w.strip(".,!?\"'") for w in re.split(r"[\s_-]+", text.lower()) if w.strip(".,!?\"'")]


def sound_from_words(words: str) -> str | None:
    """'laughs softly' -> 'laugh', 'chuckling' -> 'chuckle', 'light chuckle' -> 'chuckle'; None if none of its first
    three words is a known sound. Qwen3-Omni dresses its sounds up ("[light chuckle]") where Gemma wrote "[chuckle]"."""
    for word in _words(words)[:3]:
        for sound in VOCAL_SOUNDS:
            if word.startswith(_stem(sound)):
                return sound
    return None


def gesture_from_words(words: str) -> str | None:
    """A stage direction that names one of her gestures (protocol/motions.yaml): 'shrugs' -> 'shrug', 'shakes her head'
    -> 'shake_head', '*nods slowly*' -> 'nod'. Qwen3-Omni writes these instead of <gesture=…> about as often as not."""
    from server.body.motions import motions

    said = _words(words)
    for motion in motions().values():
        if not motion.prompt:
            continue
        for name in (motion.name, *motion.aliases):
            parts = name.lower().split("_")
            if all(any(word.startswith(_stem(part)) for word in said) for part in parts):
                return motion.name
    return None


def _stage_direction(inner: str, raw: str) -> "Event":
    """[laughs] / *shrugs*: a sound, else one of her gestures, else dropped."""
    if sound := sound_from_words(inner):
        return Vocal(sound)
    if gesture := gesture_from_words(inner):
        return Body("gesture", gesture)
    return Dropped(raw)


def _normalize_value(value: str) -> str:
    """' Point : Window_1 ' -> 'point:window_1' (a space by the colon would otherwise become part of a name)."""
    return _SPACED_COLON.sub(":", value.strip().strip("\"'").strip()).lower().replace(" ", "_")


class TagParser:
    def __init__(self) -> None:
        self._buf = ""
        self._last_was_space = True  # suppresses leading whitespace and whitespace left by removed tags

    def feed(self, chunk: str) -> list[Event]:
        self._buf += chunk
        return self._drain(final=False)

    def flush(self) -> list[Event]:
        return self._drain(final=True)

    def _drain(self, final: bool) -> list[Event]:
        events: list[Event] = []
        while self._buf:
            start = min((i for i in (self._buf.find(c) for c in _SPECIALS) if i != -1), default=-1)
            if start == -1:
                self._emit_text(self._buf, events)
                self._buf = ""
                break
            if start > 0:
                self._emit_text(self._buf[:start], events)
                self._buf = self._buf[start:]
            parsed = self._parse_markup(final)
            if parsed is None:  # possibly a tag, but not complete yet
                break
            consumed, result = parsed
            self._buf = self._buf[consumed:]
            if isinstance(result, str):
                self._emit_text(result, events)
            elif result is not None:
                events.append(result)
        return events

    def _parse_markup(self, final: bool) -> tuple[int, Event | str | None] | None:
        """Parse markup at the start of the buffer.

        Returns (chars consumed, Event | literal text | None for silently removed), or None to wait for more input.
        """
        buf = self._buf
        opener = buf[0]

        if opener == "*":
            if buf.startswith("**"):
                return 2, None  # markdown bold
            if len(buf) == 1 and not final:
                return None
            end = buf.find("*", 1, MAX_TAG_LEN)
            inner = buf[1:end] if end != -1 else ""
            if end != -1 and inner.strip() and "\n" not in inner:
                return end + 1, _stage_direction(inner, buf[: end + 1])
            if end == -1 and not final and len(buf) < MAX_TAG_LEN and "\n" not in buf:
                return None
            return 1, None  # a stray asterisk is never worth speaking

        closer = "]" if opener == "[" else ">"
        if opener == "<" and len(buf) > 1 and not (buf[1].isalpha() or buf[1] == "/"):
            return 1, "<"  # e.g. "x < 5"
        end = buf.find(closer, 1, MAX_TAG_LEN)
        if end == -1:
            if final:
                fragment = _BRACKET_FRAGMENT if opener == "[" else _ANGLE_FRAGMENT
                if fragment.fullmatch(buf):  # stream ended mid-tag
                    return len(buf), Dropped(buf)
                return 1, opener
            if len(buf) < MAX_TAG_LEN and "\n" not in buf:
                return None
            return 1, opener

        raw = buf[: end + 1]
        inner = buf[1:end]
        if "\n" in inner or opener in inner:
            return 1, opener

        if opener == "[":
            if (match := _ANGLE_TAG.fullmatch(f"<{inner}>")) and match.group(3):
                opener, raw = "<", f"<{inner}>"  # [move=walk_to:table_2]: a tag in the wrong brackets
            else:
                return end + 1, _stage_direction(inner, raw)

        match = _ANGLE_TAG.fullmatch(raw)
        if not match:
            return 1, opener
        closing, key, value = match.group(1), match.group(2).lower(), _normalize_value(match.group(3) or "")
        if not closing and not value and key in VOCAL_SOUNDS:
            return end + 1, Vocal(key)  # <sigh>: a sound written like a tag
        if closing or not value:
            return end + 1, Dropped(raw)
        if key in EMOTION_KEYS:
            return end + 1, Emotion(value)
        if key in BODY_KEYS:
            return end + 1, Body(key, value)
        return end + 1, Dropped(raw)

    def _emit_text(self, text: str, events: list[Event]) -> None:
        if self._last_was_space:
            text = text.lstrip(" \t")
        text = _SPACE_RUN.sub(" ", text)
        if not text:
            return
        self._last_was_space = text[-1].isspace()
        if events and isinstance(events[-1], Text):
            events[-1] = Text(events[-1].text + text)
        else:
            events.append(Text(text))


def describe(event: Event) -> str:
    """Compact display form of a non-text event, for logs and reports."""
    if isinstance(event, Vocal):
        return f"[{event.name}]"
    if isinstance(event, Emotion):
        return f"<emotion={event.name}>"
    if isinstance(event, Body):
        return f"<{event.kind}={event.value}>"
    if isinstance(event, Dropped):
        return f"dropped:{event.raw!r}"
    return ""


def parse_all(text: str) -> tuple[str, list[Event]]:
    """Parse a complete reply: (clean speech text, non-text events in order)."""
    parser = TagParser()
    events = parser.feed(text) + parser.flush()
    clean = "".join(e.text for e in events if isinstance(e, Text)).strip()
    return clean, [e for e in events if not isinstance(e, Text)]
