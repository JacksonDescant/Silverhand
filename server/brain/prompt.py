"""Assemble chat messages from a byte-identical stable prefix plus per-turn dynamic context.

- Stable prefix: persona/character.md (with HTML comments stripped) followed by standing_rules.md, with its
  {gestures} and {aimed} filled from her motion vocabulary (protocol/motions.yaml). It's built once per session and
  sent unchanged as the system message, so the prefix cache always hits it.
- Dynamic context: a <context> block at the top of each user message (time now; memories, room and vision later).
- History keeps every message exactly as sent, so each prompt extends the previous one token for token. This
  is what lets mlx-vlm's prefix cache work on Gemma 4's sliding-window layers (see protocol/README.md).
"""

import re
from datetime import datetime
from pathlib import Path

from server.body.motions import prompt_vocabulary

RULES_PATH = Path(__file__).with_name("standing_rules.md")

# Until long-term memory exists (M4), say so explicitly. Without this, the model assumes it has forgotten
# things and plays along with made-up shared history ("thanks for the recipe you sent" -> "glad you liked it").
NO_MEMORIES = "nothing. You don't remember anything from before this conversation."
_HTML_COMMENT = re.compile(r"<!--.*?-->\s*", re.DOTALL)


def load_stable_prefix(persona_path: Path, rules_path: Path = RULES_PATH) -> str:
    persona = _HTML_COMMENT.sub("", persona_path.read_text()).strip()
    rules = rules_path.read_text().strip()
    for name, words in prompt_vocabulary().items():
        rules = rules.replace(f"{{{name}}}", words)
    return f"{persona}\n\n{rules}\n" if persona else f"{rules}\n"


def part_of_day(now: datetime) -> str:
    """'Thursday evening': the granularity at which a person notices time passing."""
    hour = now.hour
    if 5 <= hour < 12:
        part = "morning"
    elif 12 <= hour < 17:
        part = "afternoon"
    elif 17 <= hour < 22:
        part = "evening"
    else:
        part = "night"
    return f"{now:%A} {part}"


def describe_time(now: datetime) -> str:
    """'Thursday evening, 9:14 pm': spoken-style, the way a person would think of the time."""
    return f"{part_of_day(now)}, {now.strftime('%-I:%M %p').lower()}"


def render_context(fields: dict[str, str]) -> str:
    if not fields:
        return ""
    lines = "\n".join(f"{key}: {value}" for key, value in fields.items())
    return f"<context>\n{lines}\n</context>\n"


class ChangedContext:
    """Let context fields through only when they change. A person notices what's new, not what's constant.

    Sending the same fields every turn makes the model treat them as topics: with the time in every message,
    it brought up the hour in half its replies. `keys` sets the granularity at which a field counts as changed,
    e.g. the time only when the part of day changes.
    """

    def __init__(self) -> None:
        self._seen: dict[str, str] = {}

    def __call__(self, fields: dict[str, str], keys: dict[str, str] | None = None) -> dict[str, str]:
        changed = {}
        for name, value in fields.items():
            key = (keys or {}).get(name, value)
            if self._seen.get(name) != key:
                self._seen[name] = key
                changed[name] = value
        return changed

    def reset(self) -> None:
        self._seen.clear()


class Conversation:
    def __init__(self, stable_prefix: str) -> None:
        self.stable_prefix = stable_prefix
        self.history: list[dict[str, str]] = []
        self._pending: dict[str, str] | None = None

    def prepare(self, user_text: str, context: dict[str, str] | None = None) -> list[dict[str, str]]:
        """Messages for the next request. Call commit() with the reply once it has been spoken."""
        self._pending = {"role": "user", "content": render_context(context or {}) + user_text}
        return [{"role": "system", "content": self.stable_prefix}, *self.history, self._pending]

    def commit(self, reply: str) -> None:
        """Record the turn. Pass the raw reply, tags included, or whatever part of it was spoken before a barge-in."""
        if self._pending is None:
            raise RuntimeError("commit() without prepare()")
        self.history += [self._pending, {"role": "assistant", "content": reply}]
        self._pending = None

    def discard(self) -> None:
        """Drop the prepared user message without a reply (she was cut off before saying anything)."""
        self._pending = None

    def reset(self) -> None:
        self.history.clear()
        self._pending = None
