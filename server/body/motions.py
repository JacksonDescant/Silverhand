"""Her motion vocabulary (protocol/motions.yaml): the gestures her body can make, phase-annotated so the server can
time them and the headset can play, hold, aim and retract them.

Tags name a motion by its name or an alias; anything else is dropped (server/body/intents.py) rather than sent to a
headset that can't play it. The brain's list of gestures is made from here too (server/brain/prompt.py), and the
Unity client gets the same table as C# (scripts/gen_csharp.py -> Motions.g.cs).
"""

from functools import cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

from server.config import REPO_ROOT

MOTIONS_PATH = REPO_ROOT / "protocol" / "motions.yaml"


class Motion(BaseModel):
    """One motion. Times are seconds; clip_start..clip_end are shares (0..1) of the clip."""

    name: str
    source: Literal["bone", "clip", "exercise"]
    mask: Literal["head", "shoulders", "right_arm", "full_body"]
    prompt: bool = False
    aliases: list[str] = []
    prep: float = 0.0
    retract: float = 0.0
    clip: str = ""
    length: float = 0.0
    mirror: bool = False
    clip_start: float = 0.0
    stroke_at: float = 0.0
    stroke_end: float = 0.0
    clip_end: float = 0.0
    hold: float = 0.0
    target: Literal["none", "optional"] = "none"
    default_target: Literal["user"] | None = None
    contact: Literal["right_index"] | None = None
    cooldown: float | None = None
    clearance_radius: float = 0.0
    clearance_height: float = 0.0

    @model_validator(mode="after")
    def _phases(self) -> "Motion":
        if self.source == "clip":
            if not (self.clip and self.length > 0):
                raise ValueError(f"{self.name}: a clip motion needs clip and length")
            if not 0 <= self.clip_start < self.stroke_at <= self.stroke_end < self.clip_end <= 1:
                raise ValueError(f"{self.name}: needs 0 <= clip_start < stroke_at <= stroke_end < clip_end <= 1")
            self.prep = round((self.stroke_at - self.clip_start) * self.length, 3)
            self.retract = round((self.clip_end - self.stroke_end) * self.length, 3)
        elif self.source == "exercise":
            if self.length <= 0 or self.clearance_radius <= 0 or self.clearance_height <= 0:
                raise ValueError(f"{self.name}: exercise needs duration and clearance dimensions")
        elif self.prep <= 0 or self.retract <= 0:
            raise ValueError(f"{self.name}: a bone motion needs prep and retract")
        if self.default_target and self.target == "none":
            raise ValueError(f"{self.name}: default_target needs target: optional")
        return self


def load_motions(path: Path = MOTIONS_PATH) -> dict[str, Motion]:
    """Every motion by name, in the file's order."""
    raw = yaml.safe_load(path.read_text())
    motions = {name: Motion(name=name, **fields) for name, fields in raw.items()}
    names = [n for m in motions.values() for n in (m.name, *m.aliases)]
    if len(names) != len(set(names)):
        raise ValueError(f"{path.name}: a name or alias is used twice")
    return motions


@cache
def motions() -> dict[str, Motion]:
    return load_motions()


def find_motion(name: str) -> Motion | None:
    """The motion `name` means: its own name or one of its aliases."""
    table = motions()
    if name in table:
        return table[name]
    return next((m for m in table.values() if name in m.aliases), None)


def prompt_vocabulary() -> dict[str, str]:
    """The brain's gesture names and the ones it can aim, as prose for standing_rules.md: {gestures}, {aimed}."""
    listed = [m for m in motions().values() if m.prompt]
    return {"gestures": _either(m.name for m in listed),
            "aimed": _either(m.name for m in listed if m.target == "optional")}


def _either(names) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])}{',' if len(names) > 2 else ''} or {names[-1]}"
