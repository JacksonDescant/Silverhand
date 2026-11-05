"""Per-turn record of a voice session: what she heard, what she said, whether she was cut off, and the timings.

Each session writes one JSON line per turn to data/sessions/<start time>.jsonl. That's private (data/ is
git-ignored) and it's what makes "that felt off" debuggable afterwards. Timings also go to
data/metrics/voice-<model>.jsonl for `make bench`.

Timing points, all wall-clock seconds:
- user_stopped: when the user actually went quiet (VAD decision minus its stop_secs wait)
- released: when turn detection handed the turn to the brain
- llm_start / llm_first_token: the model starts on her reply / its first output (qwen: her first audio)
- bot_started: when her audio started playing
"""

import json
import time
from dataclasses import dataclass, field
from datetime import datetime

from loguru import logger

from server.config import repo_path
from server.metrics.recorder import record


def metrics_name(model: str) -> str:
    """'qwen' or 'minicpm' for a model's name, for metric file names."""
    return "minicpm" if model.lower().startswith("minicpm") else "qwen" if model.lower().startswith("qwen") else "custom"


@dataclass
class Turn:
    heard: str = ""
    user_stopped: float | None = None
    released: float | None = None
    llm_start: float | None = None
    llm_first_token: float | None = None
    bot_started: float | None = None
    brain: dict = field(default_factory=dict)  # model name, prompt/cached tokens, prefill and first-audio times
    memory_search_ms: float | None = None

    def stages_ms(self) -> dict[str, float]:
        def span(a: float | None, b: float | None) -> float | None:
            return (b - a) * 1000 if a is not None and b is not None else None

        stages = {
            "memory_search": self.memory_search_ms,
            "voice_to_voice": span(self.user_stopped, self.bot_started),
            "endpointing": span(self.user_stopped, self.released),  # VAD wait + Smart Turn + hearing
            "brain_ttft": span(self.llm_start, self.llm_first_token),
            "speech_start": span(self.llm_first_token, self.bot_started),  # minicpm: her first sentence, then voiced
        }
        return {k: v for k, v in stages.items() if v is not None}


class SessionLog:
    def __init__(self) -> None:
        self.path = repo_path("data/sessions") / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"

    def write(self, turn: Turn, said: str, interrupted: bool) -> None:
        stages = turn.stages_ms()
        line = {"ts": round(time.time(), 3), "heard": turn.heard, "said": said, "interrupted": interrupted,
                "stages_ms": {k: round(v) for k, v in stages.items()}, **turn.brain}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(line) + "\n")
        if stages:
            record(f"voice-{metrics_name(turn.brain.get('brain', ''))}", stages, **turn.brain)
        summary = " · ".join(f"{k} {v:.0f} ms" for k, v in stages.items())
        logger.info(f"turn: {summary} | heard {turn.heard!r} | said {said!r}{' (cut off)' if interrupted else ''}")
