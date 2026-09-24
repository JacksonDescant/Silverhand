"""Append one JSON line per turn to data/metrics/<stream>.jsonl. `make bench` summarizes the "stages" field."""

import json
import time

from server.config import load_config, repo_path


def record(stream: str, stages: dict[str, float], **extra) -> None:
    metrics_dir = repo_path(load_config()["metrics"]["dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    line = {"ts": round(time.time(), 3), "stages": {k: round(v, 1) for k, v in stages.items()}, **extra}
    with open(metrics_dir / f"{stream}.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")
