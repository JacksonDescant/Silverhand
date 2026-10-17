"""Summarize per-stage latency from data/metrics/*.jsonl as p50/p90 (the `make bench` target).

Each JSONL line is one turn: {"ts": ..., "stages": {"voice_to_voice": 1613.0, "brain_ttft": 335.2, ...}}
with stage durations in milliseconds (stage names: server/voice/session_log.py).
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from server.config import load_config, repo_path


def percentile(values: list[float], pct: float) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(pct) - 1]


def collect(metrics_dir: Path) -> dict[str, dict[str, list[float]]]:
    """{stream (file name without .jsonl): {stage: [ms, ...]}}"""
    streams: dict[str, dict[str, list[float]]] = {}
    for path in sorted(metrics_dir.glob("*.jsonl")):
        stages: dict[str, list[float]] = defaultdict(list)
        for line in path.read_text().splitlines():
            if line.strip():
                for stage, ms in json.loads(line).get("stages", {}).items():
                    stages[stage].append(float(ms))
        if stages:
            streams[path.stem] = stages
    return streams


def main() -> int:
    metrics_dir = repo_path(load_config()["metrics"]["dir"])
    streams = collect(metrics_dir) if metrics_dir.exists() else {}
    if not streams:
        print(f"no metrics recorded yet in {metrics_dir}")
        return 0
    for stream, stages in streams.items():
        print(f"\n{stream}\n{'  stage':26} {'n':>5} {'p50 ms':>9} {'p90 ms':>9}")
        for stage, values in stages.items():
            print(f"  {stage:24} {len(values):5} {percentile(values, 50):9.1f} {percentile(values, 90):9.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
