"""Synthetic cross-session checks and local retrieval timing; no AI models or personal data needed."""
import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

from server.memory.store import MemoryStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=int, default=50)
    parser.add_argument("--records", type=int, default=5000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    failures = []
    with tempfile.TemporaryDirectory(prefix="silverhand-memory-") as folder:
        db = Path(folder) / "memory.db"
        for index in range(args.sessions):
            profile = f"synthetic-{index}"
            a = MemoryStore(db, profile)
            a.record("A", "one", f"My name is Person{index}. I live in Austin.", "Okay.")
            b = MemoryStore(db, profile)
            if "Austin" not in json.dumps(b.search("Where do I live?")):
                failures.append({"session": index, "check": "restart recall"})
            b.record("B", "one", "I moved to Denver.", "Okay.")
            recalled = json.dumps(b.search("Where am I based?"))
            if "Denver" not in recalled or "Austin" in recalled:
                failures.append({"session": index, "check": "correction"})
            b.forget("residence")
            if "Denver" in json.dumps(b.export()) or "Austin" in json.dumps(b.export()):
                failures.append({"session": index, "check": "forget versions"})
        bench = MemoryStore(db, "benchmark")
        for index in range(args.records):
            bench.record("synthetic", str(index), f"I like robotics topic {index}.", "Okay.")
        bench.search("robotics")  # warm the FTS pages
        timings = []
        for _ in range(100):
            start = time.perf_counter()
            bench.search("robotics", 6)
            timings.append((time.perf_counter() - start) * 1000)
        ordered = sorted(timings)
        result = {"synthetic_sessions": args.sessions, "cross_session_checks": args.sessions * 3,
                  "failures": failures, "benchmark_records": args.records,
                  "search_ms": {"p50": round(statistics.median(timings), 3), "p90": round(ordered[89], 3),
                                "max": round(max(timings), 3)},
                  "additional_model_weights_bytes": 0,
                  "scope": "SQLite retrieval and deterministic learning; no live voice/model quality claim"}
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
