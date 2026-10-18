"""What she costs the headset (`make quest-perf`, docs/avatar-fidelity.md).

    make quest-perf SECS=90 LABEL=baseline

Start it, then put the headset on with the app running: it waits for the headset to wake (up to --wait seconds),
then measures for --secs. Look at her and talk to her, then look away from her for the last quarter or so. It reads the app's PerfMeter lines (one every 2 s) from the headset's Unity log over adb and
prints the frame rate and per-frame GPU and CPU time, split by whether she was in view. The budget at 72 Hz is
13.9 ms a frame; what's left of it on the GPU is what better skin, eyes and hair can spend.
Each run is appended to data/metrics/quest-perf.jsonl.
"""

import argparse
import json
import re
import statistics
import subprocess
import time

from server.config import REPO_ROOT

PERF = re.compile(r"\[Silverhand\] perf (fps=.*)")
SETUP = re.compile(r"\[Silverhand\] perf setup: (.*)")
BUDGET_MS = 1000 / 72


def unity_log() -> list[str]:
    return subprocess.run(["adb", "logcat", "-d", "-s", "Unity"], capture_output=True, text=True, check=True).stdout.splitlines()


def summary(rows: list[dict]) -> dict:
    if not rows:
        return {"windows": 0}

    def med(key):
        values = [r[key] for r in rows if r[key] >= 0]
        return round(statistics.median(values), 2) if values else None

    gpu = sorted(r["gpu_ms"] for r in rows if r["gpu_ms"] >= 0)
    return {
        "windows": len(rows),
        "fps": med("fps"),
        "fps_min": round(min(r["fps_min"] for r in rows), 1),
        "gpu_ms": med("gpu_ms"),
        "gpu_ms_p90": round(gpu[int(0.9 * (len(gpu) - 1))], 2) if gpu else None,
        "cpu_ms": med("cpu_ms"),
        "gpu_util": med("gpu_util"),
        "cpu_util": med("cpu_util"),
        "dropped": max(r["dropped"] for r in rows),
        "distance_m": med("her_dist"),
        "speaking": round(statistics.mean(r["speaking"] for r in rows), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--secs", type=float, default=90)
    parser.add_argument("--label", default="")
    parser.add_argument("--wait", type=float, default=900, help="seconds to wait for the headset to be put on")
    args = parser.parse_args()

    subprocess.run(["adb", "logcat", "-c"], check=True)
    print("waiting for the headset to be put on (the app's perf lines)...", flush=True)
    give_up = time.time() + args.wait
    while not any(PERF.search(line) for line in unity_log()):
        if time.time() > give_up:
            raise SystemExit(f"no perf lines in {args.wait:.0f} s: is the app running? (make quest-run)")
        time.sleep(2)
    print(f"measuring for {args.secs:.0f} s: look at her and talk, then look away for the last quarter", flush=True)
    end = time.time() + args.secs
    while (left := end - time.time()) > 0:
        time.sleep(min(10, left))
        print(f"  {max(0, end - time.time()):.0f} s left", flush=True)

    rows, setup = [], None
    for line in unity_log():
        if m := SETUP.search(line):
            setup = m.group(1)
        if m := PERF.search(line):
            fields = dict(pair.split("=") for pair in m.group(1).split())
            rows.append({k: float(v) for k, v in fields.items()})
    if not rows:
        raise SystemExit("no perf lines: is the app running in the headset, and was the headset on? (make quest-run)")
    seen = [r for r in rows if r["her_visible"] >= 0.5]
    away = [r for r in rows if r["her_visible"] < 0.5]
    result = {"label": args.label, "time": time.strftime("%Y-%m-%d %H:%M"), "setup": setup,
              "in_view": summary(seen), "out_of_view": summary(away)}

    print(f"\n{setup or 'no perf setup line (logged every 30 s)'}")
    for name, part in (("her in view", result["in_view"]), ("her out of view", result["out_of_view"])):
        if not part["windows"]:
            print(f"{name}: no samples")
            continue
        print(f"{name} ({part['windows'] * 2} s, {part['distance_m']} m, talking {part['speaking']:.0%}): "
              f"{part['fps']} fps (worst frame {part['fps_min']}), GPU {part['gpu_ms']} ms (p90 {part['gpu_ms_p90']}), "
              f"CPU {part['cpu_ms']} ms, GPU load {part['gpu_util']}, CPU load {part['cpu_util']}, dropped {part['dropped']:.0f}")
    if (gpu := result["in_view"].get("gpu_ms")) is not None:
        print(f"GPU headroom with her in view: {BUDGET_MS - gpu:.1f} ms of {BUDGET_MS:.1f}")
    if result["in_view"].get("gpu_ms") is not None and result["out_of_view"].get("gpu_ms") is not None:
        print(f"her own GPU cost: ~{result['in_view']['gpu_ms'] - result['out_of_view']['gpu_ms']:.1f} ms")

    out = REPO_ROOT / "data" / "metrics" / "quest-perf.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
