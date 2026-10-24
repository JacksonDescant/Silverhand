"""Scripted A/B of the two models (`make omni-ab`): Qwen3-Omni against MiniCPM-o 4.5, each hearing, writing and
speaking on its own (server/voice/omni.py).

Each model runs in its own process (they never share memory) through the same pipeline as `make voice`, with the
voice smoke test's recorded lines (a real man's voice, data/voice-smoke/) played at real-time pace. Her reply to
the cat line is cut into by the next line, "what would you name it", 1.5 s after she starts: barge-in. "Why did you
say you hate cats earlier" checks whether she remembers what she said, and whether she pushes back.

Per reply it measures:
- voice-to-voice: end of their audio to her first audio, as in `make voice-smoke` (minus the browser's buffer).
- stalls: silences opened mid-reply because her next audio wasn't ready in time.
- word error: her audio transcribed back by Parakeet (so neither model grades itself) against what she wrote.
- length: words and sentences (the persona asks for a sentence or two).
Then one image question, outside the pipeline, as a readiness check for vision.

Writes data/omni-ab/<model>/reply-N.wav and summary.json, data/metrics/omni-ab-<model>.jsonl, a comparison table,
and data/omni-ab/blind.html: each turn's two replies in random order, to rate by ear.

    make omni-ab                  # both, one after the other, then the table and the blind page
    make omni-ab MODEL=qwen       # one model only (the table and page use the other's last results)
"""

import asyncio
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time

import numpy as np
import psutil
import soundfile as sf
import soxr
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.workers.runner import WorkerRunner

from scripts.voice_smoke import IN_RATE, USER_LINES, ReplyCapture, ScriptedUser, user_audio, wer
from server.config import repo_path
from server.metrics.recorder import record
from server.voice import minicpm, mlx_thread
from server.voice.omni import MODELS

OUT_DIR = repo_path("data/omni-ab")
CUT_IN = {1: 1.5}  # her reply to the cat line is cut into by "what would you name it" after 1.5 s
IMAGE = repo_path("docs/images/fidelity-clothes.jpg")  # any picture will do: can it see at all?
IMAGE_QUESTION = "What do you see here? Answer in a sentence."


def sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


async def converse(which: str) -> tuple[list[dict], list[dict]]:
    from server.voice.bot import build_stages

    os.environ["SILVERHAND_MODEL"] = which  # omni.configured()
    stages = build_stages()
    capture, results = ReplyCapture(), []
    user = ScriptedUser(user_audio(), capture, results, lines=USER_LINES, cut_in=CUT_IN)
    await stages.brain.warm_up()
    worker = PipelineWorker(
        stages.pipeline(user, capture),
        params=PipelineParams(audio_in_sample_rate=IN_RATE, audio_out_sample_rate=minicpm.SAMPLE_RATE, enable_metrics=True),
        idle_timeout_secs=None,
    )
    runner = WorkerRunner(handle_sigint=True)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    await user.done.wait()
    await asyncio.sleep(2)  # the last turn's session-log line
    await worker.cancel()
    await running
    return results, stages.brain.stats_log


def look(which: str) -> str:
    """One image question, outside the pipeline: can it see?"""
    if not IMAGE.exists():
        return "(no test image)"
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    from server.voice import omni

    model = omni.load(which)

    def ask() -> str:
        prompt = apply_chat_template(model._processor, model._model.config, IMAGE_QUESTION, num_images=1)
        return generate(model._model, model._processor, prompt, image=[str(IMAGE)], max_tokens=60, verbose=False).text

    try:
        return minicpm.clean_transcript(mlx_thread.run_sync(ask))
    except Exception as e:  # a readiness check: report it, don't lose the conversation results
        return f"(failed: {e})"


def run_one(which: str) -> None:
    import mlx.core as mx

    from server.voice.bot import ears

    results, stats = asyncio.run(converse(which))
    hear = ears()["ears"]
    out = OUT_DIR / which
    out.mkdir(parents=True, exist_ok=True)
    turns = []
    for i, r in enumerate(results):
        pcm = np.frombuffer(r["audio"], dtype=np.int16)
        turn = {"user": r["user"], "cut_in": r["cut_in"], "stats": stats[i] if i < len(stats) else {}}
        if r["first_audio"] is None or not len(pcm):
            turns.append({**turn, "said": "", "heard_back": ""})
            continue
        sf.write(out / f"reply-{i}.wav", pcm, r["rate"], subtype="PCM_16")
        x16 = soxr.resample(pcm.astype(np.float32) / 32768, r["rate"], IN_RATE).astype(np.float32)
        heard_back = mlx_thread.run_sync(hear, x16)[0].text
        turn.update(said=r["said"], heard_back=heard_back,
                    voice_to_voice_ms=round((r["first_audio"] - r["turn_start"]) * 1000),
                    stalls=len(r["stalls"]), longest_stall_ms=round(max(r["stalls"], default=0) * 1000),
                    audio_s=round(len(pcm) / r["rate"], 1), words=len(r["said"].split()), sentences=sentences(r["said"]),
                    word_error=round(wer(r["said"], heard_back), 3) if r["cut_in"] is None else None)
        record(f"omni-ab-{which}", {"voice_to_voice": turn["voice_to_voice_ms"]}, **turn["stats"])
        turns.append(turn)
    summary = {"model": which, "turns": turns, "image": {"question": IMAGE_QUESTION, "answer": look(which)},
               "peak_mlx_gb": round(mx.get_peak_memory() / 2**30, 1),
               "rss_gb": round(psutil.Process().memory_info().rss / 2**30, 1), "at": time.strftime("%Y-%m-%d %H:%M")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{which}: done, {out / 'summary.json'}")


def table(summaries: dict[str, dict]) -> None:
    def median(name: str, key: str) -> str:
        values = [t[key] for t in summaries[name]["turns"] if t.get(key) is not None]
        return f"{statistics.median(values):.0f}" if values else "-"

    rows = [
        ("voice-to-voice, median ms", lambda n: median(n, "voice_to_voice_ms")),
        ("voice-to-voice, max ms", lambda n: str(max((t.get("voice_to_voice_ms", 0) for t in summaries[n]["turns"]), default=0))),
        ("stalls mid-reply", lambda n: str(sum(t.get("stalls", 0) for t in summaries[n]["turns"]))),
        ("word error (speech vs text)", lambda n: f"{statistics.mean([t['word_error'] for t in summaries[n]['turns'] if t.get('word_error') is not None] or [0]):.1%}"),
        ("words per reply, median", lambda n: median(n, "words")),
        ("sentences per reply, median", lambda n: median(n, "sentences")),
        ("peak MLX memory GB", lambda n: str(summaries[n]["peak_mlx_gb"])),
    ]
    names = list(summaries)
    print("\n" + " | ".join(["", *names]))
    for label, value in rows:
        print(" | ".join([label, *(value(n) for n in names)]))
    for n in names:
        print(f"\n{n}:")
        for i, t in enumerate(summaries[n]["turns"]):
            cut = " (cut into)" if t["cut_in"] else ""
            print(f"  you › {t['user']}\n  her › {t['said']}{cut}\n       ({t.get('voice_to_voice_ms', '-')} ms, "
                  f"{t.get('stalls', '-')} stalls, heard back: {t['heard_back']!r})")
        print(f"  sees › {summaries[n]['image']['answer']}")


def blind_page(summaries: dict[str, dict]) -> None:
    """Each turn's two replies in random order. The ratings come out as JSON to paste back."""
    rng = random.Random()
    pairs = []
    for i, line in enumerate(USER_LINES):
        if all((OUT_DIR / n / f"reply-{i}.wav").exists() for n in summaries):
            order = rng.sample(list(summaries), 2)
            pairs.append({"turn": i, "line": line, "a": order[0], "b": order[1]})
    items = "\n".join(f"""
<section data-turn="{p['turn']}">
  <h2>{p['turn'] + 1}. They say: “{p['line']}”{' (they cut in after 1.5 s)' if CUT_IN.get(p['turn']) else ''}</h2>
  <div class="pair">
    <figure><figcaption>A</figcaption><audio controls preload="none" src="{p['a']}/reply-{p['turn']}.wav"></audio>
      <label>Sounds like a person <select name="a"><option></option>{''.join(f'<option>{k}</option>' for k in range(1, 6))}</select></label></figure>
    <figure><figcaption>B</figcaption><audio controls preload="none" src="{p['b']}/reply-{p['turn']}.wav"></audio>
      <label>Sounds like a person <select name="b"><option></option>{''.join(f'<option>{k}</option>' for k in range(1, 6))}</select></label></figure>
  </div>
  <p>Better flow and timing (ignore the voice itself):
    <label><input type="radio" name="flow{p['turn']}" value="a"> A</label>
    <label><input type="radio" name="flow{p['turn']}" value="b"> B</label>
    <label><input type="radio" name="flow{p['turn']}" value="same"> same</label></p>
</section>""" for p in pairs)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Omni blind test</title>
<style>
:root {{ --bg: #fbfaf8; --fg: #1d1c1a; --muted: #6b6862; --line: #e2dfd8; --accent: #2f5d8a; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #161514; --fg: #ecebe8; --muted: #a29e96; --line: #33312d; --accent: #8ab4de; }} }}
body {{ background: var(--bg); color: var(--fg); font: 16px/1.5 system-ui, sans-serif; max-width: 760px; margin: 0 auto; padding: 24px 16px; }}
h1 {{ font-size: 1.4rem; margin: 0 0 4px; }} h2 {{ font-size: 1rem; margin: 0 0 8px; }}
p.note {{ color: var(--muted); margin: 0 0 24px; }}
section {{ border-top: 1px solid var(--line); padding: 16px 0; }}
.pair {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }}
figure {{ margin: 0; }} figcaption {{ font-weight: 600; }} audio {{ width: 100%; }}
label {{ margin-right: 12px; color: var(--muted); }}
button {{ background: var(--accent); color: var(--bg); border: 0; border-radius: 6px; padding: 8px 14px; font: inherit; cursor: pointer; }}
textarea {{ width: 100%; height: 140px; margin-top: 12px; background: transparent; color: var(--fg); border: 1px solid var(--line); }}
</style></head><body>
<h1>Omni blind test</h1>
<p class="note">Two models answered the same recorded lines. Each pair is in random order. Rate each reply 1–5 for how much it
sounds like a person talking to you, and pick which one flows better. The voices differ by design (one can't clone a voice), so
judge the flow and timing on their own.</p>
{items}
<section><button id="done">Show my ratings</button>
<textarea id="out" readonly placeholder="Your ratings appear here: copy them back into the chat."></textarea></section>
<script>
const pairs = {json.dumps(pairs)};
document.getElementById('done').onclick = () => {{
  const out = pairs.map(p => {{
    const s = document.querySelector(`section[data-turn="${{p.turn}}"]`);
    const flow = (s.querySelector(`input[name="flow${{p.turn}}"]:checked`) || {{}}).value || null;
    return {{ turn: p.turn, [p.a]: s.querySelector('select[name="a"]').value || null,
              [p.b]: s.querySelector('select[name="b"]').value || null,
              better_flow: flow === 'a' ? p.a : flow === 'b' ? p.b : flow }};
  }});
  document.getElementById('out').value = JSON.stringify(out, null, 1);
}};
</script></body></html>
"""
    (OUT_DIR / "blind.html").write_text(page)
    print(f"\nblind test: {OUT_DIR / 'blind.html'}")


def main() -> None:
    which = sys.argv[1:] or list(MODELS)
    if len(which) == 1:
        run_one(which[0])
    else:
        for name in which:  # a process each, so their memory is measured (and freed) separately
            subprocess.run([sys.executable, "-m", "scripts.omni_ab", name], check=True)
    summaries = {n: json.loads((OUT_DIR / n / "summary.json").read_text()) for n in MODELS
                 if (OUT_DIR / n / "summary.json").exists()}
    table(summaries)
    if len(summaries) == 2:
        blind_page(summaries)


if __name__ == "__main__":
    main()
