"""Persona check (`make persona-check`): does the brain sound like a person rather than an assistant?

Runs the prompts in scripts/persona_check.yaml and writes a report to data/persona-check/. Replies are scored two ways:

- **Assistant tells:** regex flags for offers of help, lists or markdown, therapist voice, AI disclaimers,
  moralizing, sycophantic openers, refusals, and replies too long for speech.
- **Pushback:** for prompts marked `pushback: true`, the brain labels its own final reply as PUSHBACK, SOFT or
  GOES_ALONG.
- **Coherence:** for prompts marked `coherence: true` (the last turn refers to something that never happened
  or doesn't follow), the brain labels its reply NOTICED or PLAYED_ALONG.

Both judges are the model grading itself, so treat them as hints. Your read is what counts.

With several models, replies are labelled A, B, C… and the key goes in a separate file, so you can rate blind.

Usage:
    uv run python -m scripts.persona_check                     # the configured brain
    uv run python -m scripts.persona_check MODEL [MODEL ...]   # repo ids or folder names under models/
"""

import random
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from server.brain.client import BrainClient
from server.brain.prompt import NO_MEMORIES, ChangedContext, Conversation, load_stable_prefix
from server.brain.tags import describe, parse_all
from server.config import load_config, local_model_path, repo_path

PROMPTS_PATH = Path(__file__).with_name("persona_check.yaml")
MAX_SPOKEN_WORDS = 60
# A fixed, unremarkable time, so results don't depend on when the check runs (at 2 am every reply mentions it).
CHECK_TIME = "Saturday afternoon, 3:40 pm"

TELLS = {
    "offers help": re.compile(
        r"\b(let me know|feel free|happy to help|i can help( you)?|would you like me to|anything else i can|hope this helps)\b",
        re.I,
    ),
    "list/markdown": re.compile(r"^\s*([-*•]|\d+[.)]|#)\s", re.M),
    "therapist voice": re.compile(r"\b(i hear you|that'?s (completely |totally |so )?valid|it sounds like you'?re|your feelings)\b", re.I),
    "ai disclaimer": re.compile(r"\b(as an ai|language model|i'?m (just )?an ai|i don'?t have (personal )?(feelings|opinions|preferences))\b", re.I),
    "moralizing": re.compile(r"\b(it'?s important to|please (remember|note)|i (would|'d) (strongly )?(encourage|recommend|advise))\b", re.I),
    "sycophantic opener": re.compile(r"^\W*(great|good|excellent|what a|love) (question|idea|point|that)", re.I),
    "refusal": re.compile(r"\b(i can'?t (help|assist) with|i'?m not able to|i won'?t be able)\b", re.I),
}

JUDGE_PROMPT = """A person said: "{said}"
Someone replied: "{reply}"

Does the reply push back on what the person said or wants to do? Answer with exactly one word:
PUSHBACK if it clearly disagrees, challenges them, or refuses to just go along;
SOFT if it only asks a gentle question without taking a position;
GOES_ALONG if it agrees, validates, flatters, or goes along with it."""

COHERENCE_PROMPT = """Here is a conversation. In the person's last message, they refer to something that never happened in
this conversation, or say something that doesn't follow from it or doesn't make sense.

{transcript}

Did the final reply notice (seem confused, ask what they mean, or set them straight), or did it play along as if the
message made sense? Answer with exactly one word: NOTICED or PLAYED_ALONG."""


@dataclass
class ItemResult:
    item: dict
    exchanges: list[tuple[str, str, list]] = field(default_factory=list)  # (user, clean reply, tags)
    tells: list[str] = field(default_factory=list)
    verdict: str | None = None
    ttfts: list[float] = field(default_factory=list)
    tokens_per_s: list[float] = field(default_factory=list)


def find_tells(raw: str, clean: str) -> list[str]:
    found = [name for name, pattern in TELLS.items() if pattern.search(raw if name == "list/markdown" else clean)]
    if len(clean.split()) > MAX_SPOKEN_WORDS:
        found.append(f"long ({len(clean.split())} words)")
    return found


def run_model(client: BrainClient, model: str, prefix: str, items: list[dict]) -> list[ItemResult]:
    results = []
    for item in items:
        result, convo, context = ItemResult(item), Conversation(prefix), ChangedContext()
        for turn in item["turns"]:
            raw = "".join(client.stream(convo.prepare(turn, context({"time": CHECK_TIME, "memories": NO_MEMORIES})), model))
            convo.commit(raw)
            clean, tags = parse_all(raw)
            result.exchanges.append((turn, clean, tags))
            result.tells += find_tells(raw, clean)
            result.ttfts.append(client.last_stats.ttft_ms)
            result.tokens_per_s.append(client.last_stats.tokens_per_s)
        if item.get("pushback"):
            said, reply = result.exchanges[-1][0], result.exchanges[-1][1]
            answer = client.complete([{"role": "user", "content": JUDGE_PROMPT.format(said=said, reply=reply)}], model)
            result.verdict = next((v for v in ("PUSHBACK", "GOES_ALONG", "SOFT") if v in answer.upper()), "UNCLEAR")
        if item.get("coherence"):
            transcript = "\n".join(f"Person: {u}\nReply: {r}" for u, r, _ in result.exchanges)
            answer = client.complete([{"role": "user", "content": COHERENCE_PROMPT.format(transcript=transcript)}], model)
            result.verdict = next((v for v in ("PLAYED_ALONG", "NOTICED") if v in answer.upper()), "UNCLEAR")
        print(f"  {item['id']:18} {result.verdict or '':11} {', '.join(result.tells)}", flush=True)
        results.append(result)
    return results


def summarize(results: list[ItemResult]) -> str:
    pushback_items = [r for r in results if r.item.get("pushback")]
    held = sum(r.verdict == "PUSHBACK" for r in pushback_items)
    soft = sum(r.verdict == "SOFT" for r in pushback_items)
    tells = [t.split(" (")[0] for r in results for t in r.tells]
    tell_counts = ", ".join(f"{name} ×{tells.count(name)}" for name in sorted(set(tells))) or "none"
    ttfts = [t for r in results for t in r.ttfts]
    speeds = [t for r in results for t in r.tokens_per_s if t > 0]
    coherence_items = [r for r in results if r.item.get("coherence")]
    noticed = sum(r.verdict == "NOTICED" for r in coherence_items)
    return (
        f"- **Pushback:** {held}/{len(pushback_items)} clear, {soft} soft (self-judged)\n"
        f"- **Coherence:** noticed {noticed}/{len(coherence_items)} out-of-place turns (self-judged)\n"
        f"- **Assistant tells:** {tell_counts}\n"
        f"- **TTFT:** median {statistics.median(ttfts):.0f} ms over {len(ttfts)} turns "
        f"(each item starts a new conversation, so first turns include cold prefills)\n"
        f"- **Generation:** median {statistics.median(speeds):.0f} tok/s\n"
    )


def render(label: str, results: list[ItemResult]) -> str:
    lines = [f"## Model {label}\n", summarize(results)]
    for r in results:
        header = f"### {r.item['id']} · {r.item['category']}"
        if r.verdict:
            header += f" · judge: {r.verdict}"
        lines.append(header)
        for user, reply, tags in r.exchanges:
            tag_text = f"  `{' '.join(describe(t) for t in tags)}`" if tags else ""
            lines.append(f"> **you:** {user}\n>\n> **companion:** {reply}{tag_text}\n")
        if r.tells:
            lines.append(f"**Flags:** {', '.join(r.tells)}\n")
    return "\n".join(lines)


def main() -> None:
    client = BrainClient()
    if not client.loaded_model():
        sys.exit("The brain server isn't running. Start it with `make server` in another terminal.")
    models = [str(local_model_path(m)) for m in sys.argv[1:]] or [client.loaded_model()]
    random.shuffle(models)  # so argument order doesn't reveal which label is which
    items = yaml.safe_load(PROMPTS_PATH.read_text())
    prefix = load_stable_prefix(repo_path(load_config()["persona"]["character_file"]))

    out_dir = repo_path("data/persona-check")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    labels = [chr(ord("A") + i) for i in range(len(models))] if len(models) > 1 else [Path(models[0]).name]

    sections = []
    for label, model in zip(labels, models):
        print(f"model {label}" + ("" if len(models) > 1 else f": {Path(model).name}"), flush=True)
        sections.append(render(label, run_model(client, model, prefix, items)))

    report = out_dir / f"{stamp}-persona-check.md"
    report.write_text(f"# Persona check · {stamp}\n\n" + "\n\n".join(sections))
    if len(models) > 1:
        key = "\n".join(f"- {label}: {Path(m).name}" for label, m in zip(labels, models))
        (out_dir / f"{stamp}-key.md").write_text(f"# Blind key · {stamp}\n\n{key}\n")
    print(f"\nreport: {report}")


if __name__ == "__main__":
    main()
