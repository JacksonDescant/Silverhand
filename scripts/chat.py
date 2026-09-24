"""Text chat with the persona (`make chat`).

Clean speech (what TTS would say) streams live. The parsed tags and the turn's timing print underneath.
Every turn is logged to data/metrics/brain-<profile>.jsonl for `make bench`.

Chat follows whichever brain the server has loaded, checked each turn. To compare brains on the same
conversation, restart the server with the other profile (`make server BRAIN=dense`) and keep chatting.
"""

import sys
from datetime import datetime
from pathlib import Path

from server.brain.client import BrainClient
from server.brain.prompt import NO_MEMORIES, ChangedContext, Conversation, describe_time, load_stable_prefix, part_of_day
from server.brain.tags import Event, TagParser, Text, describe
from server.config import load_config, profile_name_for, repo_path
from server.metrics.recorder import record

DIM, BOLD, CYAN, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[0m"


def brain_label(model: str) -> str:
    return f"{profile_name_for(model) or 'custom'} brain ({Path(model).name})"


def main() -> None:
    client = BrainClient()
    model = client.loaded_model()
    if not model:
        sys.exit("The brain server isn't running. Start it with `make server` in another terminal.")
    convo = Conversation(load_stable_prefix(repo_path(load_config()["persona"]["character_file"])))
    context = ChangedContext()
    print(f"{DIM}{brain_label(model)} · /reset starts over · /quit or ctrl-d exits{RESET}")

    while True:
        try:
            user = input(f"\n{BOLD}you ›{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/quit", "/exit"):
            break
        if user == "/reset":
            convo.reset()
            context.reset()
            print(f"{DIM}(conversation reset){RESET}")
            continue

        current = client.loaded_model()
        if not current:
            print(f"{DIM}  (brain server isn't up; start it, then say that again){RESET}")
            continue
        if current != model:
            model = current
            print(f"{DIM}  (switched to the {brain_label(model)}; the first reply rebuilds its cache and is slower){RESET}")

        now = datetime.now()
        fields = {"time": describe_time(now), "memories": NO_MEMORIES}
        messages = convo.prepare(user, context(fields, keys={"time": part_of_day(now)}))
        parser, raw, tags = TagParser(), [], []

        def show(events: list[Event]) -> None:
            for event in events:
                if isinstance(event, Text):
                    print(event.text, end="", flush=True)
                else:
                    tags.append(event)

        print(f"{CYAN}companion ›{RESET} ", end="", flush=True)
        completed = False
        try:
            for delta in client.stream(messages, model):
                raw.append(delta)
                show(parser.feed(delta))
            show(parser.flush())
            completed = True
        except KeyboardInterrupt:
            print(f"{DIM} (cut off){RESET}", end="")
        print()
        convo.commit("".join(raw))

        if tags:
            print(f"{DIM}  tags: {' '.join(describe(t) for t in tags)}{RESET}")
        if completed:
            s = client.last_stats
            print(
                f"{DIM}  ttft {s.ttft_ms:.0f} ms · {s.tokens_per_s:.0f} tok/s · "
                f"prompt {s.prompt_tokens} tok ({s.cached_tokens} cached) · reply {s.completion_tokens} tok{RESET}"
            )
            record(
                f"brain-{profile_name_for(model) or 'custom'}",
                {"llm_ttft": s.ttft_ms, "llm_total": s.total_ms},
                model=Path(model).name,
                prompt_tokens=s.prompt_tokens,
                cached_tokens=s.cached_tokens,
                completion_tokens=s.completion_tokens,
                tokens_per_s=round(s.tokens_per_s, 1),
            )


if __name__ == "__main__":
    main()
