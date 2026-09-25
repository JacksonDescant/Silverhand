"""Download model weights into models/<repo-name>/ inside the repo, so nothing lands in ~/.cache.

Usage:
    uv run python -m scripts.download_models            # every configured model (brains, STT, TTS)
    uv run python -m scripts.download_models <repo-id>  # any specific repo
"""

import os
import sys

from server.brain.template_patch import ensure_cache_consistent_template
from server.config import load_config, models_dir

# Keep Hugging Face's own caches (xet chunks, tokens, locks) inside the repo too.
os.environ.setdefault("HF_HOME", str(models_dir() / ".hf-home"))

from huggingface_hub import snapshot_download  # noqa: E402 — must follow HF_HOME


def default_repos() -> list[str]:
    cfg = load_config()
    repos = []
    for profile in cfg["brain"]["profiles"].values():
        repos += [repo for repo in (profile["model"], profile.get("draft_model")) if repo]
    repos += [cfg["stt"]["model"], cfg["tts"]["voice_design_model"]] + [e["model"] for e in cfg["tts"]["engines"].values()]
    return repos


def download(repo_id: str) -> None:
    target = models_dir() / repo_id.split("/")[-1]
    print(f"{repo_id} -> {target}", flush=True)
    snapshot_download(repo_id, local_dir=target)
    size_gb = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 1e9
    print(f"done: {size_gb:.1f} GB in {target}", flush=True)
    print(f"chat template: {ensure_cache_consistent_template(target)}", flush=True)


if __name__ == "__main__":
    for repo in sys.argv[1:] or default_repos():
        download(repo)
