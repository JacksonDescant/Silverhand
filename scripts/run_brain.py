"""Start the brain server (`make server`): mlx_vlm.server with the configured model and prefix caching.

Brain profiles (config.yaml `brain.profiles`) switch between the fast MoE and the dense model:
    make server                 # the configured default profile
    make server BRAIN=dense     # a specific profile
Or try any model without editing config.yaml:
    uv run python -m scripts.run_brain --model <repo or folder> [--draft <repo or folder>]

The model comes from models/ (see scripts/download_models.py). The prefix cache's disk tier stores prompt
KV tensors, which include conversation content, so it lives in data/ (private and git-ignored) and gets
wiped with the rest of the user's data.
"""

import argparse
import os
import sys

from server.brain.template_patch import ensure_cache_consistent_template
from server.config import brain_profile, load_config, local_model_path, models_dir, repo_path


def main() -> None:
    brain = load_config()["brain"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", help="brain profile from config.yaml (default: brain.profile)")
    parser.add_argument("--model", help="override the profile's model")
    parser.add_argument("--draft", help="override the profile's MTP drafter")
    opts = parser.parse_args()
    profile = brain_profile(opts.profile or None)
    opts.model = opts.model or profile["model"]
    opts.draft = opts.draft or (None if opts.model != profile["model"] else profile["draft_model"])
    model = local_model_path(opts.model)
    if not (model / "config.json").exists():
        sys.exit(f"{model} not found; run `make models` first")
    if brain["prefix_cache"]:
        print(f"chat template: {ensure_cache_consistent_template(model)}", flush=True)

    env = os.environ.copy()
    env.update(
        HF_HOME=str(models_dir() / ".hf-home"),
        MLX_VLM_CACHE_HOME=str(repo_path("data/mlx-vlm-cache")),
        MLX_VLM_ENABLE_THINKING="1" if brain["thinking"] else "0",
    )
    if brain["prefix_cache"]:
        env.update(
            APC_ENABLED="1",
            APC_DISK_PATH=str(repo_path("data/kv-cache")),
            APC_DISK_MAX_GB=str(brain.get("prefix_cache_disk_gb", 4)),
            APC_CHECKPOINT_INTERVAL_TOKENS=str(brain.get("prefix_cache_checkpoint_tokens", 2048)),
        )
    args = [sys.executable, "-m", "mlx_vlm.server", "--model", str(model), "--host", brain["host"], "--port", str(brain["port"])]
    if opts.draft:
        args += ["--draft-model", str(local_model_path(opts.draft)), "--draft-kind", "mtp"]
    print(f"brain [{profile['name']}]: {model.name}{' + drafter ' + opts.draft if opts.draft else ''} on http://{brain['host']}:{brain['port']} (prefix cache {'on' if brain['prefix_cache'] else 'off'})", flush=True)
    os.execve(sys.executable, args, env)


if __name__ == "__main__":
    main()
