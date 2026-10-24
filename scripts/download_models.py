"""Download model weights into models/<repo-name>/ inside the repo, so nothing lands in ~/.cache.

Usage:
    uv run python -m scripts.download_models            # every configured model (brains, senses, Parakeet, lips)
    uv run python -m scripts.download_models <repo-id>  # any specific repo

The senses model (MiniCPM-o) is converted to MLX at the configured bit width. The mlx-community conversions
dropped its speech weights. The original download is only needed for the conversion and is removed afterwards.
"""

import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

from server.brain.template_patch import ensure_cache_consistent_template
from server.config import load_config, local_model_path, models_dir, repo_path, senses_model_dir

# Keep Hugging Face's own caches (xet chunks, tokens, locks) inside the repo too.
os.environ.setdefault("HF_HOME", str(models_dir() / ".hf-home"))

from huggingface_hub import snapshot_download  # noqa: E402 — must follow HF_HOME

SENSES_SKIP = ["*.mp4", "*.png", "assets/token2wav/*"]  # demo media; the PyTorch codec (the MLX one is separate)


def download(repo_id: str, **kwargs) -> None:
    target = local_model_path(repo_id)
    print(f"{repo_id} -> {target}", flush=True)
    snapshot_download(repo_id, local_dir=target, **kwargs)
    size_gb = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 1e9
    print(f"done: {size_gb:.1f} GB in {target}", flush=True)


def brain(repo_id: str) -> None:
    download(repo_id)
    print(f"chat template: {ensure_cache_consistent_template(local_model_path(repo_id))}", flush=True)


def senses() -> None:
    cfg = load_config()["senses"]
    for repo in (cfg["codec"], cfg["speech_tokenizer"]):
        download(repo)
    target = senses_model_dir()
    if target.exists():
        print(f"{target} already converted", flush=True)
        return
    download(cfg["model"], ignore_patterns=SENSES_SKIP)
    source = local_model_path(cfg["model"])
    subprocess.run([sys.executable, "-m", "mlx_vlm.convert", "--hf-path", str(source), "--mlx-path", str(target),
                    "-q", "--q-bits", str(cfg["bits"])], check=True)
    shutil.rmtree(source)
    print(f"converted to {cfg['bits']}-bit MLX: {target}", flush=True)


def affect() -> None:
    """audeering's arousal/valence model, published as an ONNX export on Zenodo (not on Hugging Face)."""
    tone = load_config()["senses"]["tone"]
    target = repo_path(tone["affect_model"])
    if (target / "model.onnx").exists():
        print(f"{target} already downloaded", flush=True)
        return
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "model.zip"
    print(f"{tone['affect_url']} -> {target} (610 MB; Zenodo can be slow)", flush=True)
    urllib.request.urlretrieve(tone["affect_url"], archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(target)
    archive.unlink()
    print(f"done: {target}", flush=True)


def lips() -> None:
    """The phoneme recogniser her lips are timed by (server/voice/mouth.py), exported to ONNX so the server needs no
    PyTorch. The export runs in a throwaway environment with PyTorch (scripts/export_mouth_model.py)."""
    repo = load_config()["senses"]["mouth"]["model"]
    target = local_model_path(repo)
    if (target / "model.onnx").exists():
        print(f"{target}/model.onnx already exported", flush=True)
        return
    download(repo, allow_patterns=["model.safetensors", "*.json"])
    subprocess.run(["uv", "run", "--no-project", "--with", "torch", "--with", "transformers", "--with", "onnx",
                    "--with", "onnxscript", "python", str(repo_path("scripts/export_mouth_model.py")), str(target)],
                   check=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for repo in sys.argv[1:]:
            download(repo)
    else:
        for profile in load_config()["brain"]["profiles"].values():
            for repo in (profile["model"], profile.get("draft_model")):
                if repo:
                    brain(repo)
        senses()
        download(load_config()["omni"]["qwen"]["model"])
        download(load_config()["senses"]["hearing"]["parakeet"]["model"])
        affect()
        lips()
