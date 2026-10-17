"""Load server/config.yaml. Every module reads settings through here — no hardcoded model IDs."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "server" / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def repo_path(relative: str) -> Path:
    """Resolve a config path (e.g. 'data/mem0') against the repo root."""
    return REPO_ROOT / relative


def brain_profile(name: str | None = None) -> dict[str, Any]:
    """The brain profile to run: `name`, else the configured default. Includes its name under "name"."""
    brain = load_config()["brain"]
    name = name or brain["profile"]
    if name not in brain["profiles"]:
        raise ValueError(f"unknown brain profile {name!r}; choose from {', '.join(brain['profiles'])}")
    return {"name": name, **brain["profiles"][name]}


def profile_name_for(model_path: str) -> str | None:
    """Which profile a loaded model path belongs to, for display."""
    for name, profile in load_config()["brain"]["profiles"].items():
        if Path(model_path).name == Path(profile["model"]).name:
            return name
    return None


def models_dir() -> Path:
    return repo_path(load_config()["paths"]["models_dir"])


def local_model_path(repo_id: str) -> Path:
    """Where scripts/download_models.py puts a Hugging Face repo."""
    return models_dir() / repo_id.split("/")[-1]


def senses_model_dir() -> Path:
    """The MLX conversion of the senses model, made by scripts/download_models.py."""
    senses = load_config()["senses"]
    return models_dir() / f"{senses['model'].split('/')[-1]}-mlx-{senses['bits']}bit"
