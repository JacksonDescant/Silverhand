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
