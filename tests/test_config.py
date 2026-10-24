import pytest

from server.config import load_config, models_dir, senses_model_dir
from server.voice import omni


def test_config_has_every_layer():
    cfg = load_config()
    for section in ("omni", "turn", "senses", "memory", "transport", "persona", "metrics"):
        assert section in cfg, section


def test_private_data_stays_under_data_dir():
    mem = load_config()["memory"]
    assert mem["data_dir"].startswith("data/")
    assert mem["companion_db"].startswith("data/")


def test_the_model_is_qwen_unless_asked_for_another(monkeypatch):
    monkeypatch.delenv("SILVERHAND_MODEL", raising=False)
    assert load_config()["omni"]["model"] == "qwen" == omni.configured()
    monkeypatch.setenv("SILVERHAND_MODEL", "minicpm")
    assert omni.configured() == "minicpm"
    monkeypatch.setenv("SILVERHAND_MODEL", "gemma")
    with pytest.raises(SystemExit):
        omni.configured()


def test_senses_model_is_the_local_mlx_conversion():
    bits = load_config()["senses"]["bits"]
    assert senses_model_dir() == models_dir() / f"MiniCPM-o-4_5-mlx-{bits}bit"
