import pytest

from server.config import brain_profile, load_config, profile_name_for


def test_config_has_every_layer():
    cfg = load_config()
    for section in ("brain", "stt", "turn", "tts", "memory", "transport", "persona", "metrics"):
        assert section in cfg, section


def test_private_data_stays_under_data_dir():
    mem = load_config()["memory"]
    assert mem["data_dir"].startswith("data/")
    assert mem["companion_db"].startswith("data/")


def test_brain_profiles():
    assert brain_profile()["name"] == load_config()["brain"]["profile"]
    dense = brain_profile("dense")
    assert dense["draft_model"] and dense["model"] != brain_profile("fast")["model"]
    assert profile_name_for("/x/models/" + dense["model"].split("/")[-1]) == "dense"
    with pytest.raises(ValueError):
        brain_profile("huge")
