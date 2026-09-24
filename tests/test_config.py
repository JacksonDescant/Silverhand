from server.config import load_config


def test_config_has_every_layer():
    cfg = load_config()
    for section in ("brain", "stt", "turn", "tts", "memory", "transport", "persona", "metrics"):
        assert section in cfg, section


def test_private_data_stays_under_data_dir():
    mem = load_config()["memory"]
    assert mem["data_dir"].startswith("data/")
    assert mem["companion_db"].startswith("data/")
