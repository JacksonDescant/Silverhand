import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import voice_smoke
from server.config import load_config


def test_trial_settings_use_an_isolated_profile_and_are_saved(monkeypatch, tmp_path):
    cfg = deepcopy(load_config())
    report = tmp_path / "trial.json"
    monkeypatch.setattr(voice_smoke, "load_config", lambda: cfg)
    monkeypatch.setattr(voice_smoke, "ears", lambda: {"ears": None})
    monkeypatch.setattr(voice_smoke.omni, "configured", lambda: "qwen")
    replies = tmp_path / "replies"
    monkeypatch.setattr("sys.argv", ["voice-smoke", "--code-first", "10", "--report", str(report),
                                    "--reply-dir", str(replies)])

    async def fake_run():
        assert cfg["memory"]["user_id"] == "voice-smoke-synthetic"
        assert cfg["omni"]["qwen"]["code_first"] == 10
        return [], Path("test-session.jsonl")

    monkeypatch.setattr(voice_smoke, "run", fake_run)
    voice_smoke.main()
    saved = json.loads(report.read_text())
    assert saved["memory_profile"] == "voice-smoke-synthetic"
    assert saved["qwen"]["code_first"] == 10
    assert saved["reply_dir"] == str(replies)
    assert load_config()["omni"]["qwen"]["code_first"] == 6
    assert load_config()["memory"]["user_id"] == "local-user"


def test_invalid_initial_audio_size_is_rejected_before_model_loading(monkeypatch):
    monkeypatch.setattr("sys.argv", ["voice-smoke", "--code-first", "0"])
    with pytest.raises(SystemExit) as error:
        voice_smoke.main()
    assert error.value.code == 2
