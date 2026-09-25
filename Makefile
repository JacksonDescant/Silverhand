.PHONY: setup models server chat voice voice-smoke voice-candidates voice-audition voice-pick tts-bakeoff bench persona-check test check

# Keep every download inside the repo: model weights, Hugging Face caches, and uv's managed Python.
# (uv's package cache is set in pyproject.toml.)
export HF_HOME := $(CURDIR)/models/.hf-home
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.uv/python

setup:  ## install Python 3.12 + all server dependencies into .venv
	@command -v uv >/dev/null || { echo "uv not found: brew install uv"; exit 1; }
	uv sync
	@mkdir -p data/metrics models

models:  ## download every configured model (brains, STT, TTS) into models/
	uv run python -m scripts.download_models

check:  ## print machine + environment facts
	uv run python scripts/check_env.py

server:  ## brain LLM server; leave it running in its own terminal. BRAIN=fast|dense picks the profile
	uv run python -m scripts.run_brain $(if $(BRAIN),--profile $(BRAIN))

chat:  ## text chat with the persona (needs `make server` running)
	uv run python -m scripts.chat

voice:  ## voice loop: talk to her in Chrome at http://localhost:7860 (needs `make server` running)
	uv run python -m server.voice.bot

voice-smoke:  ## scripted voice test: synthesized user speech in, her replies measured and transcribed
	uv run python -m scripts.voice_smoke

voice-candidates:  ## render early-20s female voice candidates from persona/voice/design.yaml into data/voice-candidates/
	uv run python -m scripts.design_voice candidates

voice-audition:  ## re-voice the existing candidates through the current TTS engine
	uv run python -m scripts.design_voice audition

voice-pick:  ## list candidates, or choose one: make voice-pick NAME=soft-warm-1
	uv run python -m scripts.design_voice pick $(NAME)

tts-bakeoff:  ## the same lines in her voice through every candidate TTS engine, for blind listening
	uv run python -m scripts.tts_bakeoff

persona-check:  ## scripted prompts that test for assistant habits and willingness to disagree
	uv run python -m scripts.persona_check

bench:  ## p50/p90 latency per pipeline stage
	uv run python -m server.metrics.bench

test:
	uv run pytest -q
