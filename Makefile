.PHONY: setup models server chat voice voice-smoke livekit headset body-smoke csharp bench persona-check test check

# Keep every download inside the repo: model weights, Hugging Face caches, and uv's managed Python.
# (uv's package cache is set in pyproject.toml.)
export HF_HOME := $(CURDIR)/models/.hf-home
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.uv/python
# This Mac's address on the LAN (the default route's interface): what the headset dials. Same as server/voice/bot.py.
LAN_IP = $(shell python3 -c 'import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("10.255.255.255", 1)); print(s.getsockname()[0])')

setup:  ## install Python 3.12 + all server dependencies into .venv
	@command -v uv >/dev/null || { echo "uv not found: brew install uv"; exit 1; }
	uv sync
	@mkdir -p data/metrics models

models:  ## download every configured model (brains, MiniCPM-o senses) into models/
	uv run python -m scripts.download_models

check:  ## print machine + environment facts
	uv run python -m scripts.check_env

server:  ## brain LLM server; leave it running in its own terminal. BRAIN=fast|dense picks the profile
	uv run python -m scripts.run_brain $(if $(BRAIN),--profile $(BRAIN))

chat:  ## text chat with the persona (needs `make server` running)
	uv run python -m scripts.chat

voice:  ## voice loop: talk to her in Chrome at http://localhost:7860 (needs `make server` running)
	uv run python -m server.voice.bot

livekit:  ## the LiveKit server for the headset (dev keys, LAN only); leave it running in its own terminal
	@command -v livekit-server >/dev/null || { echo "livekit-server not found: brew install livekit"; exit 1; }
	livekit-server --dev --bind 0.0.0.0 --node-ip $(LAN_IP)

headset:  ## voice loop reachable from the Quest over LiveKit (needs `make server` and `make livekit`); Chrome still works
	uv run python -m server.voice.bot --headset

body-smoke:  ## fake headset over LiveKit: room + poses + recorded speech in; checks her audio, intents and timing
	uv run python -m scripts.body_smoke

csharp:  ## regenerate the Unity client's protocol classes from server/protocol/messages.py
	uv run python -m scripts.gen_csharp

voice-smoke:  ## scripted voice test: recorded user speech in; her replies timed, checked for stalls, transcribed back
	uv run python -m scripts.voice_smoke

persona-check:  ## scripted prompts that test for assistant habits and willingness to disagree
	uv run python -m scripts.persona_check

bench:  ## p50/p90 latency per pipeline stage
	uv run python -m server.metrics.bench

test:
	uv run pytest -q
