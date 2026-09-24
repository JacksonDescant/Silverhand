.PHONY: setup server chat voice bench test check

setup:  ## install Python 3.12 + all server dependencies into .venv
	@command -v uv >/dev/null || { echo "uv not found: brew install uv"; exit 1; }
	uv sync
	@mkdir -p data/metrics

check:  ## print machine + environment facts
	uv run python scripts/check_env.py

server:  ## brain LLM server (mlx_vlm.server) — M1
	@echo "not implemented yet (M1)"; exit 1

chat:  ## text chat with the persona — M1
	@echo "not implemented yet (M1)"; exit 1

voice:  ## local voice loop — M2
	@echo "not implemented yet (M2)"; exit 1

bench:  ## p50/p90 latency per pipeline stage
	uv run python -m server.metrics.bench

test:
	uv run pytest -q
