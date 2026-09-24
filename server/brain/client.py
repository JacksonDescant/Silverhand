"""Streaming client for the brain server (mlx_vlm.server, OpenAI-compatible) with per-turn timing."""

import time
from collections.abc import Iterator
from dataclasses import dataclass

import httpx
from openai import OpenAI

from server.config import load_config


@dataclass
class TurnStats:
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0

    @property
    def tokens_per_s(self) -> float:
        gen_s = (self.total_ms - self.ttft_ms) / 1000
        return (self.completion_tokens - 1) / gen_s if gen_s > 0 and self.completion_tokens > 1 else 0.0


class BrainClient:
    def __init__(self) -> None:
        brain = load_config()["brain"]
        self.base_url = f"http://{brain['host']}:{brain['port']}"
        self.sampling = {"temperature": brain["temperature"], "top_p": brain["top_p"]}
        self.top_k = brain["top_k"]
        self.max_tokens = brain["max_reply_tokens"]
        self._openai = OpenAI(base_url=f"{self.base_url}/v1", api_key="local")
        self.last_stats = TurnStats()

    def loaded_model(self) -> str | None:
        """The model the server has loaded, or None if the server isn't up."""
        try:
            return httpx.get(f"{self.base_url}/health", timeout=2).json().get("loaded_model")
        except httpx.HTTPError:
            return None

    def complete(self, messages: list[dict], model: str, max_tokens: int = 8) -> str:
        """Short deterministic completion, for classification-style side calls (not conversation turns)."""
        response = self._openai.chat.completions.create(
            model=model, messages=messages, temperature=0.0, max_tokens=max_tokens, extra_body={"enable_thinking": False}
        )
        return response.choices[0].message.content or ""

    def stream(self, messages: list[dict], model: str) -> Iterator[str]:
        """Yield reply text deltas. Timing and token counts land in self.last_stats when the stream ends."""
        stats = TurnStats()
        start = time.perf_counter()
        response = self._openai.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=self.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"enable_thinking": False, "top_k": self.top_k},
            **self.sampling,
        )
        deltas = 0
        for chunk in response:
            if chunk.usage:
                stats.prompt_tokens = chunk.usage.prompt_tokens
                stats.completion_tokens = chunk.usage.completion_tokens
                details = chunk.usage.prompt_tokens_details
                stats.cached_tokens = (details.cached_tokens or 0) if details else 0
            if not chunk.choices:
                continue
            text = chunk.choices[0].delta.content
            if text:
                if deltas == 0:
                    stats.ttft_ms = (time.perf_counter() - start) * 1000
                deltas += 1
                yield text
        stats.total_ms = (time.perf_counter() - start) * 1000
        stats.completion_tokens = stats.completion_tokens or deltas
        self.last_stats = stats
