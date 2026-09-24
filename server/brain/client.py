"""Streaming client for the brain server (mlx_vlm.server, OpenAI-compatible) with per-turn timing.

Sync methods serve the CLI tools (chat, persona check); async ones serve the voice pipeline.
"""

import time
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass

import httpx
from openai import AsyncOpenAI, OpenAI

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


class _StreamTimer:
    """Collects TurnStats from a stream of chat-completion chunks."""

    def __init__(self) -> None:
        self.stats = TurnStats()
        self._start = time.perf_counter()
        self._deltas = 0

    def text(self, chunk) -> str | None:
        if chunk.usage:
            self.stats.prompt_tokens = chunk.usage.prompt_tokens
            self.stats.completion_tokens = chunk.usage.completion_tokens
            details = chunk.usage.prompt_tokens_details
            self.stats.cached_tokens = (details.cached_tokens or 0) if details else 0
        text = chunk.choices[0].delta.content if chunk.choices else None
        if text:
            if self._deltas == 0:
                self.stats.ttft_ms = (time.perf_counter() - self._start) * 1000
            self._deltas += 1
        return text or None

    def finish(self) -> TurnStats:
        self.stats.total_ms = (time.perf_counter() - self._start) * 1000
        self.stats.completion_tokens = self.stats.completion_tokens or self._deltas
        return self.stats


class BrainClient:
    def __init__(self) -> None:
        brain = load_config()["brain"]
        self.base_url = f"http://{brain['host']}:{brain['port']}"
        self.sampling = {"temperature": brain["temperature"], "top_p": brain["top_p"]}
        self.top_k = brain["top_k"]
        self.max_tokens = brain["max_reply_tokens"]
        self._openai = OpenAI(base_url=f"{self.base_url}/v1", api_key="local")
        self._async_openai = AsyncOpenAI(base_url=f"{self.base_url}/v1", api_key="local")
        self.last_stats = TurnStats()

    def _reply_request(self, messages: list[dict], model: str) -> dict:
        return dict(
            model=model,
            messages=messages,
            max_tokens=self.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"enable_thinking": False, "top_k": self.top_k},
            **self.sampling,
        )

    def loaded_model(self) -> str | None:
        """The model the server has loaded, or None if the server isn't up."""
        try:
            return httpx.get(f"{self.base_url}/health", timeout=2).json().get("loaded_model")
        except httpx.HTTPError:
            return None

    async def aloaded_model(self) -> str | None:
        try:
            async with httpx.AsyncClient(timeout=2) as http:
                return (await http.get(f"{self.base_url}/health")).json().get("loaded_model")
        except httpx.HTTPError:
            return None

    def complete(self, messages: list[dict], model: str, max_tokens: int = 8) -> str:
        """Short deterministic completion, for classification-style side calls (not conversation turns)."""
        response = self._openai.chat.completions.create(
            model=model, messages=messages, temperature=0.0, max_tokens=max_tokens, extra_body={"enable_thinking": False}
        )
        return response.choices[0].message.content or ""

    async def acomplete(self, messages: list[dict], model: str, max_tokens: int = 1) -> str:
        response = await self._async_openai.chat.completions.create(
            model=model, messages=messages, temperature=0.0, max_tokens=max_tokens, extra_body={"enable_thinking": False}
        )
        return response.choices[0].message.content or ""

    def stream(self, messages: list[dict], model: str) -> Iterator[str]:
        """Yield reply text deltas. Timing and token counts land in self.last_stats when the stream ends."""
        timer = _StreamTimer()
        for chunk in self._openai.chat.completions.create(**self._reply_request(messages, model)):
            if text := timer.text(chunk):
                yield text
        self.last_stats = timer.finish()

    async def astream(self, messages: list[dict], model: str) -> AsyncIterator[str]:
        """Async version of stream(). Cancelling the consumer closes the request."""
        timer = _StreamTimer()
        response = await self._async_openai.chat.completions.create(**self._reply_request(messages, model))
        try:
            async for chunk in response:
                if text := timer.text(chunk):
                    yield text
        finally:
            await response.close()
        self.last_stats = timer.finish()
