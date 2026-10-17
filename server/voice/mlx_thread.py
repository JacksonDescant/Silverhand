"""One thread for every MLX call in the voice process (MiniCPM-o's hearing and speech).

MLX isn't safe to drive from several threads at once, and asyncio.to_thread may run each call on a different
thread. So everything MLX in this process goes through one single-worker executor. Hearing runs at the end of
the user's turn and speech runs while she replies, so they rarely wait on each other.
"""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, TypeVar

T = TypeVar("T")


@lru_cache(maxsize=1)
def executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


def run_sync(fn: Callable[..., T], *args: Any) -> T:
    """Run on the MLX thread and wait (for loading models at startup)."""
    return executor().submit(fn, *args).result()


async def run(fn: Callable[..., T], *args: Any) -> T:
    """Run on the MLX thread without blocking the event loop."""
    return await asyncio.get_running_loop().run_in_executor(executor(), fn, *args)


def _tick() -> None:
    import mlx.core as mx

    mx.eval(mx.ones((256, 256)) @ mx.ones((256, 256)))


async def keep_gpu_warm(stop: asyncio.Event, every_s: float = 0.1) -> None:
    """Keep the GPU from clocking down until `stop` is set.

    After 15–30 s idle, the brain's first token took ~350–400 ms instead of ~130 ms (measured 2026-09-24).
    While the user is talking, nothing else touches the GPU, so a trivial matmul every 100 ms keeps it awake.
    """
    while not stop.is_set():
        await run(_tick)
        try:
            await asyncio.wait_for(stop.wait(), every_s)
        except TimeoutError:
            pass
