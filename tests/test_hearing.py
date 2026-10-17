import asyncio

import numpy as np

from server.voice import minicpm
from server.voice.hearing import UNCLEAR_MARKER, Hearing


def transcripts(hearing: Hearing, pcm: bytes) -> list[str]:
    async def run():
        return [f.text async for f in hearing.run_stt(pcm)]

    async def no_metrics(*args, **kwargs):
        return None

    hearing.start_processing_metrics = hearing.stop_processing_metrics = no_metrics
    return asyncio.run(run())


def ears_saying(text: str, confidence: float, sound: str | None = None):
    def hear(audio: np.ndarray):
        assert audio.dtype == np.float32 and abs(audio).max() <= 1.0
        return minicpm.Heard(text, confidence), sound

    return hear


PCM = (np.sin(np.linspace(0, 400, 16000)) * 8000).astype(np.int16).tobytes()


def test_either_engine_feeds_the_same_transcript(monkeypatch):
    from server.voice import mlx_thread

    async def inline(fn, *args):
        return fn(*args)

    monkeypatch.setattr(mlx_thread, "run", inline)
    sure = Hearing(ears=ears_saying("come sit with me", 0.93), engine="test", unclear_below=0.5)
    assert transcripts(sure, PCM) == ["come sit with me"]
    unsure = Hearing(ears=ears_saying("purple vacuum", 0.3), engine="test", unclear_below=0.5)
    assert transcripts(unsure, PCM) == [UNCLEAR_MARKER + "purple vacuum"]
    laughing = Hearing(ears=ears_saying("no way", 0.9, sound="laughing"), engine="test", unclear_below=0.5)
    assert transcripts(laughing, PCM) == ["(laughing) no way"]
    assert transcripts(Hearing(ears=ears_saying("", 1.0), engine="test", unclear_below=0.5), PCM) == []
