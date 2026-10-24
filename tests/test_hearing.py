import asyncio

import numpy as np

from server.voice import minicpm, mlx_thread
from server.voice.hearing import Hearing

PCM = (np.sin(np.linspace(0, 400, 16000)) * 8000).astype(np.int16).tobytes()


async def inline(fn, *args):
    return fn(*args)


def hearing_saying(monkeypatch, text: str, confidence: float = 0.9) -> Hearing:
    monkeypatch.setattr(mlx_thread, "run", inline)

    def hear(audio: np.ndarray) -> minicpm.Heard:
        assert audio.dtype == np.float32 and abs(audio).max() <= 1.0
        return minicpm.Heard(text, confidence)

    hearing = Hearing(ears=hear, engine="test")

    async def no_metrics(*args, **kwargs):
        return None

    hearing.start_processing_metrics = hearing.stop_processing_metrics = no_metrics
    return hearing


def transcripts(hearing: Hearing, *pcms: bytes) -> list[str]:
    async def run():
        return [f.text for pcm in pcms async for f in hearing.run_stt(pcm)]

    return asyncio.run(run())


def test_the_audio_of_a_turn_is_kept_for_the_model_and_the_transcript_goes_on(monkeypatch):
    hearing = hearing_saying(monkeypatch, "what would you name it", confidence=0.2)
    assert transcripts(hearing, PCM, PCM) == ["what would you name it"] * 2  # never marked unclear: the model hears
    audio = hearing.take_audio()
    assert audio.dtype == np.float32 and len(audio) == 2 * 16000  # both utterances of the turn
    assert hearing.take_audio() is None


def test_audio_without_words_is_no_turn_and_isnt_kept(monkeypatch):
    hearing = hearing_saying(monkeypatch, "")
    assert transcripts(hearing, PCM) == []
    assert hearing.take_audio() is None
