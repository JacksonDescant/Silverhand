"""Coverage and cancellation regressions for streaming mouth sections."""
import asyncio
import base64
import threading

import numpy as np

from server.voice import mouth
from server.voice.speech import LipSections


class Recogniser:
    def __init__(self):
        self.windows = []

    def phones(self, audio, rate):
        self.windows.append(len(audio) / rate)
        return [mouth.Phone('ɑ', 0, len(audio) / rate)]


def test_long_reply_sends_regular_sections_without_reprocessing_its_entire_history():
    async def run():
        recogniser = Recogniser()
        lips = LipSections(recogniser, 50, 0.04)
        pcm = (np.sin(np.arange(32 * 24000) / 7) * 8000).astype(np.int16).tobytes()
        sent, sections = [], []
        for count in range(12000, 32 * 24000 + 1, 12000):
            lips.made(bytearray(pcm[:2 * count]))
            if lips._task is not None:
                await lips._task
            ready = lips.ready()
            if ready:
                sent.append(count / 24000)
                sections += ready
        sections += await lips.finish(bytearray(pcm))
        await lips.close()
        assert max(np.diff(sent)) <= 1.0  # old doubling schedule waited as much as 16 s
        assert max(recogniser.windows) <= 3.5
        assert [m['section'] for m in sections] == list(range(len(sections)))
        assert sections[0]['gap'] == -1 and all(m['gap'] == 0 for m in sections[1:])
        assert sum(len(base64.b64decode(m['frames'])) // len(m['shapes']) for m in sections) == 32 * 50
    asyncio.run(run())


def test_interruption_discards_an_in_flight_result_and_prevents_new_work(monkeypatch):
    started, release = threading.Event(), threading.Event()
    original = mouth.section

    def blocked(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(mouth, 'section', blocked)

    async def run():
        lips = LipSections(Recogniser(), 50, 0.04)
        audio = bytearray(np.full(24000, 4000, np.int16).tobytes())
        try:
            lips.made(audio)
            assert await asyncio.to_thread(started.wait, 5)
            await lips.close()
            lips.made(audio * 2)
            assert lips.ready() == []
            assert await lips.finish(audio) == []
            assert lips._sent == 0 and lips._task is None
        finally:
            release.set()
    asyncio.run(run())
