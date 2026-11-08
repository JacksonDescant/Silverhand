"""Deterministic lip-scheduler stress fixture using a fixed source waveform.

Models generation at 0.9 seconds per source second, 0.2 s audio buffering, and 50 ms recognition/data delay.
These are controlled assumptions, not a measurement of LiveKit or Quest. Both modes use exactly the same audio.
"""
import argparse
import base64
import asyncio
import hashlib
import json
from pathlib import Path

from server.voice.bot import load_lips
from server.voice.speech import LipSections
from server.voice import mouth


class Legacy(LipSections):
    LEFT_CONTEXT = 1e9

    def made(self, voiced):
        made = len(voiced) / 48000
        if self._task is None and made >= max(mouth.FIRST_SECTION, 2 * self._at) and made - mouth.SETTLE > self._sent / self._fps:
            self._at = made
            self._task = asyncio.create_task(self._section(bytes(voiced), final=False))


async def build(source, directory, legacy):
    directory.mkdir(parents=True, exist_ok=True)
    pcm = source.read_bytes()
    (directory / 'fixed.pcm').write_bytes(pcm)
    (directory / 'voice.pcm').write_bytes(pcm)
    lips = (Legacy if legacy else LipSections)(load_lips(), 50, .04)
    messages, traces = [[.2, {'type': 'speaking_state', 'state': 'started'}]], []
    duration = len(pcm) / 48000
    previous = 0.0
    for count in range(24000, len(pcm) + 24000, 24000):
        data = bytearray(pcm[:count])  # half a second per update, fixed in both fixtures
        generated = len(data) / 48000
        lips.made(data)
        if lips._task is not None:
            await lips._task
        sections = lips.ready()
        if count >= len(pcm):
            sections += await lips.finish(data)
        for message in sections:
            end = previous + len(base64.b64decode(message['frames'])) / len(message['shapes']) / message['fps']
            at = generated * .9 + .05
            messages.append([round(at, 4), message])
            traces.append({'reply': 'fixed', 'at': at, 'start': previous, 'end': end,
                           'payload_sha256': hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()})
            previous = end
    await lips.close()
    frames = [[round(.2 + offset / 24000, 4), min(240, len(pcm) // 2 - offset)]
              for offset in range(0, len(pcm) // 2, 240)]
    (directory / 'capture.json').write_text(json.dumps({'rate': 24000, 'frames': frames, 'messages': messages}))
    (directory / 'sections.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in traces))
    (directory / 'fixture.json').write_text(json.dumps({'source_sha256': hashlib.sha256(pcm).hexdigest(),
        'mode': 'legacy' if legacy else 'bounded', 'source_seconds': duration,
        'assumptions': {'generation_rtf': .9, 'audio_buffer_seconds': .2, 'recognition_and_data_delay_seconds': .05},
        'limits': 'Controlled offline scheduler stress test. Not a measured live or headset performance result.'}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--legacy', action='store_true')
    args = parser.parse_args()
    asyncio.run(build(args.source, args.output, args.legacy))


if __name__ == '__main__':
    main()
