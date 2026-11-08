"""Compare incremental mouth updates over loopback LiveKit using synthetic speech and an isolated profile.

Owns a test bot on port 7863. No Unity microphone or real motor validation. --legacy-lips compares the previous
exponential schedule/full-history recognition against the current implementation; it is a probe-only switch.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

import httpx
import numpy as np
import soundfile as sf
import soxr

from scripts.body_smoke import FakeHeadset, IN_RATE, OUT_RATE, SPEECH_RMS
from server.config import load_config

LINES = {
    'story': 'Tell me a story about a mountain in six sentences.',
    'interrupt': 'Stop. Just say hello.',
    'followup': 'Tell me a story about a forest in six sentences.',
}


def serve(port=7863):
    """Subprocess bootstrap; instrumentation and the legacy implementation never affect a normal bot launch."""
    import runpy
    from server.voice import mouth
    from server.voice.speech import LipSections
    import server.voice.speech as speech

    class Legacy(LipSections):
        LEFT_CONTEXT = 1e9

        def made(self, voiced):
            made = len(voiced) / 2 / 24000
            if not self._closed and self._task is None and made >= max(mouth.FIRST_SECTION, 2 * self._at) and made - mouth.SETTLE > self._sent / self._fps:
                self._at = made
                self._task = asyncio.create_task(self._section(bytes(voiced), final=False))

    base = Legacy if os.environ['SILVERHAND_LIP_PROBE_MODE'] == 'legacy' else LipSections
    directory = Path(os.environ['SILVERHAND_LIP_PROBE_OUTPUT'])

    class Traced(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.identifier = uuid.uuid4().hex
            self.latest = b''

        def made(self, voiced):
            self.latest = bytes(voiced)
            super().made(voiced)

        async def finish(self, voiced):
            self.latest = bytes(voiced)
            return await super().finish(voiced)

        async def _section(self, pcm, final):
            started, offset = time.perf_counter(), self._sent / self._fps
            message = await super()._section(pcm, final)
            if message:
                with (directory / 'sections.jsonl').open('a') as out:
                    out.write(json.dumps({'reply': self.identifier, 'at': time.perf_counter(), 'start': offset,
                        'end': self._sent / self._fps, 'generated_seconds': len(pcm) / 48000,
                        'compute_ms': (time.perf_counter() - started) * 1000, 'section': message['section'],
                        'payload_sha256': hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()}) + '\n')
            return message

        async def close(self):
            await super().close()
            (directory / (self.identifier + '.pcm')).write_bytes(self.latest)

    speech.LipSections = Traced
    sys.argv = ['server.voice.bot', '--headset', '--host', '127.0.0.1', '--port', str(port)]
    runpy.run_module('server.voice.bot', run_name='__main__', alter_sys=True)


class Probe(FakeHeadset):
    async def wait(self, condition, timeout=60):
        end = time.perf_counter() + timeout
        while not condition():
            if time.perf_counter() >= end:
                raise TimeoutError('Voice probe condition timed out')
            await self.speak(np.zeros(320, np.int16))

    async def quiet(self, after):
        await self.wait(lambda: any(t > after and rms > SPEECH_RMS for t, rms in self.her_voice))
        await self.wait(lambda: time.perf_counter() - max(t for t, rms in self.her_voice if rms > SPEECH_RMS) > 2 and
                        any(t > after and m.get('type') == 'speaking_state' and m.get('state') == 'stopped'
                            for t, m in self.received))


async def run(directory, clips):
    response = httpx.post('http://127.0.0.1:7863/start', json={'transport': 'livekit'}, timeout=30)
    response.raise_for_status()
    session = response.json()
    probe = Probe()
    probe.capture = []
    joined = time.perf_counter()
    result = {'joined_clock': joined}
    try:
        await probe.connect(session['url'], session['token'])
        await probe.quiet(joined)
        ended = await probe.speak(clips['story'])
        await probe.wait(lambda: any(t > ended and rms > SPEECH_RMS for t, rms in probe.her_voice))
        first = next(t for t, rms in probe.her_voice if t > ended and rms > SPEECH_RMS)
        await probe.speak(np.zeros(IN_RATE, np.int16))
        cut = time.perf_counter()
        await probe.speak(clips['interrupt'])
        await probe.speak(np.zeros(2 * IN_RATE, np.int16))
        cuts = [t for t, m in probe.received if t > cut and m.get('state') == 'interrupted']
        result.update(first_response_ms=(first - ended) * 1000, interruption_received=bool(cuts))
        await probe.silence_until_reply_ends(cut)
        ended = await probe.speak(clips['followup'])
        await probe.quiet(ended)
        result['followup_audio'] = any(t > ended and rms > SPEECH_RMS for t, rms in probe.her_voice)
        result['followup_voiced_seconds'] = .01 * sum(t > ended and rms > SPEECH_RMS for t, rms in probe.her_voice)
        result['long_followup_observed'] = result['followup_voiced_seconds'] >= 8
        result['mouth_sections'] = sum(m.get('type') == 'mouth' for _, m in probe.received)
    finally:
        (directory / 'voice.pcm').write_bytes(b''.join(data for _, data in probe.capture))
        (directory / 'capture.json').write_text(json.dumps({'rate': OUT_RATE,
            'frames': [[round(t - joined, 4), len(data) // 2] for t, data in probe.capture],
            'messages': [[round(t - joined, 4), m] for t, m in probe.received]}))
        await probe.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--legacy-lips', action='store_true')
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'capture.json').exists() or (directory / 'sections.jsonl').exists():
        parser.error('Choose a fresh output directory to avoid mixing captures')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', 7863)) == 0:
            raise SystemExit('Port 7863 is occupied; refusing to stop another process')
    clips, hashes = {}, {}
    for key, text in LINES.items():
        aiff = directory / (key + '.aiff')
        subprocess.run(['say', '-v', 'Samantha', '-o', str(aiff), text], check=True)
        audio, rate = sf.read(aiff, dtype='float32')
        clips[key] = (np.clip(soxr.resample(audio, rate, IN_RATE), -1, 1) * 32767).astype(np.int16)
        hashes[key] = hashlib.sha256(clips[key].tobytes()).hexdigest()
    cfg = load_config()
    mode = 'legacy' if args.legacy_lips else 'bounded'
    env = {**os.environ, 'SILVERHAND_MEMORY_USER': 'lip-probe-' + uuid.uuid4().hex + '-synthetic',
        'LIVEKIT_URL': f"ws://127.0.0.1:{cfg['transport']['livekit']['port']}",
        'SILVERHAND_LIP_PROBE_MODE': mode, 'SILVERHAND_LIP_PROBE_OUTPUT': str(directory)}
    with (directory / 'bot.log').open('w') as log:
        bot = subprocess.Popen([sys.executable, '-u', '-c', 'from scripts.voice_lip_probe import serve; serve()'],
                               env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while True:
                if bot.poll() is not None:
                    raise RuntimeError('Probe bot exited; inspect bot.log')
                try:
                    if httpx.get('http://127.0.0.1:7863/status', timeout=2).is_success:
                        break
                except httpx.HTTPError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('Probe bot did not start')
                time.sleep(0.5)
            result = asyncio.run(run(directory, clips))
        finally:
            bot.terminate()
            bot.wait(timeout=30)
    result.update(mode=mode, input_pcm_sha256=hashes, provenance='Local synthetic Apple Samantha speech',
                  limits='Fake headset, no Unity or XR load. Independently generated replies; compare with caution.')
    (directory / 'results.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['interruption_received'] and result['followup_audio'] and result['long_followup_observed'] else 1)


if __name__ == '__main__':
    main()
