"""Score lip playback against generated source audio, avoiding ambiguous phoneme-reference matches.

Requires voice_lip_probe output plus timing.json from Unity's MouthTiming replay. Exact source waveforms are
matched to received Opus audio in short windows. Weak/ambiguous matches stay unverified, never count as a pass.
This measures the source clock driving mouth tracks, not the accuracy of the recogniser's viseme shapes.
"""
import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, resample_poly

from scripts.mouth_timing import audio_clock, envelope

RATE = 6000
WINDOW = 0.4


def locate(source, received, threshold=0.65, margin=0.05):
    if len(source) > len(received) or np.sqrt(np.mean(source ** 2)) < 0.002:
        return None
    source = source - source.mean()
    energy = np.concatenate([[0.0], np.cumsum(received.astype(np.float64) ** 2)])
    energy = energy[len(source):] - energy[:-len(source)]
    cross = fftconvolve(received, source[::-1], mode='valid')
    similarity = cross / np.sqrt(np.maximum(energy * np.sum(source ** 2), 1e-12))
    best = int(np.argmax(similarity))
    score = float(similarity[best])
    others = similarity.copy()
    others[max(0, best - RATE // 5):best + RATE // 5] = -1
    if score < threshold or score - float(others.max()) < margin:
        return None
    return best / RATE, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory
    capture = json.loads((directory / 'capture.json').read_text())
    timing = json.loads((directory / 'timing.json').read_text())
    pcm = np.frombuffer((directory / 'voice.pcm').read_bytes(), dtype=np.int16) / 32768
    received = resample_poly(audio_clock(capture, pcm, timing['timeline']), 1, 4)
    traces = defaultdict(deque)
    for line in (directory / 'sections.jsonl').read_text().splitlines():
        row = json.loads(line)
        traces[row['payload_sha256']].append(row)
    sections = []
    for _, message in capture['messages']:
        if message['type'] != 'mouth':
            continue
        key = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
        if not traces[key]:
            raise ValueError('A received mouth section has no matching source trace')
        sections.append(traces[key].popleft())
    sources, matches = {}, {}
    for row in sections:
        identifier = row['reply']
        if identifier not in sources:
            raw = np.frombuffer((directory / (identifier + '.pcm')).read_bytes(), dtype=np.int16) / 32768
            sources[identifier] = resample_poly(raw, 1, 4)
    for identifier, source in sources.items():
        matches[identifier] = [locate(source[i:i + int(WINDOW * RATE)], received)
                              for i in range(0, len(source), int(WINDOW * RATE))]
    env = envelope(capture, pcm, timing['timeline'])
    loud = env > max(np.percentile(env, 99) * 10 ** (-30 / 20), 1e-3)
    counts = dict(in_time=0, out_of_time=0, fallback=0, unverified=0)
    for t, index, seconds, _ in timing['ticks']:
        if not loud[min(int(t / 0.01), len(loud) - 1)]:
            continue
        if index < 0:
            counts['fallback'] += 1
            continue
        section = sections[index]
        at = section['start'] + seconds
        block = max(0, int(at / WINDOW))
        available = matches[section['reply']]
        match = available[block] if block < len(available) else None
        if match is None:
            counts['unverified'] += 1
            continue
        target = match[0] + at - block * WINDOW
        counts['in_time' if abs(t - target) < 0.06 else 'out_of_time'] += 1
    total = sum(counts.values())
    report = {'counts': counts, 'percent': {k: round(100 * v / total, 1) for k, v in counts.items()},
        'voiced_seconds': total / 72, 'matched_windows': sum(m is not None for rows in matches.values() for m in rows),
        'source_windows': sum(len(rows) for rows in matches.values()),
        'limits': 'Offline source-clock estimate; unverified windows excluded from pass/fail. No viseme-shape or Quest validation.'}
    (directory / 'source-timing.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
