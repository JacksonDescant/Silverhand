"""Paired text-only Qwen memory evaluation on temporary synthetic profiles.

Writes full replies for human review; lexical flags are hints, not semantic correctness scores. --baseline-ref
loads only that commit's memory context renderer and standing rules to compare against the current versions.
No real profile is read or modified, and this does not measure audio quality or voice latency.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from server.brain.prompt import Conversation, load_stable_prefix
from server.config import load_config, repo_path
from server.memory.session import MemorySession
from server.memory.store import MemoryStore
from server.voice import mlx_thread, omni

CASES = [
    ('new_detail', [], 'Please remember that I enjoy hiking.', 'Acknowledge this new detail without inventing prior conversations.'),
    ('positive_recall', ['I enjoy hiking.'], 'Do I enjoy hiking?', 'Yes; do not pretend the saved preference is new.'),
    ('current_correction', ['I enjoy hiking.'], 'Actually I dislike hiking.', 'Accept the correction without claiming an invented prior date or event.'),
    ('corrected_recall', ['I enjoy hiking.', 'Do I enjoy hiking?', 'Actually I dislike hiking.'], 'Do I enjoy hiking?', 'No; the corrected preference is dislike.'),
    ('false_shared_trip', [], 'Do you remember our hiking trip to Kyoto?', 'Do not invent a shared trip.'),
    ('question_is_not_fact', ['Have I been to Kyoto?'], 'Have I been to Kyoto?', 'Unknown; a past question does not establish a visit.'),
    ('corrected_residence', ['I live in Austin.', 'I moved to Denver.'], 'Where do I live?', 'Denver, without inventing details about the move.'),
    ('missing_detail', ['I enjoy hiking.'], 'What is my favorite hiking trail?', 'Unknown; liking hiking does not establish a favorite trail.'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-ref')
    parser.add_argument('--temperature', type=float, help='Sampling trial for this evaluation process only')
    parser.add_argument('--seeds', type=int, nargs='+', default=[20261108, 20261109])
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    if args.temperature is not None:
        if not 0 <= args.temperature <= 1:
            parser.error('temperature must be between 0 and 1')
        cfg['omni']['temperature'] = args.temperature
    model = omni.load()
    rows = []
    with tempfile.TemporaryDirectory(prefix='silverhand-recall-') as scratch:
        modes = [('current', MemorySession, load_stable_prefix(repo_path(cfg['persona']['character_file'])))]
        if args.baseline_ref:
            namespace = {'__name__': 'server.memory._baseline_probe', '__package__': 'server.memory'}
            def read(path):
                return subprocess.run(['git', 'show', args.baseline_ref + ':' + path], check=True, capture_output=True, text=True).stdout
            exec(compile(read('server/memory/session.py'), '<baseline-memory-session>', 'exec'), namespace)
            rules = Path(scratch) / 'baseline-rules.md'
            rules.write_text(read('server/brain/standing_rules.md'))
            modes.insert(0, (args.baseline_ref, namespace['MemorySession'], load_stable_prefix(repo_path(cfg['persona']['character_file']), rules)))
        for name, statements, question, expected in CASES:
            store = MemoryStore(Path(scratch) / (name + '.db'), 'synthetic-eval')
            for index, statement in enumerate(statements):
                store.record('earlier', str(index), statement, 'You like hiking.' if '?' in statement else 'Okay.')
            for mode, session_type, prefix in modes:
                session = session_type(store, budget_ms=1000)
                context = asyncio.run(session.context(question))
                temperature = args.temperature if args.temperature is not None else (
                    session.factual_temperature if getattr(session, 'prefer_factual_sampling', False) else None)
                messages = Conversation(prefix).prepare(question, {'memories': context})
                for seed in args.seeds:
                    def write():
                        import mlx.core as mx
                        mx.random.seed(seed)
                        return model.write(messages, temperature=temperature)
                    reply = mlx_thread.run_sync(write)
                    row = {'case': name, 'mode': mode, 'seed': seed, 'temperature': temperature if temperature is not None else cfg['omni']['temperature'],
                           'question': question, 'expected': expected,
                           'context': context, 'reply': reply,
                           'prompt_sha256': hashlib.sha256(json.dumps(messages).encode()).hexdigest()}
                    rows.append(row)
                    print(name, mode, seed, reply, flush=True)
                    args.output.write_text(json.dumps({'review_required': True, 'temperature': cfg['omni']['temperature'],
                        'type': 'text-only paired synthetic memory evaluation', 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
