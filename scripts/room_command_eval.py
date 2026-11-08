"""Text-only room-command evaluation on a supplied synthetic room capture; human review is still required.

Tests target generation/resolution separately from microphone perception and physical motor execution.
"""
import argparse
import json
from pathlib import Path

from server.body.intents import from_tag
from server.body.world import WorldState
from server.brain.prompt import Conversation, load_stable_prefix
from server.brain.tags import Body, parse_all
from server.config import load_config, repo_path
from server.protocol.messages import BodyState, Hello, Room
from server.voice import mlx_thread, omni

CASES = [
    ('tv', 'Please look at the TV. Turn your head to face it.', 'look_at', 'screen'),
    ('floor', 'Look down at the floor.', 'look_at', 'floor'),
    ('window', 'Walk to the window and stand near it.', 'walk_to', 'window_frame'),
    ('pillow', 'Sit on the pillow next to the couch.', None, None),
    ('appearance', 'What color is the couch?', None, None),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    capture = json.loads(args.capture.read_text())
    messages = [m for _, m in capture['messages']]
    world = WorldState()
    world.apply(Hello(client='synthetic-room-eval', avatar_height=1.75))
    world.apply(Room.model_validate(next(m for m in messages if m.get('type') == 'room')))
    world.apply(BodyState.model_validate(next(m for m in messages if m.get('type') == 'body_state')))
    cfg = load_config()
    prefix = load_stable_prefix(repo_path(cfg['persona']['character_file']))
    model = omni.load()
    rows = []
    for name, question, action, label in CASES:
        for seed in [20261108, 20261109]:
            prompt = Conversation(prefix).prepare(question, {'room': world.describe_room(), 'you': 'standing'})
            def write():
                import mlx.core as mx
                mx.random.seed(seed)
                return model.write(prompt)
            reply = mlx_thread.run_sync(write)
            _, events = parse_all(reply)
            resolved, dropped = [], []
            for event in events:
                if isinstance(event, Body):
                    intent, reason = from_tag(event, world)
                    if intent:
                        resolved.append(intent.model_dump(mode='json'))
                    else:
                        dropped.append(reason)
            correct = any(i['action'] == action and i.get('target') and
                world.anchors.get(i['target'].get('anchor')) and world.anchors[i['target']['anchor']].label == label
                for i in resolved) if action else None
            row = {'case': name, 'seed': seed, 'reply': reply, 'resolved': resolved, 'dropped': dropped,
                   'known_command_generated': correct, 'review_required': True}
            rows.append(row)
            print(json.dumps(row), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({'mode': 'text-only synthetic room context; no physical execution', 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
