"""Her tags (server/brain/tags.py) as messages for the body (server/protocol/messages.py).

Tags name things in the room by anchor id, the word her context reads them by, or the user ("user", "them", "you").
Anything she names that isn't in the room is dropped, with the reason, so a made-up "couch_2" never reaches the
headset. Gestures come from her motion vocabulary (protocol/motions.yaml, server/body/motions.py), by name or
alias; one it doesn't have is dropped too. Point and wave can aim: <gesture=point:table_1>. A move or a look written
as a gesture (`<gesture=sit_on:couch_1>`, `<gesture=look:user>`, both seen in headset sessions) is read as the move
or look it is.
"""

import itertools
import re

from server.body.motions import Motion, find_motion
from server.body.world import SEATS, WorldState
from server.brain.tags import Body, Emotion, Vocal
from server.protocol.messages import Emotion as EmotionMessage
from server.protocol.messages import Intent, Target

MOVE_ACTIONS = ("walk_to", "sit_on", "lean_on", "stand")
MOVE_ALIASES = {"stand_up": "stand", "get_up": "stand", "go_to": "walk_to", "sit": "sit_on", "lean": "lean_on",
                "come_to": "walk_to", "approach": "walk_to"}
LOOK_WORDS = ("look", "look_at", "glance", "glance_at")
USER_WORDS = ("user", "them", "you", "me")

_ids = itertools.count(1)


def next_id(prefix: str) -> str:
    return f"{prefix}{next(_ids)}"


def _target(world: WorldState, name: str) -> Target | None:
    # Qwen emitted these wrappers in a live session despite the documented tag syntax. They name a target,
    # not a new anchor. Strip only the explicit wrapper; the resolved ID must still exist in the room.
    name = re.sub(r"^target\s*[:=]\s*", "", name.strip(), flags=re.I).strip()
    if name in USER_WORDS:
        return Target(kind="user")
    anchor = world.find(name)
    return Target(kind="anchor", anchor=anchor.id) if anchor else None


def from_tag(event: Body | Emotion | Vocal, world: WorldState,
             look_seconds: float = 3.0) -> tuple[Intent | EmotionMessage | None, str]:
    """(message, "") or (None, why it was dropped)."""
    if isinstance(event, Emotion):
        return EmotionMessage(name=event.name), ""
    if isinstance(event, Vocal):  # a laugh or sigh shows in the body even though the voice doesn't perform it
        return _gesture(event.name, world)
    if event.kind == "gesture" and _is_move(event.value):
        event = Body("move", event.value)
    elif event.kind == "gesture" and (look := _look_target(event.value)):
        event = Body("look", look)
    if event.kind == "gesture":
        return _gesture(event.value, world)
    if event.kind == "look":
        if not (target := _target(world, event.value)):
            return None, f"look target {event.value!r} isn't in the room"
        return Intent(id=next_id("b"), layer="gaze", action="look_at", target=target,
                      duration=0.0 if target.kind == "user" else look_seconds, source="brain"), ""
    if event.kind == "move":
        action, _, name = event.value.partition(":")
        action = MOVE_ALIASES.get(action, action)
        if action not in MOVE_ACTIONS:
            return None, f"unknown move {action!r}"
        if action == "stand":
            if world.body and world.body.posture == "standing":
                return None, "already standing"
            return Intent(id=next_id("b"), layer="locomotion", action="stand", source="brain"), ""
        if not (target := _target(world, name)):
            return None, f"move target {name!r} isn't in the room"
        if target.kind == "user":  # "come here": the headset picks a spot in front of them
            if action != "walk_to":
                return None, f"can't {action} the user"
            return Intent(id=next_id("b"), layer="locomotion", action="walk_to", target=target, source="brain"), ""
        body = world.body
        if action == "sit_on" and not world.anchors[target.anchor].seats and world.anchors[target.anchor].label not in SEATS:
            return None, f"{target.anchor} has no reported seat"
        if body and body.anchor == target.anchor and body.posture == {"sit_on": "sitting", "lean_on": "leaning"}.get(action):
            return None, f"already {body.posture} on {target.anchor}"
        return Intent(id=next_id("b"), layer="locomotion", action=action, target=target, source="brain"), ""
    return None, f"unknown body tag {event.kind!r}"


def _gesture(value: str, world: WorldState) -> tuple[Intent | None, str]:
    """`name` or `name:target`, from her motion vocabulary."""
    name, _, aim = value.partition(":")
    motion: Motion | None = find_motion(name)
    if motion is None:
        return None, f"unknown gesture {name!r}"
    if motion.source == "exercise":
        return Intent(id=next_id("b"), layer="locomotion", action="exercise", name=motion.name, source="brain"), ""
    target = None
    if motion.target == "optional":  # a nod at someone is just a nod: other gestures ignore a target
        if aim:
            if not (target := _target(world, aim)):
                return None, f"{motion.name} target {aim!r} isn't in the room"
        elif motion.default_target == "user":
            target = Target(kind="user")
    return Intent(id=next_id("b"), layer="gesture", action="gesture", name=motion.name, target=target,
                  duration=motion.hold, source="brain"), ""


def _is_move(value: str) -> bool:
    action = MOVE_ALIASES.get(value.partition(":")[0], value.partition(":")[0])
    return action in MOVE_ACTIONS and (":" in value or action == "stand")


def _look_target(value: str) -> str:
    """'look:user' -> 'user'; '' if the gesture isn't a look."""
    word, _, target = value.partition(":")
    return target if word in LOOK_WORDS else ""
