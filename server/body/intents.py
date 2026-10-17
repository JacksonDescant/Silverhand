"""Her tags (server/brain/tags.py) as messages for the body (server/protocol/messages.py).

Tags name things in the room by anchor id, or the user ("user", "them", "you"). Anything she names that isn't in
the room is dropped, with the reason, so a made-up "couch_2" never reaches the headset. A move written as a gesture
(`<gesture=sit_on:couch_1>`, seen in the first headset session) is read as the move it is.
"""

import itertools

from server.body.world import WorldState
from server.brain.tags import Body, Emotion, Vocal
from server.protocol.messages import Emotion as EmotionMessage
from server.protocol.messages import Intent, Target

MOVE_ACTIONS = ("walk_to", "sit_on", "lean_on", "stand")
MOVE_ALIASES = {"stand_up": "stand", "get_up": "stand", "go_to": "walk_to", "sit": "sit_on", "lean": "lean_on",
                "come_to": "walk_to", "approach": "walk_to"}
USER_WORDS = ("user", "them", "you", "me")

_ids = itertools.count(1)


def next_id(prefix: str) -> str:
    return f"{prefix}{next(_ids)}"


def _anchor_target(world: WorldState, anchor_id: str) -> Target | None:
    return Target(kind="anchor", anchor=anchor_id) if anchor_id in world.anchors else None


def from_tag(event: Body | Emotion | Vocal, world: WorldState,
             look_seconds: float = 3.0) -> tuple[Intent | EmotionMessage | None, str]:
    """(message, "") or (None, why it was dropped)."""
    if isinstance(event, Emotion):
        return EmotionMessage(name=event.name), ""
    if isinstance(event, Vocal):  # a laugh or sigh shows in the body even though the voice doesn't perform it
        return Intent(id=next_id("b"), layer="gesture", action="gesture", name=event.name, source="brain"), ""
    if event.kind == "gesture" and _is_move(event.value):
        event = Body("move", event.value)
    if event.kind == "gesture":
        return Intent(id=next_id("b"), layer="gesture", action="gesture", name=event.value, source="brain"), ""
    if event.kind == "look":
        if event.value in USER_WORDS:
            return Intent(id=next_id("b"), layer="gaze", action="look_at", target=Target(kind="user"),
                          source="brain"), ""
        if not (target := _anchor_target(world, event.value)):
            return None, f"look target {event.value!r} isn't in the room"
        return Intent(id=next_id("b"), layer="gaze", action="look_at", target=target, duration=look_seconds,
                      source="brain"), ""
    if event.kind == "move":
        action, _, anchor_id = event.value.partition(":")
        action = MOVE_ALIASES.get(action, action)
        if action not in MOVE_ACTIONS:
            return None, f"unknown move {action!r}"
        if action == "stand":
            if world.body and world.body.posture == "standing":
                return None, "already standing"
            return Intent(id=next_id("b"), layer="locomotion", action="stand", source="brain"), ""
        if anchor_id in USER_WORDS:  # "come here": the headset picks a spot in front of them
            if action != "walk_to":
                return None, f"can't {action} the user"
            return Intent(id=next_id("b"), layer="locomotion", action="walk_to", target=Target(kind="user"),
                          source="brain"), ""
        if not (target := _anchor_target(world, anchor_id)):
            return None, f"move target {anchor_id!r} isn't in the room"
        body = world.body
        if body and body.anchor == anchor_id and body.posture == {"sit_on": "sitting", "lean_on": "leaning"}.get(action):
            return None, f"already {body.posture} on {anchor_id}"
        return Intent(id=next_id("b"), layer="locomotion", action=action, target=target, source="brain"), ""
    return None, f"unknown body tag {event.kind!r}"


def _is_move(value: str) -> bool:
    action = MOVE_ALIASES.get(value.partition(":")[0], value.partition(":")[0])
    return action in MOVE_ACTIONS and (":" in value or action == "stand")
