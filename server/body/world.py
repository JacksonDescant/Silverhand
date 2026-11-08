"""What the server knows about the room, the user and her body, built from the headset's messages.

The headset reports; nothing here decides anything. The director (director.py) and the brain's context block
read it. Geometry is on the floor plane (x, z), in the client's coordinates (protocol/README.md).
"""

import math
from dataclasses import dataclass, field

from server.protocol.messages import Anchor, BodyState, HeadPose, Hello, Room, Vec3, IntentStatus

# Labels that are structure rather than things she'd walk to, sit on or look at. Left out of her context.
STRUCTURAL = {"floor", "ceiling", "wall_face", "invisible_wall_face", "inner_wall_face", "global_mesh"}
SEATS = {"couch", "chair", "bed"}
# How a label reads in her context: "door_frame_1 (door)".
LABEL_WORDS = {"door_frame": "door", "window_frame": "window", "wall_art": "picture on the wall", "screen": "screen/TV",
               "floor": "floor; look target", "other": "unlabelled object; identity unknown"}
LABEL_ALIASES = {"tv": "screen", "television": "screen", "display": "screen", "sofa": "couch"}
SITTING_HEAD_RATIO = 0.75  # head below this share of their standing height: sitting


def forward_yaw(q) -> float:
    """Yaw (degrees, 0 = +Z, positive toward +X) of the direction a rotation faces."""
    fx = 2 * (q.x * q.z + q.w * q.y)
    fz = 1 - 2 * (q.x * q.x + q.y * q.y)
    return math.degrees(math.atan2(fx, fz))


def angle_diff(a: float, b: float) -> float:
    """Smallest signed difference a - b, in degrees (-180, 180]."""
    d = (a - b + 180) % 360 - 180
    return 180.0 if d == -180 else d


def flat_distance(a: Vec3, b: Vec3) -> float:
    return math.hypot(a.x - b.x, a.z - b.z)


def yaw_towards(src: Vec3, dst: Vec3) -> float:
    return math.degrees(math.atan2(dst.x - src.x, dst.z - src.z))


@dataclass
class WorldState:
    hello: Hello | None = None
    anchors: dict[str, Anchor] = field(default_factory=dict)
    head: HeadPose | None = None
    body: BodyState | None = None
    standing_head_y: float = 0.0  # the highest their head has been: their standing eye height
    active_sequence: str | None = None
    last_action: str = ""

    @property
    def connected(self) -> bool:
        """A body client said hello. Until then (e.g. the browser client) there's no body to move."""
        return self.hello is not None

    def apply(self, message) -> None:
        if isinstance(message, Hello):
            self.hello = message
        elif isinstance(message, Room):
            self.anchors = {a.id: a for a in message.anchors}
        elif isinstance(message, HeadPose):
            self.head = message
            self.standing_head_y = max(self.standing_head_y, message.head_position.y)
        elif isinstance(message, BodyState):
            self.body = message
        elif isinstance(message, IntentStatus) and message.status in {"done", "arrived", "failed", "interrupted"}:
            self.last_action = f"{message.id}: {message.status}" + (f" ({message.reason})" if message.reason else "")
            if message.id == self.active_sequence:
                self.active_sequence = None

    # The user

    def user_yaw(self) -> float | None:
        return forward_yaw(self.head.head_rotation) if self.head else None

    def user_posture(self) -> str | None:
        if not self.head or self.standing_head_y < 1.2:  # no standing height seen yet
            return None
        return "sitting" if self.head.head_position.y < SITTING_HEAD_RATIO * self.standing_head_y else "standing"

    def anchor_under(self, point: Vec3, labels: set[str] | None = None, margin: float = 0.3) -> Anchor | None:
        """The anchor whose footprint (roughly) contains a point on the floor plane."""
        for anchor in self.anchors.values():
            if labels and anchor.label not in labels:
                continue
            if flat_distance(point, anchor.center) <= max(anchor.size.x, anchor.size.z) / 2 + margin:
                return anchor
        return None

    # Her, relative to them

    def her_distance(self) -> float | None:
        if not (self.head and self.body):
            return None
        return flat_distance(self.head.head_position, self.body.position)

    def her_bearing(self) -> float | None:
        """How far off their gaze she stands, in degrees: 0 = straight ahead of them."""
        if not (self.head and self.body):
            return None
        return abs(angle_diff(yaw_towards(self.head.head_position, self.body.position), self.user_yaw()))

    def nearest_anchor(self, point: Vec3, within: float = 1.5) -> Anchor | None:
        candidates = [a for a in self.anchors.values() if a.label not in STRUCTURAL]
        best = min(candidates, key=lambda a: flat_distance(point, a.center), default=None)
        return best if best and flat_distance(point, best.center) <= within + max(best.size.x, best.size.z) / 2 else None

    def seats(self) -> list[Anchor]:
        return [a for a in self.anchors.values() if a.label in SEATS or a.seats]

    def find(self, name: str) -> Anchor | None:
        """The anchor she means by `name`: its id (couch_1); a bare word for the nearest of that kind (couch,
        window); or the word her context reads with the id's index (window_1 for window_frame_1). A made-up index
        (couch_9 when there's only couch_1) finds nothing."""
        if name in self.anchors:
            return self.anchors[name]
        word, _, index = name.rpartition("_")
        if not (word and index.isdigit()):
            word, index = name, ""
        word = LABEL_ALIASES.get(word, word)
        labels = {word} | {label for label, spoken in LABEL_WORDS.items() if spoken.replace(" ", "_") == word}
        if index:
            return next((self.anchors[f"{label}_{index}"] for label in labels if f"{label}_{index}" in self.anchors), None)
        kind = [a for a in self.anchors.values() if a.label in labels and (a.label not in STRUCTURAL or a.label == "floor")]
        near = self.body.position if self.body else self.head.head_position if self.head else None
        if not kind or near is None:
            return kind[0] if kind else None
        return min(kind, key=lambda a: flat_distance(near, a.center))

    # Her context block (protocol/README.md, "Body context")

    def describe_room(self) -> str:
        things = [a for a in self.anchors.values() if a.label not in STRUCTURAL or a.label == "floor"]
        return ", ".join(f"{a.id} ({LABEL_WORDS.get(a.label, a.label.replace('_', ' '))})" for a in things)

    def describe_you(self) -> tuple[str, str]:
        """(text, change key) for where her body is. The key is coarse, so walking a step doesn't count as news."""
        if not self.body:
            return "", ""
        body = self.body
        if body.posture in ("sitting", "leaning") and body.anchor:
            verb = "sitting on" if body.posture == "sitting" else "leaning on"
            place = f"{verb} {body.anchor}"
        elif body.posture == "walking":
            return "walking", "walking"
        else:
            near = self.nearest_anchor(body.position)
            place = f"standing near {near.id}" if near else "standing"
        distance = self.her_distance()
        if distance is None:
            return place, place
        if distance < 1.2:
            how_far = "close to them"
        elif distance < 2.6:
            how_far = "a couple of metres from them"
        else:
            how_far = "across the room from them"
        text = f"{place}, {how_far}"
        return text, text

    def describe_them(self) -> tuple[str, str]:
        posture = self.user_posture()
        if not posture:
            return "", ""
        if posture == "sitting" and (seat := self.anchor_under(self.head.head_position, SEATS)):
            text = f"sitting on {seat.id}"
        else:
            text = posture
        return text, text

    def context(self) -> tuple[dict[str, str], dict[str, str]]:
        """Her body fields for the context block, and their change keys (prompt.ChangedContext)."""
        if not self.connected:
            return {}, {}
        fields, keys = {}, {}
        if room := self.describe_room():
            fields["room"], keys["room"] = room, ",".join(sorted(a for a in self.anchors))
        if self.last_action:
            fields["last_action"] = self.last_action
        if self.active_sequence:
            fields["action_plan"] = "An ordered movement plan is still executing. Do not claim it has completed."
        you, you_key = self.describe_you()
        if you:
            fields["you"], keys["you"] = you, you_key
        them, them_key = self.describe_them()
        if them:
            fields["them"], keys["them"] = them, them_key
        return fields, keys
