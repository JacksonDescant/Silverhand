"""Data-channel messages between the server and the headset client. The spec is protocol/README.md.

Every message is one JSON object with a `type` field. The C# classes the Unity client uses are generated from
these models by scripts/gen_csharp.py, so keep field types simple: str, float, int, bool, Literal, nested models,
lists of models, and optionals.

Coordinates are the client's world space: metres, Y up, Unity's left-handed axes, the origin on the room floor.
Yaw is in degrees around Y, 0 = facing +Z.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter, model_validator

PROTOCOL_VERSION = 1


class Vec3(BaseModel):
    x: float
    y: float
    z: float


class Quat(BaseModel):
    x: float
    y: float
    z: float
    w: float


class Seat(BaseModel):
    """Where someone sitting on an anchor sits (MRUK seat poses): the seat point and the direction they face."""

    position: Vec3
    yaw: float


class Anchor(BaseModel):
    """A labelled thing in the room, from the headset's Space Setup."""

    id: str = Field(description="stable for the session: the label plus an index, e.g. couch_1")
    label: str = Field(description="MRUK semantic label, lowercased: couch, table, chair, bed, wall_face, door_frame…")
    center: Vec3
    size: Vec3 = Field(description="bounding box, metres")
    yaw: float
    seats: list[Seat] = []


# Client -> server


class Hello(BaseModel):
    type: Literal["hello"] = "hello"
    client: str
    version: int = PROTOCOL_VERSION
    avatar_height: float = Field(description="her standing height, metres")
    capabilities: list[str] = []


class HeadPose(BaseModel):
    """The user's head, ~15 Hz. Sent lossy: a dropped pose is replaced by the next one.
    (Not named Pose: UnityEngine.Pose would clash on the client.)"""

    type: Literal["pose"] = "pose"
    head_position: Vec3
    head_rotation: Quat
    t: float = Field(description="client clock, seconds")


class Room(BaseModel):
    """Everything labelled in the room, sent once the headset's scene loads and again whenever it changes."""

    type: Literal["room"] = "room"
    anchors: list[Anchor]


class BodyState(BaseModel):
    """Where her body is and what it's doing, ~5 Hz and on every posture change."""

    type: Literal["body_state"] = "body_state"
    position: Vec3
    yaw: float
    posture: Literal["standing", "walking", "sitting", "leaning"]
    anchor: str | None = Field(default=None, description="what she's sitting on or leaning against")


class IntentStatus(BaseModel):
    type: Literal["intent_status"] = "intent_status"
    id: str
    status: Literal["started", "arrived", "done", "failed", "interrupted"]
    reason: str = ""


# Server -> client


class Target(BaseModel):
    kind: Literal["user", "anchor", "point"]
    anchor: str | None = None
    point: Vec3 | None = None


INTENT_LAYERS = ("locomotion", "gaze", "gesture")
LAYER_OF_ACTION = {
    "walk_to": "locomotion", "sit_on": "locomotion", "lean_on": "locomotion", "stand": "locomotion",
    "turn_to": "locomotion", "idle": "locomotion", "exercise": "locomotion",
    "look_at": "gaze",
    "gesture": "gesture",
}


class Intent(BaseModel):
    """Something for her body to do. A new intent replaces the current one on its layer only, so a glance never
    cancels a walk. The client reports progress with IntentStatus."""

    type: Literal["intent"] = "intent"
    id: str
    layer: Literal["locomotion", "gaze", "gesture"]
    action: Literal["walk_to", "sit_on", "lean_on", "stand", "turn_to", "idle", "look_at", "gesture", "exercise"]
    target: Target | None = None
    name: str = Field(default="", description="gesture name, from protocol/motions.yaml: shrug, nod, point…")
    speed: Literal["slow", "normal", "brisk"] = "normal"
    duration: float = Field(default=0.0, description="gaze: seconds before it lets go, 0 = until replaced; "
                                                     "gesture: seconds its stroke is held, 0 = not held")
    lead: float = Field(default=0.0, description="gesture: seconds from now until its stroke should land on her word; "
                                                 "0 = no word to land on, play at its own pace")
    source: Literal["brain", "director"]


class Emotion(BaseModel):
    """How she feels, for her face. Applies until the next one."""

    type: Literal["emotion"] = "emotion"
    name: str
    intensity: float = 1.0


class ActionSequence(BaseModel):
    """An ordered, interruptible plan. The client starts the next step only after the previous terminal status."""

    type: Literal["action_sequence"] = "action_sequence"
    id: str
    cancel: bool = False
    steps: list[Intent] = []

    @model_validator(mode="after")
    def valid_steps(self):
        if self.cancel and self.steps:
            raise ValueError("cancellation must not contain steps")
        if not self.cancel and not 1 <= len(self.steps) <= 12:
            raise ValueError("a sequence needs 1 to 12 steps")
        if len({s.id for s in self.steps}) != len(self.steps):
            raise ValueError("sequence step IDs must be unique")
        if any(s.layer != LAYER_OF_ACTION[s.action] for s in self.steps):
            raise ValueError("step action/layer mismatch")
        return self


class Mouth(BaseModel):
    """Her lips for one section of a chunk of her voice (server/voice/mouth.py): mouth-shape weights over time, from
    the sounds she makes in it. On its own audio clock, the headset starts a reply's first section at its first sound,
    each later one where the one before it ended plus `gap`, and re-syncs at each onset it hears."""

    type: Literal["mouth"] = "mouth"
    fps: float
    onsets: list[float] = Field(description="seconds into the section where a sound starts after a pause (a chunk's "
                                            "first section: the first is the chunk's first sound); can be empty")
    shapes: list[str] = Field(description="her face shapes, in the order of each frame's weights")
    frames: str = Field(description="base64: one byte per shape per frame (0..255 = 0..1), frame after frame")
    gap: float = Field(-1.0, description="seconds of silence between the end of the reply's previous chunk and this "
                                         "one's start; -1 for a reply's first chunk; 0 for a chunk's later sections")
    section: int = Field(0, description="which part of the chunk this is (sent while its audio is still being made): "
                                        "0 for its first, which starts at the chunk's start; later ones follow on")


class SpeakingState(BaseModel):
    """Brackets her voice, so the client can run speech gestures and knows when she was cut off."""

    type: Literal["speaking_state"] = "speaking_state"
    state: Literal["started", "stopped", "interrupted"]


ClientMessage = Annotated[Hello | HeadPose | Room | BodyState | IntentStatus, Field(discriminator="type")]
ServerMessage = Annotated[Intent | Emotion | Mouth | SpeakingState | ActionSequence, Field(discriminator="type")]
CLIENT_MESSAGES: tuple[type[BaseModel], ...] = (Hello, HeadPose, Room, BodyState, IntentStatus)
SERVER_MESSAGES: tuple[type[BaseModel], ...] = (Intent, Emotion, Mouth, SpeakingState, ActionSequence)

_client = TypeAdapter(ClientMessage)
_server = TypeAdapter(ServerMessage)


def parse_client(message: dict | str | bytes) -> BaseModel:
    """A message from the headset. Raises pydantic.ValidationError for anything malformed or unknown."""
    if isinstance(message, dict):
        return _client.validate_python(message)
    return _client.validate_json(message)


def parse_server(message: dict | str | bytes) -> BaseModel:
    if isinstance(message, dict):
        return _server.validate_python(message)
    return _server.validate_json(message)


def to_wire(message: BaseModel) -> dict:
    """The JSON object to send. Fields left at None are omitted, so the C# side sees them as null."""
    return message.model_dump(mode="json", exclude_none=True)
