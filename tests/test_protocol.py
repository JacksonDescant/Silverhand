import subprocess
import sys

import pytest
from pydantic import ValidationError

from server.config import REPO_ROOT
from server.protocol.messages import (
    LAYER_OF_ACTION,
    Anchor,
    Emotion,
    HeadPose,
    Intent,
    Quat,
    Room,
    Seat,
    SpeakingState,
    Target,
    Vec3,
    parse_client,
    parse_server,
    to_wire,
)


def test_client_messages_parse_by_type():
    room = parse_client({"type": "room", "anchors": [{
        "id": "couch_1", "label": "couch", "center": {"x": 1, "y": 0.4, "z": 2}, "size": {"x": 2, "y": 0.8, "z": 0.9},
        "yaw": 90, "seats": [{"position": {"x": 1, "y": 0.45, "z": 2}, "yaw": 270}]}]})
    assert isinstance(room, Room)
    assert room.anchors[0].seats[0].yaw == 270
    pose = parse_client('{"type": "pose", "head_position": {"x": 0, "y": 1.6, "z": 0},'
                        ' "head_rotation": {"x": 0, "y": 0, "z": 0, "w": 1}, "t": 12.5}')
    assert isinstance(pose, HeadPose) and pose.head_position.y == 1.6


def test_unknown_or_malformed_client_messages_are_rejected():
    with pytest.raises(ValidationError):
        parse_client({"type": "teleport"})
    with pytest.raises(ValidationError):
        parse_client({"type": "body_state", "position": {"x": 0, "y": 0, "z": 0}, "yaw": 0, "posture": "flying"})


def test_server_messages_round_trip_without_nulls():
    intent = Intent(id="i1", layer="locomotion", action="sit_on", target=Target(kind="anchor", anchor="couch_1"),
                    source="brain")
    wire = to_wire(intent)
    assert wire["target"] == {"kind": "anchor", "anchor": "couch_1"}  # point omitted, not null
    assert parse_server(wire) == intent
    for message in (Emotion(name="wry", intensity=0.6), SpeakingState(state="interrupted")):
        assert parse_server(to_wire(message)) == message


def test_every_action_has_a_layer():
    actions = Intent.model_fields["action"].annotation.__args__
    assert set(actions) == set(LAYER_OF_ACTION)
    assert set(LAYER_OF_ACTION.values()) <= set(Intent.model_fields["layer"].annotation.__args__)


def test_anchor_defaults():
    anchor = Anchor(id="table_1", label="table", center=Vec3(x=0, y=0, z=0), size=Vec3(x=1, y=1, z=1), yaw=0)
    assert anchor.seats == []
    assert Seat(position=Vec3(x=0, y=0, z=0), yaw=0).yaw == 0
    assert Quat(x=0, y=0, z=0, w=1).w == 1


def test_generated_csharp_is_current():
    result = subprocess.run([sys.executable, "-m", "scripts.gen_csharp", "--check"], cwd=REPO_ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
