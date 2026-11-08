"""Regressions from live requests to look at a TV/floor and walk to the window."""
import pytest

from server.body.intents import from_tag
from server.body.world import WorldState
from server.brain.tags import Body, parse_all
from server.protocol.messages import Anchor, BodyState, Hello, Room, Vec3


def world():
    state = WorldState()
    state.apply(Hello(client='synthetic-room-test', avatar_height=1.68))
    state.apply(BodyState(position=Vec3(x=0, y=0, z=0), yaw=0, posture='standing'))
    state.apply(Room(anchors=[Anchor(id=identifier, label=label, center=Vec3(x=1, y=height, z=2),
                                   size=Vec3(x=1, y=1, z=1), yaw=0)
        for identifier, label, height in [('screen_1', 'screen', 1.4), ('floor_1', 'floor', 0),
                                         ('window_frame_1', 'window_frame', 1.4), ('other_4', 'other', .4),
                                         ('chair_1', 'chair', .45)]]))
    return state


@pytest.mark.parametrize('tag,action,anchor', [
    ('<look=target:screen_1>', 'look_at', 'screen_1'),
    ('<move=walk_to:target=window_frame_1>', 'walk_to', 'window_frame_1'),
    ('<look=target=floor_1>', 'look_at', 'floor_1'),
    ('<look=tv>', 'look_at', 'screen_1'),
    ('<look=television>', 'look_at', 'screen_1'),
    ('<look=floor>', 'look_at', 'floor_1'),
])
def test_live_target_forms_resolve_to_existing_anchors(tag, action, anchor):
    event = next(e for e in parse_all(tag)[1] if isinstance(e, Body))
    intent, reason = from_tag(event, world())
    assert not reason and intent.action == action and intent.target.anchor == anchor


def test_wrapper_does_not_make_a_missing_object_valid():
    state = world()
    assert from_tag(Body('look', 'target:screen_99'), state)[0] is None
    assert from_tag(Body('move', 'sit_on:pillow'), state)[0] is None
    assert from_tag(Body('move', 'sit_on:other_4'), state)[0] is None
    assert from_tag(Body('move', 'sit_on:chair_1'), state)[0].target.anchor == 'chair_1'


def test_map_exposes_floor_and_identification_limits():
    description = world().describe_room()
    assert 'floor_1 (floor; look target)' in description
    assert 'screen_1 (screen/TV)' in description
    assert 'other_4 (unlabelled object; identity unknown)' in description
