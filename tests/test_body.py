import math
import random

import pytest

from server.body.director import BodyDirector
from server.body.intents import from_tag
from server.body.world import WorldState, angle_diff, forward_yaw
from server.brain.tags import Body, Emotion, Vocal
from server.config import load_config
from server.protocol.messages import Anchor, BodyState, HeadPose, Hello, Intent, Quat, Room, Seat, Vec3
from server.voice.body import SpeechCueFrame
from server.voice.speech import interleave_cues

CFG = load_config()["body"]


def yaw_quat(degrees: float) -> Quat:
    half = math.radians(degrees) / 2
    return Quat(x=0, y=math.sin(half), z=0, w=math.cos(half))


def room_world(her=(0.0, 0.0, 1.8), posture="standing", head_y=1.6, user_yaw=0.0) -> WorldState:
    """The user at the origin facing +Z; her `her` metres away; a couch to their right and a table ahead."""
    world = WorldState()
    world.apply(Hello(client="test", avatar_height=1.68))
    world.apply(Room(anchors=[
        Anchor(id="couch_1", label="couch", center=Vec3(x=2.5, y=0.4, z=0.5), size=Vec3(x=2, y=0.8, z=0.9), yaw=-90,
               seats=[Seat(position=Vec3(x=2.4, y=0.45, z=0.5), yaw=-90)]),
        Anchor(id="table_1", label="table", center=Vec3(x=0, y=0.4, z=3), size=Vec3(x=1, y=0.8, z=0.6), yaw=0),
        Anchor(id="wall_face_1", label="wall_face", center=Vec3(x=0, y=1.3, z=4), size=Vec3(x=5, y=2.6, z=0), yaw=0),
    ]))
    world.apply(HeadPose(head_position=Vec3(x=0, y=1.65, z=0), head_rotation=yaw_quat(user_yaw), t=0))
    if head_y != 1.65:
        world.apply(HeadPose(head_position=Vec3(x=0, y=head_y, z=0), head_rotation=yaw_quat(user_yaw), t=1))
    world.apply(BodyState(position=Vec3(x=her[0], y=her[1], z=her[2]), yaw=180, posture=posture))
    return world


# World


def test_forward_yaw_and_angle_diff():
    assert forward_yaw(yaw_quat(0)) == pytest.approx(0, abs=1e-6)
    assert forward_yaw(yaw_quat(90)) == pytest.approx(90)
    assert angle_diff(350, 10) == pytest.approx(-20)
    assert angle_diff(10, 350) == pytest.approx(20)


def test_world_describes_room_her_and_them():
    world = room_world(her=(0.3, 0, 2.2), head_y=1.0)
    fields, keys = world.context()
    assert fields["room"] == "couch_1 (couch), table_1 (table)"  # walls are structure, not things
    assert fields["you"] == "standing near table_1, a couple of metres from them"
    assert fields["them"] == "sitting"
    assert keys["room"] == "couch_1,table_1,wall_face_1"


def test_world_says_nothing_until_a_body_says_hello():
    assert WorldState().context() == ({}, {})


def test_her_bearing_off_their_gaze():
    assert room_world(her=(0, 0, 2)).her_bearing() == pytest.approx(0, abs=1e-6)
    assert room_world(her=(2, 0, 0)).her_bearing() == pytest.approx(90)


# Tags -> intents


def test_tags_become_intents_and_unknown_targets_are_dropped():
    world = room_world()
    sit, _ = from_tag(Body("move", "sit_on:couch_1"), world)
    assert (sit.layer, sit.action, sit.target.anchor, sit.source) == ("locomotion", "sit_on", "couch_1", "brain")
    stand, _ = from_tag(Body("move", "stand_up"), room_world(posture="sitting"))
    assert stand.action == "stand" and stand.target is None
    look, _ = from_tag(Body("look", "table_1"), world, look_seconds=2.5)
    assert (look.layer, look.duration) == ("gaze", 2.5)
    back, _ = from_tag(Body("look", "user"), world)
    assert back.target.kind == "user" and back.duration == 0
    missing, why = from_tag(Body("move", "walk_to:couch_9"), world)
    assert missing is None and "couch_9" in why
    assert from_tag(Body("move", "teleport:couch_1"), world)[0] is None


def test_moves_she_has_already_made_are_dropped():
    sitting = room_world(her=(2.4, 0, 0.5), posture="sitting")
    sitting.body = sitting.body.model_copy(update={"anchor": "couch_1"})
    assert from_tag(Body("move", "sit_on:couch_1"), sitting) == (None, "already sitting on couch_1")
    assert from_tag(Body("move", "stand"), room_world()) == (None, "already standing")
    assert from_tag(Body("move", "stand"), sitting)[0].action == "stand"


def test_the_start_of_a_session_is_not_a_lull():
    rec = Recorder(room_world(her=(1.8, 0, 1.2)))
    rec.director.tick(1_000_000)  # a big monotonic clock, first tick
    rec.director.tick(1_000_001)
    assert rec.actions("locomotion") == []


def test_emotions_gestures_and_sounds():
    world = room_world()
    assert from_tag(Emotion("wry"), world)[0].name == "wry"
    shrug, _ = from_tag(Body("gesture", "shrug"), world)
    assert (shrug.layer, shrug.name) == ("gesture", "shrug")
    laugh, _ = from_tag(Vocal("laugh"), world)
    assert laugh.name == "laugh"


# Director


class Recorder:
    def __init__(self, world, seed=1):
        self.sent: list[Intent] = []
        self.director = BodyDirector(world, self.sent.append, CFG, rng=random.Random(seed))

    def actions(self, layer=None):
        return [(i.action, i.name or (i.target.anchor or i.target.kind if i.target else "")) for i in self.sent
                if layer is None or i.layer == layer]


def test_looks_at_them_when_they_talk_and_when_she_speaks():
    rec = Recorder(room_world())
    rec.director.user_started(10)
    assert rec.actions("gaze")[-1] == ("look_at", "user")
    rec.director.user_turn_ended(12)
    rec.director.bot_started(13)
    assert rec.sent[-1].target.kind == "user"


def test_nods_at_a_mid_turn_pause_with_a_rate_limit():
    cfg = {**CFG, "nod": {**CFG["nod"], "chance": 1.0}}
    sent = []
    d = BodyDirector(room_world(), sent.append, cfg, rng=random.Random(0))
    d.user_started(0)
    d.user_paused(1.0)
    d.tick(1.2)  # not long enough yet
    assert not [i for i in sent if i.name == "nod"]
    d.tick(1.5)
    assert [i.name for i in sent if i.name == "nod"] == ["nod"]
    d.user_resumed(1.6)
    d.user_paused(2.0)
    d.tick(2.5)  # within min_gap_secs of the last nod
    assert len([i for i in sent if i.name == "nod"]) == 1


def test_in_a_lull_she_glances_only_at_things_she_can_see_without_turning_round():
    world = room_world(her=(0, 0, 1.8))  # facing them (-Z): the couch off to her side, the table behind her
    rec = Recorder(world, seed=3)
    for second in range(0, 400, 5):
        rec.director._gaze_until = 0
        rec.director.tick(second)
    glanced = {i.target.anchor for i in rec.sent if i.layer == "gaze" and i.target.kind == "anchor"}
    assert glanced == {"couch_1"}


def test_drifts_out_of_the_middle_of_their_view_in_a_lull():
    world = room_world(her=(0, 0, 1.8))  # straight ahead of them
    rec = Recorder(world)
    rec.director.bot_started(0)
    rec.director.bot_stopped(5)
    rec.director.tick(10)
    assert not rec.actions("locomotion")  # lull too short
    rec.director.tick(5 + CFG["placement"]["drift_after_secs"] + 1)
    walk = [i for i in rec.sent if i.layer == "locomotion"][-1]
    assert walk.action == "walk_to" and walk.source == "director"
    bearing = abs(angle_diff(math.degrees(math.atan2(walk.target.point.x, walk.target.point.z)), 0))
    low, high = CFG["placement"]["periphery_deg"]
    assert low - 0.5 <= bearing <= high + 0.5
    rec.director.tick(5 + CFG["placement"]["drift_after_secs"] + 2)
    assert len(rec.actions("locomotion")) == 1  # waits for the walk to finish, then dwells


def test_sits_after_a_long_lull_but_not_when_the_brain_just_moved_her():
    world = room_world(her=(1.8, 0, 1.2))  # already off to the side, near the couch
    rec = Recorder(world)
    rec.director.tick(0)
    rec.director.tick(CFG["placement"]["sit_after_secs"] + 1)
    assert rec.actions("locomotion") == [("sit_on", "couch_1")]

    rec2 = Recorder(room_world(her=(1.8, 0, 1.2)))
    rec2.director.tick(0)
    moved_at = CFG["placement"]["sit_after_secs"] - 30  # she walked over by tag half a minute ago
    rec2.director.brain_intent(Intent(id="b1", layer="locomotion", action="walk_to", source="brain"), moved_at)
    rec2.director.tick(CFG["placement"]["sit_after_secs"] + 1)
    assert rec2.actions("locomotion") == []


def test_comes_closer_when_too_far_to_talk():
    rec = Recorder(room_world(her=(0, 0, 5)))
    rec.director.user_started(0)
    rec.director.tick(1)
    walk = [i for i in rec.sent if i.layer == "locomotion"][-1]
    distance = math.hypot(walk.target.point.x, walk.target.point.z)
    assert CFG["placement"]["distance_m"][0] - 0.01 <= distance <= CFG["placement"]["distance_m"][1] + 0.01


def test_failed_walks_flip_sides_then_back_off():
    rec = Recorder(room_world())
    d = rec.director
    for n in range(3):
        d._moving = f"d{n}"
        d.intent_status(f"d{n}", "failed", 100)
    assert d._backoff_until == 160


def test_director_is_silent_without_a_body():
    sent = []
    BodyDirector(WorldState(), sent.append, CFG).tick(100)
    assert sent == []


# Cue timing


def cue(offset: int, name: str) -> SpeechCueFrame:
    return SpeechCueFrame(message={"type": "intent", "name": name}, offset=offset)


def test_cues_split_audio_at_their_place_in_the_text():
    pcm = bytes(range(200)) * 2  # 400 bytes = 200 samples
    parts = interleave_cues(pcm, start=10, length=20, cues=[cue(20, "mid"), cue(10, "first"), cue(31, "end")])
    assert parts[0] == {"type": "intent", "name": "first"}
    assert parts[1] == pcm[:200] and parts[2]["name"] == "mid"
    assert parts[3] == pcm[200:] and parts[4]["name"] == "end"
    assert interleave_cues(pcm, 0, 5, []) == [pcm]
    late = interleave_cues(pcm, start=50, length=10, cues=[cue(3, "late")])
    assert late[0]["name"] == "late" and late[1] == pcm  # a cue that arrived after its chunk goes first


def with_window(world: WorldState) -> WorldState:
    """The test room plus a window ahead of them and a second table behind, as Space Setup labels them."""
    world.apply(Room(anchors=[*world.anchors.values(),
        Anchor(id="window_frame_1", label="window_frame", center=Vec3(x=0.5, y=1.4, z=4), size=Vec3(x=1, y=1.2, z=0),
               yaw=180),
        Anchor(id="table_2", label="table", center=Vec3(x=0, y=0.4, z=-3), size=Vec3(x=1, y=0.8, z=0.6), yaw=0),
    ]))
    return world


def test_she_names_things_by_id_word_or_the_word_her_context_reads():
    world = with_window(room_world(her=(0, 0, 1.8)))
    assert world.find("table_2").id == "table_2"
    assert world.find("table").id == "table_1"  # the nearer of two, to her
    assert world.find("window").id == "window_frame_1"
    assert world.find("window_1").id == "window_frame_1"  # her context reads it "window_frame_1 (window)"
    assert world.find("couch_9") is None  # a made-up index is not the couch
    assert world.find("wall_face") is None  # structure isn't something she points at


def test_gestures_come_from_her_motion_vocabulary():
    world = room_world()
    nodding, _ = from_tag(Body("gesture", "nodding"), world)
    assert (nodding.name, nodding.target, nodding.duration) == ("nod", None, 0.0)
    assert from_tag(Body("gesture", "twirl"), world) == (None, "unknown gesture 'twirl'")
    at_them, _ = from_tag(Body("gesture", "nod:user"), world)
    assert (at_them.name, at_them.target) == ("nod", None)  # a nod at someone is just a nod
    gasp, _ = from_tag(Vocal("gasp"), world)
    assert gasp.name == "gasp"


def test_point_and_wave_aim_at_things_in_the_room():
    world = with_window(room_world())
    point, _ = from_tag(Body("gesture", "point:window"), world)
    assert (point.name, point.target.kind, point.target.anchor) == ("point", "anchor", "window_frame_1")
    assert point.duration == pytest.approx(0.6)  # the manifest's hold
    at_them, _ = from_tag(Body("gesture", "pointing:you"), world)
    assert (at_them.name, at_them.target.kind) == ("point", "user")
    assert from_tag(Body("gesture", "point"), world)[0].target is None
    wave, _ = from_tag(Body("gesture", "wave"), world)
    assert wave.target.kind == "user"  # a wave is at the person unless she says otherwise
    assert from_tag(Body("gesture", "point:couch_9"), world) == (None, "point target 'couch_9' isn't in the room")


def test_looks_written_as_gestures_are_looks():
    world = room_world()
    back, _ = from_tag(Body("gesture", "look:user"), world)
    assert (back.layer, back.target.kind, back.duration) == ("gaze", "user", 0)
    glance, _ = from_tag(Body("gesture", "glance_at:table"), world, look_seconds=2.5)
    assert (glance.layer, glance.target.anchor, glance.duration) == ("gaze", "table_1", 2.5)


def test_come_here_and_moves_written_as_gestures():
    world = room_world()
    come, _ = from_tag(Body("move", "walk_to:them"), world)
    assert (come.action, come.target.kind) == ("walk_to", "user")
    assert from_tag(Body("move", "sit_on:user"), world) == (None, "can't sit_on the user")
    sit, _ = from_tag(Body("gesture", "sit_on:couch_1"), world)
    assert (sit.layer, sit.action, sit.target.anchor) == ("locomotion", "sit_on", "couch_1")
    assert from_tag(Body("gesture", "shrug"), world)[0].layer == "gesture"


def test_her_repeated_gestures_are_dropped():
    import asyncio

    from server.voice.body import BodyBridge, TagCueFrame

    bridge = BodyBridge(world=room_world(), cfg=CFG)
    pushed = []

    async def push(frame, direction=None):
        pushed.append(frame)

    bridge.push_frame = push
    for _ in range(3):
        asyncio.run(bridge._tag(TagCueFrame(event=Body("gesture", "shrug"), offset=0)))
    asyncio.run(bridge._tag(TagCueFrame(event=Body("gesture", "nod"), offset=0)))
    assert [f.message["name"] for f in pushed] == ["shrug", "nod"]


def test_gesture_cues_lead_their_word_by_the_preparation_and_cool_down_per_gesture():
    import asyncio

    from server.voice.body import BodyBridge, TagCueFrame

    bridge = BodyBridge(world=room_world(), cfg=CFG)
    pushed = []

    async def push(frame, direction=None):
        pushed.append(frame)

    bridge.push_frame = push
    asyncio.run(bridge._tag(TagCueFrame(event=Body("gesture", "shrug"), offset=4)))
    asyncio.run(bridge._tag(TagCueFrame(event=Body("look", "table_1"), offset=9)))
    assert [(f.message["name"] or f.message["action"], f.offset, f.lead) for f in pushed] == [
        ("shrug", 4, pytest.approx(0.38)), ("look_at", 9, 0.0)]
    bridge._last_gesture["shrug"] -= CFG["repeat_gesture_secs"] + 1  # past the usual cooldown, not a shrug's
    asyncio.run(bridge._tag(TagCueFrame(event=Body("gesture", "shrug"), offset=0)))
    assert len(pushed) == 2


def eye_contact(phase_events, seconds=120.0, seed=3) -> float:
    """Share of time her gaze is on them, as the headset would play the director's intents (a timed glance
    returns to them when it ends)."""
    world = room_world()
    rec = Recorder(world, seed=seed)
    d = rec.director
    phase_events(d, 0.0)
    on_user, t, step = 0.0, 0.0, 0.2
    current, until = "user", float("inf")
    seen = 0
    while t < seconds:
        d.tick(t)
        for intent in rec.sent[seen:]:
            if intent.layer == "gaze":
                current = intent.target.kind
                until = t + intent.duration if intent.duration else float("inf")
        seen = len(rec.sent)
        if t >= until:
            current, until = "user", float("inf")
        on_user += step if current == "user" else 0.0
        t += step
    return on_user / seconds


def test_eye_contact_is_human_not_a_stare():
    listening = eye_contact(lambda d, t: d.user_started(t))
    speaking = eye_contact(lambda d, t: d.bot_started(t))
    lull = eye_contact(lambda d, t: (d.bot_started(t), d.bot_stopped(t)))
    assert 0.6 <= listening <= 0.9, listening
    assert 0.4 <= speaking <= 0.75, speaking
    assert lull <= 0.5, lull
    assert speaking < listening


def test_qwens_cues_go_where_her_voice_reaches_their_word():
    import asyncio

    from pipecat.frames.frames import LLMFullResponseEndFrame, OutputTransportMessageFrame, TTSAudioRawFrame
    from pipecat.processors.frame_processor import FrameDirection

    from server.voice.speech import SpokenCues

    cues = SpokenCues(sample_rate=1000, chars_per_second=10)  # a character every 100 samples
    pushed = []

    async def push(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    cues.push_frame = push

    async def run():
        down = FrameDirection.DOWNSTREAM
        await cues.process_frame(SpeechCueFrame(message={"name": "shrug"}, offset=5), down)
        await cues.process_frame(TTSAudioRawFrame(audio=bytes(2 * 300), sample_rate=1000, num_channels=1), down)
        await cues.process_frame(SpeechCueFrame(message={"name": "late"}, offset=2), down)  # written after its audio
        await cues.process_frame(SpeechCueFrame(message={"name": "end"}, offset=99), down)
        await cues.process_frame(TTSAudioRawFrame(audio=bytes(2 * 300), sample_rate=1000, num_channels=1), down)
        await cues.process_frame(LLMFullResponseEndFrame(), down)

    asyncio.run(run())
    shape = [f.message["name"] if isinstance(f, OutputTransportMessageFrame) else len(f.audio) // 2
             for f in pushed if isinstance(f, (OutputTransportMessageFrame, TTSAudioRawFrame))]
    assert shape == [300, "late", 200, "shrug", 100, "end"]
