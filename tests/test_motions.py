import pytest
from pydantic import ValidationError

from server.body.motions import find_motion, load_motions, motions, prompt_vocabulary


def test_every_motion_loads_with_its_phases():
    table = motions()
    assert list(table)[:5] == ["shrug", "nod", "shake_head", "wave", "point"]
    for motion in table.values():
        assert (motion.length > 0 and motion.clearance_radius > 0) if motion.source == "exercise" else (motion.prep > 0 and motion.retract > 0)
    point = table["point"]
    assert point.prep == pytest.approx((0.43 - 0.26) * 4.7, abs=1e-3)  # from where the stroke is in the clip
    assert point.mirror and point.contact == "right_index" and point.target == "optional"


def test_her_sounds_have_motions():
    from server.brain.tags import VOCAL_SOUNDS

    assert all(find_motion(sound) for sound in VOCAL_SOUNDS)


def test_aliases_find_their_motion():
    assert find_motion("shrugging").name == "shrug"
    assert find_motion("point_at").name == "point"
    assert find_motion("twirl") is None


def test_the_brain_is_told_the_listed_gestures_and_which_aim():
    vocabulary = prompt_vocabulary()
    assert vocabulary["aimed"] == "wave or point"
    assert all(name in vocabulary["gestures"] for name in ["point", "split", "slow_dance", "arms_overhead", "hop"])


def test_a_broken_manifest_is_refused(tmp_path):
    path = tmp_path / "motions.yaml"
    path.write_text("nod: {source: bone, mask: head, prep: 0.2, retract: 0.2, aliases: [agree]}\n"
                    "shake_head: {source: bone, mask: head, prep: 0.1, retract: 0.8, aliases: [agree]}\n")
    with pytest.raises(ValueError, match="used twice"):
        load_motions(path)
    path.write_text("wave: {source: clip, mask: right_arm, clip: wave, length: 4, stroke_at: 0.5, stroke_end: 0.4, "
                    "clip_end: 0.9}\n")
    with pytest.raises(ValidationError):
        load_motions(path)
