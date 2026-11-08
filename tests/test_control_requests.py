import pytest

from server.body.requests import control_request
from server.protocol.messages import ActionSequence, IntentStatus, to_wire, parse_server
from tests.test_body import room_world, with_window


def ready():
    w = room_world()
    w.hello.capabilities = ['action_sequences_v1', 'exercise_motor_v1']
    return w


@pytest.mark.parametrize('instruction,names', [
    ('Raise your right arm, then hop twice, then dance slowly, and finally do a split.', ['raise_right_arm','hop','hop','slow_dance','split']),
    ('Stretch her arms in the air', ['stretch_overhead']),
    ('Can you put your arms out to the sides then lower your arms?', ['arms_out','lower_arms']),
    ('Please raise your left arm', ['raise_left_arm']),
    ('Raise both arms overhead', ['arms_overhead']),
    ('Do a squat, then wave', ['squat','wave']),
])
def test_cooperative_order_and_repetition(instruction, names):
    result = control_request(instruction, ready())
    assert result.plan and [s.name for s in result.plan.steps] == names
    assert parse_server(to_wire(result.plan)) == result.plan
    assert 'not doing' not in result.text.lower()


def test_unknown_step_never_runs_a_partial_plan():
    result = control_request('Hop then do a backflip', ready())
    assert result.plan is None and 'yet' in result.text


def test_unknown_seat_and_ambiguous_target_ask_instead_of_substituting():
    assert control_request('Sit on the pillow next to the couch', ready()).plan is None
    w = with_window(ready())
    assert control_request('Walk to the window', w).plan.steps[0].target.anchor == 'window_frame_1'
    w.anchors['window_frame_2'] = w.anchors['window_frame_1'].model_copy(update={'id':'window_frame_2'})
    assert control_request('Walk to the window', w).plan is None


def test_cancel_and_completion_update_active_plan():
    w = ready()
    result = control_request('Hop', w)
    assert w.active_sequence == result.plan.id
    w.apply(IntentStatus(id=result.plan.id, status='failed', reason='need clearer floor'))
    assert w.active_sequence is None and 'clearer floor' in w.context()[0]['last_action']
    assert control_request('Stop moving', w).plan.cancel


def test_bounds_and_old_clients():
    assert control_request('Hop 9 times', ready()).plan is None
    w = ready(); w.hello.capabilities = []
    assert 'updated client' in control_request('Hop', w).text


@pytest.mark.parametrize('text', ['Do you like hiking?', 'Do I enjoy hiking?', 'How was your day?', 'Look, I am tired.'])
def test_normal_conversation_is_not_a_control(text):
    assert control_request(text, ready()) is None


def test_long_hold_asks_for_shorter_request_instead_of_silently_clamping():
    result = control_request('Stretch your arms for 60 seconds', ready())
    assert result.plan is None and 'twenty seconds' in result.text


def test_voice_control_sends_plan_before_cooperative_acknowledgement(tmp_path):
    import asyncio
    from pipecat.frames.frames import LLMTextFrame, OutputTransportMessageUrgentFrame
    from tests.test_memory_brain import processor
    from server.memory.store import MemoryStore

    async def run():
        brain, model = processor(MemoryStore(tmp_path/'memory.db'))
        world = ready()
        brain._body_control = lambda text: control_request(text, world)
        pushed = []
        async def capture(frame, *args, **kwargs): pushed.append(frame)
        brain.push_frame = capture
        await brain._respond('Raise your right arm then stretch both arms overhead')
        plan = next(f for f in pushed if isinstance(f, OutputTransportMessageUrgentFrame))
        assert plan.message['type'] == 'action_sequence'
        assert [s['name'] for s in plan.message['steps']] == ['raise_right_arm','stretch_overhead']
        assert 'in order' in ''.join(f.text for f in pushed if isinstance(f, LLMTextFrame))
        assert not model.calls
        await brain._respond('Do a backflip')
        assert 'yet' in ''.join(f.text for f in pushed if isinstance(f, LLMTextFrame))
    asyncio.run(run())


def test_sequence_rejects_cancel_payload_and_mismatched_layers():
    from pydantic import ValidationError
    from server.protocol.messages import Intent
    with pytest.raises(ValidationError):
        ActionSequence(id='cancel', cancel=True, steps=[Intent(id='one', layer='locomotion', action='stand')])
    with pytest.raises(ValidationError):
        ActionSequence(id='bad', steps=[Intent(id='one', layer='gaze', action='exercise', name='hop')])
