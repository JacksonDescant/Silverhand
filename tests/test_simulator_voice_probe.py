from scripts.simulator_voice_probe import UnityAudioProbe


def probe(native=(), voice=()):
    # The analysis has no need to construct a native RTC client.
    result = object.__new__(UnityAudioProbe)
    result.native_messages = list(native)
    result.her_voice = list(voice)
    result.received = []
    return result


def test_non_unity_acknowledgement_cannot_pass_the_motor_check():
    p = probe(voice=[(2, 900)])
    p.received = [(3, {"type": "intent_status", "id": "walk", "status": "arrived"})]
    assert p.movement_result("walk", 1)["status"] == "missing"


def test_native_failure_remains_a_failure_even_if_audio_arrives():
    p = probe([(3, {"type": "intent_status", "id": "sit", "status": "failed", "reason": "no path"})], [(2, 900)])
    result = p.movement_result("sit", 1)
    assert result["status"] == "failed"
    assert result["reason"] == "no path"


def test_overlap_excludes_silence_and_audio_outside_the_actual_movement():
    p = probe([(3, {"type": "intent_status", "id": "walk", "status": "arrived"})],
              [(0.9, 900), (1.5, 0), (2, 900), (2.5, 800), (3.1, 900)])
    assert p.movement_result("walk", 1)["voice_overlap_frames"] == 2
