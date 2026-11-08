"""Cooperative, bounded control plans for explicit movement requests. Ordinary conversation stays generative.

This is a named-action grammar, not a claim to understand arbitrary exercise descriptions. Unknown/ambiguous
steps produce clarification before any step executes. All plans are preflighted and capped at twelve steps.
"""
import re
import uuid
from dataclasses import dataclass

from server.body.motions import find_motion
from server.body.world import SEATS, WorldState, LABEL_ALIASES, LABEL_WORDS
from server.protocol.messages import ActionSequence, Intent, Target


@dataclass
class ControlReply:
    text: str
    plan: ActionSequence | None = None


EXERCISE_WORDS = [
    (r'\b(?:split|splits)\b', 'split'), (r'\b(?:squat|squats)\b', 'squat'),
    (r'\b(?:dance|dancing)\b', 'slow_dance'), (r'\b(?:hop|hops|hopping)\b', 'hop'),
    (r'\b(?:stretch|stretching)\b', 'stretch_overhead'),
    (r'\b(?:lower|lowering)\b.*\barms?\b|\barms?\s+down\b', 'lower_arms'),
    (r'\b(?:left arm|left hand)\b', 'raise_left_arm'), (r'\b(?:right arm|right hand)\b', 'raise_right_arm'),
    (r'\barms?\b.*\b(?:side|sides|out)\b', 'arms_out'),
    (r'\barms?\b.*\b(?:forward|front)\b', 'arms_forward'),
    (r'\b(?:arms|hands)\b.*\b(?:up|overhead|air|above)\b', 'arms_overhead'),
    (r'\b(?:raise|lift)\b.*\b(?:arms|hands)\b', 'arms_overhead'),
]
NUMBERS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'once': 1, 'twice': 2}
START = re.compile(r'^(?:(?:okay|ok|yes|first|please|now|then|finally)[, ]+|(?:can|could|would|will) you\s+|i (?:want|would like) you to\s+)*', re.I)
COMMAND = re.compile(r'^(?:do|perform|try|show|dance|hop|squat|split|stretch|raise|lift|lower|put|hold|wave|point|nod|look|turn|go|walk|come|stand|sit|get up|stop|cancel)\b', re.I)


def resolve_object(world, phrase):
    phrase = re.sub(r'\b(?:the|a|an|your|please|for me|and stand there)\b', '', phrase).strip(' .?!')
    if re.search(r'\b(?:drapes|curtains|pillow|rug|cushion)\b', phrase):
        return None, "I can't reliably identify that item in the room. Which known object do you mean?"
    direct = world.find(phrase.replace(' ', '_'))
    # Explicit IDs are unambiguous. Otherwise do not silently pick between two similar windows/chairs.
    if direct and phrase.replace(' ', '_') in world.anchors:
        return direct, ''
    words = set(re.findall(r'[\w]+', phrase))
    label_words = {LABEL_ALIASES.get(w, w) for w in words}
    for label, spoken in LABEL_WORDS.items():
        if spoken in phrase or (label == 'window_frame' and 'window' in words):
            label_words.add(label)
    matches = [a for a in world.anchors.values() if a.label in label_words]
    if len(matches) == 1:
        return matches[0], ''
    if len(matches) > 1:
        if 'nearest' in words or 'closest' in words:
            origin = world.body.position if world.body else world.head.head_position if world.head else None
            if origin:
                return min(matches, key=lambda a: (a.center.x-origin.x)**2 + (a.center.z-origin.z)**2), ''
        if ('left' in words or 'right' in words) and world.head:
            import math
            yaw = math.radians(world.user_yaw())
            rx, rz = math.cos(yaw), -math.sin(yaw)
            return sorted(matches, key=lambda a: (a.center.x-world.head.head_position.x)*rx + (a.center.z-world.head.head_position.z)*rz,
                          reverse='right' in words)[0], ''
        return None, 'There is more than one of those. Which one do you mean?'
    return None, "I can't identify that object in the room yet. Could you name a known target?"


def control_request(text: str, world: WorldState) -> ControlReply | None:
    original = text.strip()
    clean = START.sub('', original.lower()).strip()
    if re.match(r'^(?:do (?:you|i|we|they)\b|look[, ]+(?:i|we)\b)', clean):
        return None
    if not COMMAND.match(clean):
        return None
    if re.fullmatch(r'(?:stop|cancel)(?: (?:moving|the sequence|the movements|that|everything))?[.!?]*', clean):
        return ControlReply("Okay, stopping.", ActionSequence(id='plan-' + uuid.uuid4().hex, cancel=True))
    if not world.connected:
        return ControlReply("My avatar isn't connected yet, so I can't move it.")
    if re.search(r'\bwhile\b|\bat the same time\b', clean):
        return ControlReply("I can do those movements one after another, but not simultaneously yet.")
    parts = [START.sub('', s).strip(' .?!') for s in re.split(r'\s*(?:[,;]|\band then\b|\bthen\b|\bafter that\b|\band finally\b|\bfinally\b|\bfollowed by\b|\band\b)\s*', clean) if s.strip()]
    steps = []
    for part in parts:
        action, target, name = None, None, ''
        duration = 0.0
        exercise = next((n for pattern, n in EXERCISE_WORDS if re.search(pattern, part)), None)
        if exercise:
            motion = find_motion(exercise)
            action, name = 'exercise', exercise
            seconds = re.search(r'\bfor (\d+) seconds?\b', part)
            if seconds:
                if float(seconds[1]) > 20:
                    return ControlReply("I can hold one movement for up to twenty seconds. Please use a shorter duration.")
                duration = min(20, max(motion.length, float(seconds[1])))
        elif re.fullmatch(r'(?:stand(?: up| there)?|stay there|get up|return to (?:standing|neutral))', part):
            action = 'stand'
        elif (match := re.match(r'(?:look(?: down)?(?: at| towards?)?|turn (?:your head )?(?:to|towards?)) (.+)', part)):
            anchor, error = resolve_object(world, match[1])
            if error:
                return ControlReply(error)
            action, target = 'look_at', Target(kind='anchor', anchor=anchor.id)
            duration = 2.0
        elif (match := re.match(r'(?:sit(?: down)? on|walk to|go to|go (?:and )?stand (?:near|beside|next to)|stand (?:near|beside|next to)) (.+)', part)):
            anchor, error = resolve_object(world, match[1])
            if error:
                return ControlReply(error)
            action = 'sit_on' if part.startswith('sit') else 'walk_to'
            if action == 'sit_on' and anchor.label not in SEATS and not anchor.seats:
                return ControlReply("That object isn't a known seat. Could you choose a couch, chair, or bed?")
            target = Target(kind='anchor', anchor=anchor.id)
        elif re.fullmatch(r'(?:wave|nod|shrug|shake (?:your )?head)(?: (?:at me|for me))?', part):
            name = 'shake_head' if part.startswith('shake') else part.split()[0]
            action = 'gesture'
        else:
            return ControlReply("I don't have that movement or instruction pattern yet. I can raise or stretch my arms, squat, split, dance slowly, hop, look, walk, and use known seats.")
        repeat = 1
        count = re.search(r'\b(once|twice|one|two|three|four|five|\d+)\b', part)
        if count and not re.search(r'\bfor \d+ seconds?\b', part):
            repeat = NUMBERS.get(count[1], int(count[1]) if count[1].isdigit() else 1)
        if repeat > 5 or repeat < 1 or len(steps) + repeat > 12:
            return ControlReply("Please keep a sequence to twelve steps and no more than five repetitions per movement.")
        for _ in range(repeat):
            steps.append(Intent(id='step-' + uuid.uuid4().hex, layer='gaze' if action=='look_at' else 'gesture' if action=='gesture' else 'locomotion',
                action=action, target=target, name=name, duration=duration, source='brain'))
    if 'action_sequences_v1' not in world.hello.capabilities:
        return ControlReply("This avatar build doesn't support ordered movement plans yet. It needs the updated client.")
    total = sum((s.duration or find_motion(s.name).length) if s.action=='exercise' else 12 for s in steps)
    if total > 90:
        return ControlReply("That sequence is too long for one request. Please split it into shorter parts.")
    plan = ActionSequence(id='plan-' + uuid.uuid4().hex, steps=steps)
    world.active_sequence = plan.id
    return ControlReply("Okay, I'll do that." if len(steps)==1 else "Okay, I'll do those in order.", plan)
