"""The director: what her body does when her words don't say. It runs on the CPU, never the LLM.

The brain moves her with tags (`<move=sit_on:couch_1>`); everything else comes from here, driven by the flow of
the conversation and where everyone is:
- gaze: on them most of the time while they talk, less while she talks (she looks away as a thought starts),
  away while she works out what to say; in a lull mostly elsewhere: things in the room, a resting spot, now and
  then them;
- nods at their mid-turn pauses, rate-limited;
- placement: keeps a comfortable distance; in a lull, drifts out of the middle of their view; after a long lull,
  sits down if there's a seat nearby.
When the brain moves her, the director leaves her where she put herself for a while.

Every decision is passed to `log` with its reason, so the behaviour can be tuned from the session files.
Thresholds live in the `body:` section of server/config.yaml. Times are monotonic seconds passed in by the
caller, so the rules are testable without waiting.
"""

import math
import random
from collections.abc import Callable

from server.body.intents import next_id
from server.body.world import STRUCTURAL, WorldState, angle_diff, flat_distance, yaw_towards
from server.protocol.messages import Intent, Target, Vec3

PHASES = ("idle", "listening", "thinking", "speaking")


def _span(rng: random.Random, bounds) -> float:
    low, high = bounds if isinstance(bounds, (list, tuple)) else (bounds, bounds)
    return rng.uniform(low, high)


class BodyDirector:
    def __init__(self, world: WorldState, emit: Callable[[Intent], None], cfg: dict,
                 rng: random.Random | None = None, log: Callable[[dict], None] | None = None):
        self.world = world
        self._emit = emit
        self._cfg = cfg
        self._rng = rng or random.Random()
        self._log = log or (lambda entry: None)
        self.phase = "idle"
        self._last_activity: float | None = None  # last time anyone started or stopped speaking; set on the first tick
        self._pause_at: float | None = None  # their voice stopped mid-turn
        self._last_nod = -math.inf
        self._next_aversion = math.inf
        self._gaze_until = 0.0  # a timed glance is under way
        self._gaze_on_user = False  # the last gaze sent was "at them, until replaced"
        self._brain_gaze_until = 0.0
        self._brain_move_until = -math.inf
        self._last_move = -math.inf
        self._moving: str | None = None  # id of the director's locomotion intent in flight
        self._failures = 0
        self._side = 1  # which side of their gaze to drift to; flips after a failed walk
        self._backoff_until = 0.0

    # Conversation events, from the voice pipeline

    def user_started(self, now: float) -> None:
        self._set_phase("listening", now)
        self._pause_at = None
        self._next_aversion = now + _span(self._rng, self._cfg["gaze"]["listen_aversion_every_secs"])
        self._look_at_user("they started talking", now)

    def user_paused(self, now: float) -> None:
        if self.phase == "listening":
            self._pause_at = now

    def user_resumed(self, now: float) -> None:
        self._pause_at = None

    def user_turn_ended(self, now: float) -> None:
        self._set_phase("thinking", now)
        self._pause_at = None
        gaze = self._cfg["gaze"]
        if self._rng.random() < gaze["think_away_chance"] and (point := self._aside_point(up=True)):
            self._glance(Target(kind="point", point=point), gaze["think_away_secs"], "thinking what to say", now)

    def bot_started(self, now: float) -> None:
        self._set_phase("speaking", now)
        self._next_aversion = now + _span(self._rng, self._cfg["gaze"]["speak_aversion_every_secs"])
        self._look_at_user("she started speaking", now)

    def bot_stopped(self, now: float) -> None:
        if self.phase == "speaking":
            self._set_phase("idle", now)
            # she holds their eyes for a moment after finishing, as if handing them the turn
            self._glance(Target(kind="user"), _span(self._rng, self._cfg["gaze"]["after_speaking_secs"]),
                         "handing them the turn", now)

    def brain_intent(self, intent: Intent, now: float) -> None:
        """One of her own tags went to the body: don't override it."""
        if intent.layer == "locomotion":
            self._brain_move_until = now + self._cfg["brain_move_lock_secs"]
            self._moving = None
        elif intent.layer == "gaze":
            self._brain_gaze_until = now + (intent.duration or self._cfg["brain_look_secs"])
            self._gaze_on_user = intent.target is not None and intent.target.kind == "user"

    def intent_status(self, intent_id: str, status: str, now: float) -> None:
        if intent_id != self._moving or status in ("started",):
            return
        self._moving = None
        if status == "failed":
            self._failures += 1
            self._side = -self._side
            if self._failures >= 3:
                self._backoff_until = now + 60
                self._failures = 0
        elif status in ("arrived", "done"):
            self._failures = 0

    # The clock

    def tick(self, now: float) -> None:
        if not self.world.connected:
            return
        if self._last_activity is None:  # the session just started: that's not a lull
            self._last_activity = now
        self._nods(now)
        self._gaze(now)
        self._placement(now)

    # Rules

    def _nods(self, now: float) -> None:
        nod = self._cfg["nod"]
        if self.phase != "listening" or self._pause_at is None or now - self._pause_at < nod["pause_secs"]:
            return
        self._pause_at = None  # one chance per pause
        if now - self._last_nod >= nod["min_gap_secs"] and self._rng.random() < nod["chance"]:
            self._last_nod = now
            self._send(Intent(id=next_id("d"), layer="gesture", action="gesture", name="nod", source="director"),
                       "their mid-turn pause", now)

    def _gaze(self, now: float) -> None:
        """Eye contact the way people do it: ~60-70% while listening, less while talking (speakers look away as a
        thought starts), and in a quiet moment mostly resting elsewhere with the odd glance at them. Constant eye
        contact read as staring in the headset (first MetaHuman session)."""
        if now < self._brain_gaze_until or now < self._gaze_until:
            return
        gaze = self._cfg["gaze"]
        if self.phase in ("listening", "speaking") and now >= self._next_aversion:
            key = "listen" if self.phase == "listening" else "speak"
            self._next_aversion = now + _span(self._rng, gaze[f"{key}_aversion_every_secs"])
            if point := self._aside_point(up=self.phase == "speaking" and self._rng.random() < 0.5):
                self._glance(Target(kind="point", point=point), _span(self._rng, gaze[f"{key}_aversion_secs"]),
                             f"looking away while {self.phase}", now)
        elif self.phase == "idle":
            self._lull_gaze(now)
        elif not self._gaze_on_user and now >= self._gaze_until:
            self._look_at_user("back to them", now)

    def _lull_gaze(self, now: float) -> None:
        """In a lull every look is timed, including the ones at them: a glance at them, at something in the room
        she can see without turning round (her head reaches `glance_reach_deg` either side; a glance at whatever
        was behind her swung her head round in a jerk, 2026-10-23), or a soft rest point in front of her."""
        gaze = self._cfg["gaze"]
        seconds = _span(self._rng, gaze["lull_glance_secs"])
        roll = self._rng.random()
        body = self.world.body
        things = [a for a in self.world.anchors.values() if a.label not in STRUCTURAL and body is not None and
                  abs(angle_diff(yaw_towards(body.position, a.center), body.yaw)) <= gaze["glance_reach_deg"]]
        if roll < gaze["lull_user_share"]:
            self._glance(Target(kind="user"), seconds, "glancing at them in a lull", now)
        elif things and roll < 1 - gaze["lull_rest_share"]:
            anchor = self._rng.choice(things)
            self._glance(Target(kind="anchor", anchor=anchor.id), seconds, "glancing around in a lull", now)
        elif point := self._rest_point():
            self._glance(Target(kind="point", point=point), seconds * 1.5, "resting her eyes in a lull", now)
        else:
            self._glance(Target(kind="user"), seconds, "glancing at them in a lull", now)

    def _rest_point(self) -> Vec3 | None:
        """A soft, unfocused spot: about two metres ahead of her, a little below eye level, slightly to one side."""
        body = self.world.body
        if body is None:
            return None
        yaw = math.radians(body.yaw + self._rng.uniform(-30, 30))
        p = body.position
        return Vec3(x=round(p.x + 2 * math.sin(yaw), 2), y=round(self._rng.uniform(0.6, 1.1), 2),
                    z=round(p.z + 2 * math.cos(yaw), 2))

    def _placement(self, now: float) -> None:
        world, place = self.world, self._cfg["placement"]
        if not (world.head and world.body) or self._moving or world.body.posture == "walking":
            return
        if now < self._brain_move_until or now < self._backoff_until or now - self._last_move < place["dwell_secs"]:
            return
        distance, lull = world.her_distance(), now - self._last_activity  # tick() set it
        sitting = world.body.posture == "sitting"

        if distance < place["too_close_m"] and self.phase != "speaking" and not sitting:
            self._walk(self._spot(bearing=world.her_bearing() or 0, distance=place["distance_m"][0]),
                       "too close to them", now)
        elif distance > place["too_far_m"] and self.phase != "idle":
            self._walk(self._spot(bearing=self._rng.uniform(-25, 25), distance=_span(self._rng, place["distance_m"])),
                       "too far away to talk", now)
        elif self.phase == "idle" and lull >= place["sit_after_secs"] and not sitting and (seat := self._seat()):
            self._send(Intent(id=next_id("d"), layer="locomotion", action="sit_on",
                              target=Target(kind="anchor", anchor=seat), source="director"),
                       f"a long lull, {seat} is near", now, moving=True)
        elif (self.phase == "idle" and lull >= place["drift_after_secs"] and not sitting
              and world.her_bearing() < place["periphery_deg"][0]):
            bearing = self._side * _span(self._rng, place["periphery_deg"])
            self._walk(self._spot(bearing=bearing, distance=_span(self._rng, place["distance_m"])),
                       "drifting out of the middle of their view in a lull", now)

    # Helpers

    def _set_phase(self, phase: str, now: float) -> None:
        self.phase = phase
        self._last_activity = now

    def _send(self, intent: Intent, reason: str, now: float, moving: bool = False) -> None:
        if moving:
            self._moving, self._last_move = intent.id, now
        self._emit(intent)
        target = intent.target.anchor or intent.target.kind if intent.target else ""
        self._log({"t": round(now, 2), "phase": self.phase, "action": intent.action, "name": intent.name,
                   "target": target, "reason": reason})

    def _look_at_user(self, reason: str, now: float) -> None:
        if self._gaze_on_user or now < self._brain_gaze_until:
            return
        self._gaze_on_user, self._gaze_until = True, 0.0
        self._send(Intent(id=next_id("d"), layer="gaze", action="look_at", target=Target(kind="user"),
                          source="director"), reason, now)

    def _glance(self, target: Target, seconds: float, reason: str, now: float) -> None:
        if now < self._brain_gaze_until:
            return
        self._gaze_on_user, self._gaze_until = False, now + seconds
        self._send(Intent(id=next_id("d"), layer="gaze", action="look_at", target=target, duration=round(seconds, 2),
                          source="director"), reason, now)

    def _walk(self, point: Vec3 | None, reason: str, now: float) -> None:
        if point:
            self._send(Intent(id=next_id("d"), layer="locomotion", action="walk_to", target=Target(kind="point",
                              point=point), speed="slow", source="director"), reason, now, moving=True)

    def _spot(self, bearing: float, distance: float) -> Vec3 | None:
        """A floor point `distance` m from them, `bearing` degrees off their gaze. The headset snaps it to the NavMesh."""
        head, yaw = self.world.head, self.world.user_yaw()
        if head is None or yaw is None:
            return None
        angle = math.radians(yaw + bearing)
        p = head.head_position
        return Vec3(x=round(p.x + distance * math.sin(angle), 2), y=0.0, z=round(p.z + distance * math.cos(angle), 2))

    def _aside_point(self, up: bool) -> Vec3 | None:
        """Somewhere just off their face, from where she stands: up and to the side when thinking, else to the side."""
        world = self.world
        if not (world.head and world.body):
            return None
        her, them = world.body.position, world.head.head_position
        yaw = math.radians(yaw_towards(her, them) + self._rng.choice((-1, 1)) * self._rng.uniform(25, 40))
        eye = them.y if world.body.posture != "sitting" else them.y - 0.4
        return Vec3(x=round(her.x + 1.5 * math.sin(yaw), 2), y=round(eye + (0.35 if up else -0.25), 2),
                    z=round(her.z + 1.5 * math.cos(yaw), 2))

    def _seat(self) -> str | None:
        world, place = self.world, self._cfg["placement"]
        seats = [a for a in world.seats() if flat_distance(a.center, world.body.position) <= place["seat_within_m"]]
        if not seats:
            return None
        # prefer the seat nearest her that isn't the one they're sitting on
        theirs = world.anchor_under(world.head.head_position, {a.label for a in seats}) if world.head else None
        free = [a for a in seats if not theirs or a.id != theirs.id or a.label == "couch"]
        best = min(free or seats, key=lambda a: flat_distance(a.center, world.body.position))
        return best.id

