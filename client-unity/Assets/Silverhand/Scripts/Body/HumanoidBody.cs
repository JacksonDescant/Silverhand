using System.Collections;
using System.Collections.Generic;
using System.Linq;
using Meta.XR.MRUtilityKit;
using Silverhand.Net;
using Silverhand.Protocol;
using Silverhand.World;
using UnityEngine;
using UnityEngine.AI;

namespace Silverhand.Body
{
    /// <summary>
    /// Her body's motor layer: it carries out the intents the Mac sends (protocol/README.md) and decides nothing
    /// itself. Three layers run side by side, each replaced only by an intent on the same layer:
    /// - locomotion: walk on the room's NavMesh (MRUK SceneNavigation), sit on a couch seat, lean on a wall or
    ///   table, stand up, turn;
    /// - gaze: head and eyes on the user by default (humanoid IK); glances at anchors or points for a while;
    /// - gesture: her motion vocabulary (protocol/motions.yaml): nods, head shakes, shrugs, laughs and sighs done on her
    ///   bones (BoneGestures); a wave or a point is a right-arm clip, played by its phases (sped up so its stroke lands
    ///   on her word, held a moment if asked). A point aims her hand along the line to its target by IK, and she looks
    ///   where she points or waves. Either plays over whatever else she's doing. Cut off, she lets go of all of them
    ///   at once.
    /// Between intents: she turns to face the user when they've moved round her. Standing, her body is real
    /// conversation mocap (the Stance layer): calm clips while she listens or idles, talking clips while her
    /// voice is playing, crossfaded one into the next, with her arms resting (QuietArms) except for the gestures of
    /// some of the phrases she says. Without the mocap she shifts her weight now and then and
    /// moves her upper body while she talks (from her voice's loudness).
    /// Reports body_state (5 Hz and on change) and intent_status. Animator parameters come from
    /// Editor/BodyAnimation.cs.
    /// </summary>
    [RequireComponent(typeof(Animator), typeof(NavMeshAgent))]
    public class HumanoidBody : MonoBehaviour
    {
        [SerializeField] SilverhandConnection connection;
        [SerializeField] RoomReporter room;
        [SerializeField] SceneNavigation navigation;
        [Tooltip("The user's head: the camera rig's centre eye.")]
        [SerializeField] Transform head;
        [Tooltip("The speed (m/s) at which the walk clip's feet don't slide.")]
        [SerializeField] float walkClipSpeed = 1.2f;
        [Tooltip("Seated: how far in front of the seat point her root (between the feet) goes.")]
        [SerializeField] float seatedFeetForward = 0.3f;
        [Tooltip("How far in front of a seat she stops before turning to sit.")]
        [SerializeField] float seatApproach = 0.55f;
        [Tooltip("Turn to face the user when they're further than this off her front, while she's idle.")]
        [SerializeField] float faceUserBeyondDegrees = 55f;
        [Tooltip("While she's quiet, how far her arms settle from the mocap toward a resting pose (0..1). The mocap's " +
                 "speaker holds her hands up in front of her nearly all the time.")]
        [SerializeField] float quietArms = 0.9f;
        [Tooltip("While she talks, how far her arms rest toward the resting pose between gestures (0..1).")]
        [SerializeField] float talkingArms = 0.8f;
        [Tooltip("How far they stay toward it while she gestures: the mocap's speaker gestures bigger than she should (0..1).")]
        [SerializeField] float gesturingArms = 0.35f;
        [Tooltip("The chance that she gestures with a phrase she starts (her voice after a pause), for a second or few.")]
        [SerializeField, Range(0f, 1f)] float gestureChance = 0.5f;
        [Tooltip("How far her fingers hold a relaxed pose over the mocap, whose finger capture splays and hyper-extends " +
                 "them (0..1). A wave or a point still shapes her right hand.")]
        [SerializeField] float relaxedFingers = 0.75f;
        [Tooltip("Seconds of silence in her voice before her body goes from talking back to calm.")]
        [SerializeField] float talkHangover = 1.2f;

        const float StanceFade = 1f;
        const float PhrasePause = 0.25f;  // a pause in her voice this long, and what follows is a new phrase

        // A relaxed indoor walk is ~1 m/s; slower than ~0.7 the walk clip has to play in slow motion.
        static readonly Dictionary<string, float> Speeds = new() { ["slow"] = 0.7f, ["normal"] = 1.0f, ["brisk"] = 1.3f };
        static readonly int SpeedId = Animator.StringToHash("Speed"), WalkRateId = Animator.StringToHash("WalkRate"),
            SittingId = Animator.StringToHash("Sitting"), LeaningId = Animator.StringToHash("Leaning"),
            TalkVariantId = Animator.StringToHash("TalkVariant"), FidgetId = Animator.StringToHash("Fidget"),
            FidgetIndexId = Animator.StringToHash("FidgetIndex"), TurnLeftId = Animator.StringToHash("TurnLeft"),
            TurnRightId = Animator.StringToHash("TurnRight"), GestureSpeedId = Animator.StringToHash("GestureSpeed");

        Animator _anim;
        SeatedPoseFitter _seatFit;
        ExerciseMotor _exercise;
        int _gestureGeneration;
        NavMeshAgent _agent;
        BoneGestures _bones;
        int _talkingLayer = -1;
        float _talkWeight;

        int _stanceLayer = -1, _armsLayer = -1, _fingersLayer = -1;
        readonly List<int> _calmClips = new(), _talkClips = new();
        readonly Dictionary<int, string> _clipNames = new();
        float _stanceWeight, _armsWeight;
        bool _stanceTalking;
        int _stanceClip;
        float _voiceAt = -100f;
        float _quietFor, _gestureUntil;  // her voice's current pause; when the gestures of what she's saying end

        Intent _locomotion;
        Coroutine _routine;
        bool _busy;  // in a scripted move (sitting down, standing up, turning)
        string _poseFailure;
        string _posture = BodyStatePosture.Standing;
        string _anchor;
        Vector3 _standSpot;  // where she stands up to from a seat or a lean
        float _nextState;
        float _nextFidget;

        Vector3 _gazePoint, _lookedAt;  // where her head and eyes are aimed next; where the IK aimed them this frame
        float _gazeYaw, _gazePitch, _gazeDistance = 1.5f;  // the same from her eyes: against her front (degrees), metres
        float _gazeYawSpeed, _gazePitchSpeed, _gazeDistanceSpeed;
        Transform _leftEye, _rightEye;
        const float GazeReach = 100f;  // degrees either side of her front her head and eyes can look
        Intent _gaze;
        float _gazeUntil, _brainGazeSince;
        bool _gazeOnUser = true;

        int _gestureLayer = -1;
        MotionSpec _clip;  // the arm clip playing on the Gestures layer
        float _clipSince, _clipHold, _clipHeldSince = -1f, _clipPhase;
        Target _gestureLook, _aim;  // where a gesture is directed: she looks there; a point aims her hand there
        float _gestureLookSince, _gestureLookUntil;
        Vector3 _aimPoint;
        float _aimWeight, _armLength;
        float _hushUntil;  // just cut off: what's left of her voice in the buffer doesn't count as talking

        float _speakingSince = -1f;
        Transform _userObstacle;

        Transform User => head != null ? head : Camera.main.transform;

        void Awake()
        {
            _anim = GetComponent<Animator>();
            _seatFit = GetComponent<SeatedPoseFitter>() ?? gameObject.AddComponent<SeatedPoseFitter>();
            _exercise = GetComponent<ExerciseMotor>() ?? gameObject.AddComponent<ExerciseMotor>();
            _agent = GetComponent<NavMeshAgent>();
            _bones = GetComponent<BoneGestures>();
            _agent.updateRotation = false;
            _agent.enabled = false;  // until the room's NavMesh exists
            _talkingLayer = _anim.GetLayerIndex("Talking");
            _stanceLayer = _anim.GetLayerIndex("Stance");
            _armsLayer = _anim.GetLayerIndex("QuietArms");
            _fingersLayer = _anim.GetLayerIndex("Fingers");
            if (_fingersLayer >= 0)
                _anim.SetLayerWeight(_fingersLayer, relaxedFingers);
            _gestureLayer = _anim.GetLayerIndex("Gestures");
            _leftEye = _anim.GetBoneTransform(HumanBodyBones.LeftEye);
            _rightEye = _anim.GetBoneTransform(HumanBodyBones.RightEye);
            var upper = _anim.GetBoneTransform(HumanBodyBones.RightUpperArm);
            var lower = _anim.GetBoneTransform(HumanBodyBones.RightLowerArm);
            var hand = _anim.GetBoneTransform(HumanBodyBones.RightHand);
            if (upper != null && lower != null && hand != null)
                _armLength = Vector3.Distance(upper.position, lower.position) + Vector3.Distance(lower.position, hand.position);
            if (_stanceLayer >= 0)
            {
                StanceClips("calm", _calmClips);
                StanceClips("talk", _talkClips);
                if (_calmClips.Count == 0)
                    _stanceLayer = -1;
                Debug.Log($"[Silverhand] stance mocap: {_calmClips.Count} calm, {_talkClips.Count} talking clips");
            }
        }

        void StanceClips(string kind, List<int> into)
        {
            for (var i = 0; ; i++)
            {
                var state = Animator.StringToHash($"{kind}_{i:00}");
                if (!_anim.HasState(_stanceLayer, state))
                    return;
                into.Add(state);
                _clipNames[state] = $"{kind}_{i:00}";
            }
        }

        void Start()
        {
            connection.MessageReceived += OnMessage;
            connection.Connected += () => _nextState = 0f;
            navigation.OnNavMeshInitialized.AddListener(OnNavMesh);

            var ahead = Vector3.ProjectOnPlane(User.forward, Vector3.up).normalized;
            transform.position = new Vector3(User.position.x, 0f, User.position.z) + ahead * 1.6f;
            transform.rotation = Quaternion.LookRotation(-ahead);
            _gazePoint = User.position;
            _nextFidget = Time.time + Random.Range(15f, 30f);

            // She walks round the user, not through them.
            _userObstacle = new GameObject("User (obstacle)").transform;
            var obstacle = _userObstacle.gameObject.AddComponent<NavMeshObstacle>();
            obstacle.shape = NavMeshObstacleShape.Capsule;
            obstacle.radius = 0.3f;
            obstacle.height = 1.8f;
            obstacle.center = Vector3.up * 0.9f;
        }

        void OnNavMesh()
        {
            if (NavMesh.SamplePosition(transform.position, out var hit, 3f, NavMesh.AllAreas))
            {
                _agent.enabled = true;
                _agent.Warp(hit.position);
                Debug.Log($"[Silverhand] NavMesh ready; she's at {hit.position}");
            }
            else
            {
                Debug.LogWarning("[Silverhand] NavMesh built, but there's no floor near her");
            }
        }

        // Messages from the Mac

        void OnMessage(object message)
        {
            switch (message)
            {
                case Intent { Layer: IntentLayer.Gesture } gesture:
                    if (Gesture(gesture)) StartCoroutine(TrackGesture(gesture, _gestureGeneration));
                    else Status(gesture, IntentStatusStatus.Failed, "gesture is not available");
                    break;
                case Intent { Layer: IntentLayer.Gaze } gaze:
                    _gaze = gaze;
                    if (gaze.Source == IntentSource.Brain)
                        _brainGazeSince = Time.time;
                    _gazeUntil = gaze.Duration > 0f ? Time.time + gaze.Duration : float.MaxValue;
                    StartCoroutine(TrackGaze(gaze));
                    break;
                case Intent intent:
                    if (_exercise.Running)
                    {
                        _exercise.Cancel();
                        if (!_agent.enabled && NavMesh.SamplePosition(transform.position, out _, 0.2f, NavMesh.AllAreas)) _agent.enabled = true;
                    }
                    if (_locomotion != null)
                    {
                        Status(_locomotion, IntentStatusStatus.Interrupted);
                        if (_routine != null)
                            StopCoroutine(_routine);
                        _busy = false;
                    }
                    _locomotion = intent;
                    _routine = StartCoroutine(Locomote(intent));
                    break;
                case SpeakingState state:
                    _speakingSince = state.State == SpeakingStateState.Started ? Time.realtimeSinceStartup : -1f;
                    if (state.State == SpeakingStateState.Interrupted)
                        CutOff();
                    break;
            }
        }

        // Gestures

        bool Gesture(Intent intent)
        {
            if (intent.Name == null || !Motions.All.TryGetValue(intent.Name, out var motion))
                return false;
            var subtle = intent.Source == IntentSource.Director;
            if (motion.Source == MotionSource.Bone)
            {
                if (_bones == null || !_bones.Play(intent.Name, subtle, intent.Lead, intent.Duration))
                    return false;
            }
            else if (!PlayClip(motion, intent.Lead, intent.Duration))
            {
                return false;
            }
            if (intent.Target == null)
                return true;
            // People look where they point or wave, from the start of the gesture until it's done.
            var prep = intent.Lead > 0f ? intent.Lead : motion.Prep;
            var stroke = (motion.StrokeEnd - motion.StrokeAt) * motion.Length;
            _gestureLook = intent.Target;
            _gestureLookSince = Time.time;
            _gestureLookUntil = Time.time + prep + stroke + intent.Duration + 0.3f;
            _aim = motion.Contact != null ? intent.Target : null;
            return true;
        }

        IEnumerator TrackGesture(Intent intent, int generation)
        {
            Status(intent, IntentStatusStatus.Started);
            yield return null;
            while (generation == _gestureGeneration && ((_clip != null && _clip.Name == intent.Name) || (_bones != null && _bones.IsPlaying(intent.Name))))
                yield return null;
            Status(intent, generation == _gestureGeneration ? IntentStatusStatus.Done : IntentStatusStatus.Interrupted);
        }

        IEnumerator TrackGaze(Intent intent)
        {
            if (!TargetPoint(intent.Target, out _)) { Status(intent, IntentStatusStatus.Failed, "look target is not available"); yield break; }
            Status(intent, IntentStatusStatus.Started);
            var until = Time.time + (intent.Duration > 0 ? intent.Duration : 2f);
            while (_gaze == intent && Time.time < until) yield return null;
            Status(intent, _gaze == intent ? IntentStatusStatus.Done : IntentStatusStatus.Interrupted);
        }

        /// <summary>Starts an arm clip at its preparation, sped up (or slowed) so the stroke comes
        /// <paramref name="lead"/> seconds from now; ClipGesture plays the rest at its own pace.</summary>
        bool PlayClip(MotionSpec motion, float lead, float hold)
        {
            if (_gestureLayer < 0)
                return false;
            _clip = motion;
            _clipSince = Time.time;
            _clipHold = hold;
            _clipHeldSince = -1f;
            _aim = null;
            _anim.SetFloat(GestureSpeedId, lead > 0f ? Mathf.Clamp(motion.Prep / lead, 0.6f, 2f) : 1f);
            _anim.CrossFadeInFixedTime(motion.Name, 0.2f, _gestureLayer, motion.ClipStart * motion.Length);
            return true;
        }

        /// <summary>The arm clip's phases: its preparation at the speed PlayClip set, the stroke and retraction at
        /// their own pace, the stroke's end held if asked. Its exit transition (Editor/BodyAnimation.cs) takes it back
        /// to Empty at clip_end.</summary>
        void ClipGesture()
        {
            _clipPhase = 0f;
            if (_clip == null || Time.time - _clipSince < 0.1f)  // the crossfade hasn't begun yet
                return;
            var into = _anim.IsInTransition(_gestureLayer) ? _anim.GetNextAnimatorStateInfo(_gestureLayer)
                : _anim.GetCurrentAnimatorStateInfo(_gestureLayer);
            if (!into.IsName(_clip.Name))  // done, or replaced
            {
                _clip = null;
                _aim = null;
                _anim.SetFloat(GestureSpeedId, 1f);
                return;
            }
            var t = into.normalizedTime;
            if (_clipHold > 0f && _clipHeldSince < 0f && t >= _clip.StrokeEnd)
            {
                _clipHeldSince = Time.time;
                _anim.SetFloat(GestureSpeedId, 0f);
            }
            else if (_clipHeldSince >= 0f ? Time.time - _clipHeldSince >= _clipHold : t >= _clip.StrokeAt)
            {
                _anim.SetFloat(GestureSpeedId, 1f);
            }
            _clipPhase = t < _clip.StrokeAt ? Mathf.SmoothStep(0f, 1f, (t - _clip.ClipStart) / (_clip.StrokeAt - _clip.ClipStart))
                : t <= _clip.StrokeEnd ? 1f
                : 1f - Mathf.SmoothStep(0f, 1f, (t - _clip.StrokeEnd) / (_clip.ClipEnd - _clip.StrokeEnd));
        }

        /// <summary>She's been cut off: every gesture lets go at once and her body stops talking, the way a person
        /// yields the floor.</summary>
        void CutOff()
        {
            _gestureGeneration++;
            _bones?.RetractAll(0.2f);
            if (_clip != null)
            {
                _anim.SetFloat(GestureSpeedId, 1f);
                _anim.CrossFadeInFixedTime("Empty", 0.25f, _gestureLayer);
            }
            _clip = null;
            _aim = null;
            _gestureLookUntil = 0f;
            _voiceAt = -100f;
            _gestureUntil = 0f;
            _hushUntil = Time.time + 0.5f;
            Debug.Log("[Silverhand] cut off: gestures let go, body back to listening");
        }

        // Locomotion

        IEnumerator Locomote(Intent intent)
        {
            _poseFailure = null;
            Status(intent, IntentStatusStatus.Started);
            var target = intent.Target;
            var speed = Speeds.GetValueOrDefault(intent.Speed, 1.0f);
            string failure = null;
            switch (intent.Action)
            {
                case IntentAction.Exercise:
                    yield return GetUp();
                    if (_exercise.Running) { _exercise.Cancel(); while (_exercise.Running) yield return null; }
                    _busy = true;
                    var hadAgent = _agent.enabled;
                    if (hadAgent) _agent.ResetPath();
                    if (!_exercise.Begin(intent.Name, intent.Duration, room, out failure)) { _busy = false; break; }
                    _agent.enabled = false;
                    while (_exercise.Running) yield return null;
                    failure = _exercise.Failure;
                    _agent.enabled = hadAgent;
                    _busy = false;
                    SetPosture(BodyStatePosture.Standing, null);
                    break;
                case IntentAction.WalkTo:
                    if (!Destination(target, out var destination))
                    {
                        failure = "no floor to stand on there";
                        break;
                    }
                    yield return GetUp();
                    yield return Walk(destination, speed, r => failure = r);
                    break;

                case IntentAction.SitOn:
                    if (target?.Anchor == null || !Seat(target.Anchor, out var seat))
                    {
                        failure = "no seat on that";
                        break;
                    }
                    var facing = seat.rotation * Vector3.forward;
                    facing = Vector3.ProjectOnPlane(facing, Vector3.up).normalized;
                    if (!OnFloor(seat.position + facing * seatApproach, out var approach))
                    {
                        failure = "can't get to that seat";
                        break;
                    }
                    yield return GetUp();
                    yield return Walk(approach, speed, r => failure = r);
                    if (failure != null)
                        break;
                    yield return Turn(facing);
                    yield return SitDown(seat.position, facing, approach, target.Anchor);
                    break;

                case IntentAction.LeanOn:
                    if (target?.Anchor == null || !room.Anchors.TryGetValue(target.Anchor, out var leanOn) || !LeanSpot(leanOn, out var spot, out var away))
                    {
                        failure = "nothing to lean on there";
                        break;
                    }
                    yield return GetUp();
                    yield return Walk(spot, speed, r => failure = r);
                    if (failure != null)
                        break;
                    yield return Turn(away);
                    _anim.SetBool(LeaningId, true);
                    _standSpot = spot;
                    SetPosture(BodyStatePosture.Leaning, target.Anchor);
                    break;

                case IntentAction.Stand:
                    yield return GetUp();
                    break;

                case IntentAction.TurnTo:
                    if (Destination(target, out var lookAt))
                        yield return Turn(lookAt - transform.position);
                    break;

                case IntentAction.Idle:
                    if (_agent.enabled)
                        _agent.ResetPath();
                    break;
            }
            failure ??= _poseFailure;
            Status(intent, failure == null ? IntentStatusStatus.Arrived : IntentStatusStatus.Failed, failure ?? "");
            if (failure != null)
                Debug.Log($"[Silverhand] {intent.Action} failed: {failure}");
            _locomotion = null;
            _routine = null;
        }

        IEnumerator Walk(Vector3 destination, float speed, System.Action<string> fail)
        {
            if (!_agent.enabled)
            {
                fail("no NavMesh yet");
                yield break;
            }
            _agent.speed = speed;
            if (!_agent.SetDestination(destination))
            {
                fail("no path");
                yield break;
            }
            SetPosture(BodyStatePosture.Walking, null);
            var giveUp = Time.time + 30f;
            while (_agent.pathPending || _agent.remainingDistance > _agent.stoppingDistance + 0.05f)
            {
                if (_agent.pathStatus == NavMeshPathStatus.PathInvalid || Time.time > giveUp)
                {
                    _agent.ResetPath();
                    SetPosture(BodyStatePosture.Standing, null);
                    fail("couldn't get there");
                    yield break;
                }
                yield return null;
            }
            SetPosture(BodyStatePosture.Standing, null);
        }

        IEnumerator Turn(Vector3 direction)
        {
            direction = Vector3.ProjectOnPlane(direction, Vector3.up);
            if (direction.sqrMagnitude < 0.0001f)
                yield break;
            var angle = Vector3.SignedAngle(transform.forward, direction, Vector3.up);
            if (Mathf.Abs(angle) < 10f)
                yield break;
            _busy = true;
            if (Mathf.Abs(angle) > 45f)
                _anim.SetTrigger(angle < 0 ? TurnLeftId : TurnRightId);
            var from = transform.rotation;
            var to = Quaternion.LookRotation(direction);
            var duration = Mathf.Lerp(0.35f, 0.9f, Mathf.Abs(angle) / 180f);
            for (var t = 0f; t < 1f; t += Time.deltaTime / duration)
            {
                transform.rotation = Quaternion.Slerp(from, to, Mathf.SmoothStep(0f, 1f, t));
                yield return null;
            }
            transform.rotation = to;
            _busy = false;
        }

        IEnumerator SitDown(Vector3 seat, Vector3 facing, Vector3 approach, string anchor)
        {
            _busy = true;
            _agent.enabled = false;
            _standSpot = approach;
            _seatFit.SetSeat(seat, room);
            _anim.SetBool(SittingId, true);
            var from = transform.position;
            var to = new Vector3(seat.x, from.y, seat.z) + facing * seatedFeetForward;
            yield return Slide(from, to, 1.2f);
            yield return WaitForBasePose("Sitting");
            SetPosture(BodyStatePosture.Sitting, anchor);
            _busy = false;
        }

        IEnumerator GetUp()
        {
            if (_posture == BodyStatePosture.Sitting || _anim.GetBool(SittingId))
            {
                _busy = true;
                _anim.SetBool(SittingId, false);
                yield return Slide(transform.position, _standSpot, 1.3f);
                yield return WaitForBasePose("Locomotion");
                EnableAgentAt(_standSpot);
                SetPosture(BodyStatePosture.Standing, null);
                _busy = false;
            }
            else if (_posture == BodyStatePosture.Leaning)
            {
                _anim.SetBool(LeaningId, false);
                yield return new WaitForSeconds(0.5f);
                SetPosture(BodyStatePosture.Standing, null);
            }
        }

        IEnumerator Slide(Vector3 from, Vector3 to, float seconds)
        {
            for (var t = 0f; t < 1f; t += Time.deltaTime / seconds)
            {
                transform.position = Vector3.Lerp(from, to, Mathf.SmoothStep(0f, 1f, t));
                yield return null;
            }
            transform.position = to;
        }

        IEnumerator WaitForBasePose(string state)
        {
            // Root placement can finish before the clip does. Keep the motor busy until the actual pose settles,
            // so a following command cannot stand her up in the middle of sitting down (or restore standing mocap early).
            var deadline = Time.time + 8f;
            while (_anim.IsInTransition(0) || !_anim.GetCurrentAnimatorStateInfo(0).IsName(state))
            {
                if (Time.time >= deadline)
                {
                    _poseFailure = $"animation did not reach {state}";
                    yield break;
                }
                yield return null;
            }
        }

        void EnableAgentAt(Vector3 position)
        {
            if (NavMesh.SamplePosition(position, out var hit, 1f, NavMesh.AllAreas))
            {
                _agent.enabled = true;
                _agent.Warp(hit.position);
            }
        }

        // Where things are

        bool Destination(Target target, out Vector3 point)
        {
            point = default;
            switch (target?.Kind)
            {
                case TargetKind.User:
                    var ahead = Vector3.ProjectOnPlane(User.forward, Vector3.up).normalized;
                    return OnFloor(User.position + ahead * 1.2f, out point);  // close, not in their face
                case TargetKind.Point when target.Point != null:
                    return OnFloor(new Vector3(target.Point.X, 0f, target.Point.Z), out point);
                case TargetKind.Anchor when target.Anchor != null && room.Anchors.TryGetValue(target.Anchor, out var anchor):
                    // The reachable floor nearest the anchor, on her side of it.
                    var centre = anchor.GetAnchorCenter();
                    var towardHer = Vector3.ProjectOnPlane(transform.position - centre, Vector3.up).normalized;
                    return OnFloor(centre + towardHer * 0.7f, out point, 1.5f);
                default:
                    return false;
            }
        }

        static bool OnFloor(Vector3 near, out Vector3 point, float within = 1f)
        {
            near.y = 0f;
            var found = NavMesh.SamplePosition(near, out var hit, within, NavMesh.AllAreas);
            point = found ? hit.position : default;
            return found;
        }

        bool Seat(string anchorId, out Pose seat)
        {
            seat = default;
            if (room.Seats.TryGetValue(anchorId, out var seats) && seats.Count > 0)
            {
                seat = seats.OrderBy(s => Vector3.Distance(s.position, transform.position)).First();
                return true;
            }
            if (!room.Anchors.TryGetValue(anchorId, out var anchor))
                return false;
            // A chair or a bed: sit facing the user, on its top.
            var centre = anchor.GetAnchorCenter();
            var towardUser = Vector3.ProjectOnPlane(User.position - centre, Vector3.up).normalized;
            seat = new Pose(centre, Quaternion.LookRotation(towardUser));
            return true;
        }

        bool LeanSpot(MRUKAnchor anchor, out Vector3 spot, out Vector3 away)
        {
            var centre = anchor.GetAnchorCenter();
            away = Vector3.ProjectOnPlane(transform.position - centre, Vector3.up).normalized;
            var surface = anchor.HasAnyLabel(MRUKAnchor.SceneLabels.WALL_FACE) ? anchor.transform.forward : away;
            away = Vector3.ProjectOnPlane(surface, Vector3.up).normalized;
            var edge = anchor.VolumeBounds.HasValue ? anchor.VolumeBounds.Value.extents.magnitude * 0.5f : 0f;
            return OnFloor(centre + away * (edge + 0.35f), out spot, 1f);
        }

        // Every frame

        void Update()
        {
            var moving = _agent.enabled && _agent.velocity.sqrMagnitude > 0.0025f;
            var velocity = moving ? _agent.velocity.magnitude : 0f;
            _anim.SetFloat(SpeedId, moving ? 1f : 0f, 0.15f, Time.deltaTime);
            _anim.SetFloat(WalkRateId, moving ? Mathf.Clamp(velocity / walkClipSpeed, 0.4f, 1.5f) : 1f, 0.2f, Time.deltaTime);
            if (moving)
                transform.rotation = Quaternion.Slerp(transform.rotation, Quaternion.LookRotation(Vector3.ProjectOnPlane(_agent.velocity, Vector3.up)), Time.deltaTime * 6f);
            else if (_routine == null && !_busy && _posture == BodyStatePosture.Standing)
                FaceUserWhenAround();

            var meter = connection.Meter;
            if (meter != null && meter.Level > 0.015f && Time.time > _hushUntil)
            {
                // A phrase starts (her voice after a pause): she may gesture with it, as people do, then her hands rest.
                if (_quietFor > PhrasePause && Time.time > _gestureUntil + 1.5f && Random.value < gestureChance)
                    _gestureUntil = Time.time + Random.Range(1.2f, 3f);
                _voiceAt = Time.time;
            }
            _quietFor = meter != null && meter.Level < 0.008f ? _quietFor + Time.deltaTime : 0f;
            Stance(moving);
            Talk();
            Fidget(moving);
            ClipGesture();
            if (_aim != null && TargetPoint(_aim, out var aimAt))
                _aimPoint = _aim.Kind == TargetKind.User ? aimAt + Vector3.down * 0.35f : aimAt;  // at them, not their eyes
            // Fades rather than drops when she's cut off mid-point.
            _aimWeight = Mathf.MoveTowards(_aimWeight, _aim != null ? _clipPhase : 0f, Time.deltaTime / 0.2f);
            _userObstacle.position = new Vector3(User.position.x, 0f, User.position.z);

            var level = meter != null ? meter.Level : 0f;
            if (_speakingSince >= 0f && level > 0.02f)
            {
                Debug.Log($"[Silverhand] transport: her voice heard {(Time.realtimeSinceStartup - _speakingSince) * 1000f:F0} ms after speaking_state started");
                _speakingSince = -1f;
            }
            var reportState = connection.IsConnected;
#if UNITY_EDITOR
            reportState |= connection.HasEditorObservers;
#endif
            if (reportState && Time.time >= _nextState)
                SendState();
        }

        void FaceUserWhenAround()
        {
            if (_gaze != null && _gaze.Source == IntentSource.Brain && Time.time <= _gazeUntil && TargetPoint(_gaze.Target, out var at))
            {
                var toward = Vector3.ProjectOnPlane(at - transform.position, Vector3.up);
                if (toward.sqrMagnitude > 0.04f && Vector3.Angle(transform.forward, toward) > GazeReach * 0.8f)
                    StartCoroutine(Turn(toward));
                return;
            }
            var toUser = Vector3.ProjectOnPlane(User.position - transform.position, Vector3.up);
            if (toUser.sqrMagnitude > 0.04f && Vector3.Angle(transform.forward, toUser) > faceUserBeyondDegrees)
                StartCoroutine(Turn(toUser));
        }

        /// <summary>Standing still, her whole body plays conversation mocap: a calm clip while she's quiet, a talking
        /// one while her voice plays, and another of the same kind before each ends. Walking, turning, sitting or
        /// leaning, the base layer's clips take over.</summary>
        void Stance(bool moving)
        {
            if (_stanceLayer < 0)
                return;
            var standing = !moving && !_busy && _posture == BodyStatePosture.Standing;
            _stanceWeight = Mathf.MoveTowards(_stanceWeight, standing ? 1f : 0f, Time.deltaTime / (standing ? 0.6f : 0.25f));
            _anim.SetLayerWeight(_stanceLayer, _stanceWeight);

            var talking = _talkClips.Count > 0 && Talking;
            var info = _anim.GetCurrentAnimatorStateInfo(_stanceLayer);
            var ending = !_anim.IsInTransition(_stanceLayer) && info.length * (1f - info.normalizedTime) < StanceFade + 0.2f;
            if (talking != _stanceTalking || ending)
            {
                _stanceTalking = talking;
                var clips = talking ? _talkClips : _calmClips;
                var next = clips[Random.Range(0, clips.Count)];
                if (next == _stanceClip && clips.Count > 1)
                    next = clips[(clips.IndexOf(next) + 1) % clips.Count];
                _stanceClip = next;
                _anim.CrossFadeInFixedTime(next, StanceFade, _stanceLayer, Random.Range(0f, 2f));
            }

            // Her hands come up for a gesture in about a third of a second and settle back over most of one.
            var arms = !talking ? quietArms : Time.time < _gestureUntil ? gesturingArms : talkingArms;
            _armsWeight = Mathf.MoveTowards(_armsWeight, arms, Time.deltaTime * (arms < _armsWeight ? 1.4f : 0.7f));
            if (_armsLayer >= 0)
                _anim.SetLayerWeight(_armsLayer, _armsWeight * _stanceWeight);
        }

        /// <summary>Which conversation clip her body is playing and how far in (seconds), and during a crossfade the
        /// next one and how far the fade has got, so her face can follow the same recording (FaceDriver). Weight is the
        /// Stance layer's: 0 while she walks, turns, sits or leans.</summary>
        public bool StancePlayback(out string clip, out float seconds, out string next, out float nextSeconds,
            out float blend, out float weight)
        {
            clip = next = null;
            seconds = nextSeconds = blend = weight = 0f;
            if (_stanceLayer < 0)
                return false;
            weight = _stanceWeight;
            var current = _anim.GetCurrentAnimatorStateInfo(_stanceLayer);
            if (!_clipNames.TryGetValue(current.shortNameHash, out clip))
                return false;
            seconds = Mathf.Min(current.normalizedTime, 1f) * current.length;
            if (_anim.IsInTransition(_stanceLayer))
            {
                var upcoming = _anim.GetNextAnimatorStateInfo(_stanceLayer);
                if (_clipNames.TryGetValue(upcoming.shortNameHash, out next))
                {
                    nextSeconds = Mathf.Min(upcoming.normalizedTime, 1f) * upcoming.length;
                    blend = _anim.GetAnimatorTransitionInfo(_stanceLayer).normalizedTime;
                }
            }
            return true;
        }

        /// <summary>She's in the middle of saying something: her voice has played within the last talkHangover
        /// seconds, so the gaps between words don't count as stopping.</summary>
        bool Talking => Time.time - _voiceAt < talkHangover;

        void Talk()
        {
            if (_talkingLayer < 0)
                return;
            // Mixamo's talking clips are big, presenter-style arm waving: only a hint of them (0.6 was too much).
            // Standing, the conversation mocap does her talking instead. It fades in and out over most of a second
            // for a whole sentence: following her loudness, it pumped her chest and arms on every word (2026-10-22).
            var mocap = _stanceLayer >= 0 && _posture == BodyStatePosture.Standing;
            var target = Talking && _posture != BodyStatePosture.Walking && !mocap ? 0.25f : 0f;
            _talkWeight = Mathf.MoveTowards(_talkWeight, target, Time.deltaTime * 0.3f);
            _anim.SetLayerWeight(_talkingLayer, _talkWeight);
            // Talking clip 2 is the seated one (Editor/BodyAnimation.cs): her upper body talks the way she's sitting.
            _anim.SetFloat(TalkVariantId, _posture == BodyStatePosture.Sitting ? 1f : 0f, 0.3f, Time.deltaTime);
        }

        void Fidget(bool moving)
        {
            if (Time.time < _nextFidget || _stanceLayer >= 0)  // the mocap shifts her weight on its own
                return;
            _nextFidget = Time.time + Random.Range(18f, 35f);
            if (!moving && !_busy && _routine == null && _posture == BodyStatePosture.Standing && _talkWeight < 0.05f)
            {
                _anim.SetInteger(FidgetIndexId, Random.Range(0, 2));
                _anim.SetTrigger(FidgetId);
            }
        }

        // Head and eyes

        void LateUpdate()
        {
            // The head follows the gaze slowly and only partly; the eyes do the rest. A head locked on the user
            // read as staring (first MetaHuman session). Smoothed once a frame: OnAnimatorIK runs once per IK layer.
            // Smoothed as a direction from her eyes, at most 240 degrees a second, not as a point in the room: a point
            // gliding from the user to something behind her passed half a metre from her head and swung her look
            // round at over 1,000 degrees a second, a jerk (2026-10-23). Past GazeReach either side of her front she
            // looks as far round as she can.
            var eyes = EyesPosition();
            var goal = Quaternion.Inverse(transform.rotation) * (GazeGoal() - eyes);
            var yaw = Mathf.Clamp(Mathf.Atan2(goal.x, goal.z) * Mathf.Rad2Deg, -GazeReach, GazeReach);
            var pitch = Mathf.Clamp(Mathf.Atan2(goal.y, new Vector2(goal.x, goal.z).magnitude) * Mathf.Rad2Deg, -45f, 45f);
            _gazeYaw = Mathf.SmoothDampAngle(_gazeYaw, yaw, ref _gazeYawSpeed, 0.2f, 240f);
            _gazePitch = Mathf.SmoothDampAngle(_gazePitch, pitch, ref _gazePitchSpeed, 0.2f, 150f);
            _gazeDistance = Mathf.SmoothDamp(_gazeDistance, Mathf.Clamp(goal.magnitude, 0.5f, 6f), ref _gazeDistanceSpeed, 0.3f);
            _gazePoint = eyes + transform.rotation * (Quaternion.Euler(-_gazePitch, _gazeYaw, 0f) * Vector3.forward) * _gazeDistance;
            Saccade();  // her eyes, after the IK aimed them this frame
        }

        Vector3 EyesPosition()
        {
            if (_leftEye != null && _rightEye != null)
                return (_leftEye.position + _rightEye.position) / 2f;
            var head = _anim.GetBoneTransform(HumanBodyBones.Head);
            return head != null ? head.position : transform.position + Vector3.up * 1.55f;
        }

        void OnAnimatorIK(int layerIndex)
        {
            if (layerIndex == 0) _seatFit.Apply();
            if (layerIndex == 0 && _exercise.Running) _exercise.Apply();
            if (layerIndex == _gestureLayer)
            {
                if (!_exercise.Running) Aim();
                return;
            }
            // Turned well round, she looks less with her neck. It was 0.3 past 110 degrees, 1 before: switched in a
            // frame, it snapped her head as her gaze crossed it.
            _anim.SetLookAtWeight(Mathf.Lerp(1f, 0.6f, Mathf.InverseLerp(70f, GazeReach, Mathf.Abs(_gazeYaw))), 0.08f, 0.45f, 1f, 0.6f);
            _lookedAt = _gazePoint;
            _anim.SetLookAtPosition(_lookedAt);
        }

        /// <summary>A point's hand on the line from her shoulder to its target, as far as her arm reaches (a hand
        /// can't touch the window, only point at it), weighted by the clip's phase so it rises and falls with it.</summary>
        void Aim()
        {
            var shoulder = _anim.GetBoneTransform(HumanBodyBones.RightUpperArm);
            _anim.SetIKPositionWeight(AvatarIKGoal.RightHand, _aimWeight);
            _anim.SetIKHintPositionWeight(AvatarIKHint.RightElbow, 0.5f * _aimWeight);
            if (_aimWeight <= 0f || shoulder == null || _armLength <= 0f)
                return;
            var line = _aimPoint - shoulder.position;
            // Something behind her: as far round as a right arm comfortably goes.
            var side = Vector3.SignedAngle(transform.forward, Vector3.ProjectOnPlane(line, Vector3.up), Vector3.up);
            if (Mathf.Abs(side) > 80f)
                line = Quaternion.AngleAxis(Mathf.Sign(side) * 80f - side, Vector3.up) * line;
            var along = line.normalized;
            _anim.SetIKPosition(AvatarIKGoal.RightHand, shoulder.position + along * _armLength * 0.95f);
            _anim.SetIKHintPosition(AvatarIKHint.RightElbow,
                shoulder.position + along * _armLength * 0.4f + Vector3.down * 0.2f + transform.right * 0.15f);
        }

        Vector3 _saccade;
        float _nextSaccade;

        /// <summary>Small, quick eye jumps over their face (eyes, then the other eye, now and then the mouth) while
        /// she looks at them: eyes that never move look dead. Her eyes only, turned after the IK: added to where the IK
        /// looks, they turned her head with them, a twitch every second or so.</summary>
        void Saccade()
        {
            if (!_gazeOnUser || _leftEye == null || _rightEye == null)
                return;
            if (Time.time >= _nextSaccade)
            {
                _nextSaccade = Time.time + Random.Range(0.35f, 1.4f);
                var right = User.right * Random.Range(-0.035f, 0.035f);
                var down = Random.value < 0.2f ? -User.up * 0.07f : User.up * Random.Range(-0.015f, 0.015f);  // their mouth
                _saccade = right + down;
            }
            foreach (var eye in new[] { _leftEye, _rightEye })
            {
                var aimed = _lookedAt - eye.position;
                eye.rotation = Quaternion.FromToRotation(aimed, aimed + _saccade) * eye.rotation;
            }
        }

        Vector3 GazeGoal()
        {
            // Where she points or waves, unless she's chosen to look somewhere since (the director's glances wait).
            var target = Time.time < _gestureLookUntil && _gestureLookSince >= _brainGazeSince ? _gestureLook
                : _gaze != null && Time.time <= _gazeUntil ? _gaze.Target : null;
            _gazeOnUser = target == null || target.Kind == TargetKind.User || !TargetPoint(target, out _);
            return !_gazeOnUser && TargetPoint(target, out var point) ? point : User.position;
        }

        bool TargetPoint(Target target, out Vector3 point)
        {
            point = default;
            switch (target?.Kind)
            {
                case TargetKind.User:
                    point = User.position;
                    return true;
                case TargetKind.Anchor when target.Anchor != null && room.Anchors.TryGetValue(target.Anchor, out var anchor):
                    point = anchor.GetAnchorCenter();
                    return true;
                case TargetKind.Point when target.Point != null:
                    point = new Vector3(target.Point.X, target.Point.Y, target.Point.Z);
                    return true;
                default:
                    return false;
            }
        }

        // Reporting

        void SetPosture(string posture, string anchor)
        {
            _posture = posture;
            _anchor = anchor;
            _nextState = 0f;
        }

        void SendState()
        {
            _nextState = Time.time + 0.2f;
            var p = transform.position;
            var f = transform.forward;
            connection.Send(new BodyState
            {
                Position = new Vec3 { X = p.x, Y = p.y, Z = p.z },
                Yaw = Mathf.Atan2(f.x, f.z) * Mathf.Rad2Deg,
                Posture = _posture,
                Anchor = _anchor,
            });
        }

        void Status(Intent intent, string status, string reason = "") =>
            connection.Send(new IntentStatus { Id = intent.Id, Status = status, Reason = reason });
    }
}
