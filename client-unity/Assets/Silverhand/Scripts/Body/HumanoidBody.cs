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
    /// - gesture: an upper-body clip (nod, shrug, wave…) over whatever else she's doing.
    /// Between intents: she turns to face the user when they've moved round her, shifts her weight now and
    /// then, and moves her upper body while she talks (from her voice's loudness).
    /// Reports body_state (5 Hz and on change) and intent_status. Animator parameters come from
    /// Editor/BodyAnimation.cs.
    /// </summary>
    [RequireComponent(typeof(Animator), typeof(NavMeshAgent))]
    public class HumanoidBody : MonoBehaviour
    {
        /// <summary>Gesture names from her tags -> the clip that shows them (Editor/BodyAnimation.cs uses this too).</summary>
        public static readonly Dictionary<string, string> GestureClips = new()
        {
            ["nod"] = "nod", ["shake_head"] = "shake_head", ["shrug"] = "shrug", ["wave"] = "wave",
            ["point"] = "point", ["laugh"] = "laugh", ["chuckle"] = "laugh",
        };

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

        // A relaxed indoor walk is ~1 m/s; slower than ~0.7 the walk clip has to play in slow motion.
        static readonly Dictionary<string, float> Speeds = new() { ["slow"] = 0.7f, ["normal"] = 1.0f, ["brisk"] = 1.3f };
        static readonly int SpeedId = Animator.StringToHash("Speed"), WalkRateId = Animator.StringToHash("WalkRate"),
            SittingId = Animator.StringToHash("Sitting"), LeaningId = Animator.StringToHash("Leaning"),
            TalkVariantId = Animator.StringToHash("TalkVariant"), FidgetId = Animator.StringToHash("Fidget"),
            FidgetIndexId = Animator.StringToHash("FidgetIndex"), TurnLeftId = Animator.StringToHash("TurnLeft"),
            TurnRightId = Animator.StringToHash("TurnRight");

        Animator _anim;
        NavMeshAgent _agent;
        VoiceMeter _meter;
        int _talkingLayer = -1;
        float _talkWeight;

        Intent _locomotion;
        Coroutine _routine;
        bool _busy;  // in a scripted move (sitting down, standing up, turning)
        string _posture = BodyStatePosture.Standing;
        string _anchor;
        Vector3 _standSpot;  // where she stands up to from a seat or a lean
        float _nextState;
        float _nextFidget;

        Vector3 _gazePoint;
        Vector3 _gazeVelocity;
        Intent _gaze;
        float _gazeUntil;

        float _speakingSince = -1f;
        Transform _userObstacle;

        Transform User => head != null ? head : Camera.main.transform;

        void Awake()
        {
            _anim = GetComponent<Animator>();
            _agent = GetComponent<NavMeshAgent>();
            _agent.updateRotation = false;
            _agent.enabled = false;  // until the room's NavMesh exists
            _talkingLayer = _anim.GetLayerIndex("Talking");
        }

        void Start()
        {
            connection.MessageReceived += OnMessage;
            connection.VoiceStreamStarted += voice => _meter = voice.gameObject.AddComponent<VoiceMeter>();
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
                    Gesture(gesture.Name);
                    break;
                case Intent { Layer: IntentLayer.Gaze } gaze:
                    _gaze = gaze;
                    _gazeUntil = gaze.Duration > 0f ? Time.time + gaze.Duration : float.MaxValue;
                    break;
                case Intent intent:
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
                    break;
            }
        }

        void Gesture(string name)
        {
            if (name != null && GestureClips.TryGetValue(name, out var clip))
                _anim.SetTrigger("G_" + clip);
        }

        // Locomotion

        IEnumerator Locomote(Intent intent)
        {
            Status(intent, IntentStatusStatus.Started);
            var target = intent.Target;
            var speed = Speeds.GetValueOrDefault(intent.Speed, 1.0f);
            string failure = null;
            switch (intent.Action)
            {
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
            _anim.SetBool(SittingId, true);
            var from = transform.position;
            var to = new Vector3(seat.x, from.y, seat.z) + facing * seatedFeetForward;
            yield return Slide(from, to, 1.2f);
            SetPosture(BodyStatePosture.Sitting, anchor);
            _busy = false;
        }

        IEnumerator GetUp()
        {
            if (_posture == BodyStatePosture.Sitting)
            {
                _busy = true;
                _anim.SetBool(SittingId, false);
                yield return Slide(transform.position, _standSpot, 1.3f);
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

            Talk();
            Fidget(moving);
            _userObstacle.position = new Vector3(User.position.x, 0f, User.position.z);

            var level = _meter != null ? _meter.Level : 0f;
            if (_speakingSince >= 0f && level > 0.02f)
            {
                Debug.Log($"[Silverhand] transport: her voice heard {(Time.realtimeSinceStartup - _speakingSince) * 1000f:F0} ms after speaking_state started");
                _speakingSince = -1f;
            }
            if (connection.IsConnected && Time.time >= _nextState)
                SendState();
        }

        void FaceUserWhenAround()
        {
            var toUser = Vector3.ProjectOnPlane(User.position - transform.position, Vector3.up);
            if (toUser.sqrMagnitude > 0.04f && Vector3.Angle(transform.forward, toUser) > faceUserBeyondDegrees)
                StartCoroutine(Turn(toUser));
        }

        void Talk()
        {
            if (_talkingLayer < 0)
                return;
            var level = _meter != null ? _meter.Level : 0f;
            // Mixamo's talking clips are big, presenter-style arm waving: only a hint of them (0.6 was too much).
            var target = level > 0.015f && _posture != BodyStatePosture.Walking ? 0.25f : 0f;
            _talkWeight = Mathf.MoveTowards(_talkWeight, target, Time.deltaTime * (target > _talkWeight ? 3f : 1.2f));
            _anim.SetLayerWeight(_talkingLayer, _talkWeight);
            // Talking clip 2 is the seated one (Editor/BodyAnimation.cs): her upper body talks the way she's sitting.
            _anim.SetFloat(TalkVariantId, _posture == BodyStatePosture.Sitting ? 1f : 0f, 0.3f, Time.deltaTime);
        }

        void Fidget(bool moving)
        {
            if (Time.time < _nextFidget)
                return;
            _nextFidget = Time.time + Random.Range(18f, 35f);
            if (!moving && !_busy && _routine == null && _posture == BodyStatePosture.Standing && _talkWeight < 0.05f)
            {
                _anim.SetInteger(FidgetIndexId, Random.Range(0, 2));
                _anim.SetTrigger(FidgetId);
            }
        }

        // Head and eyes

        void OnAnimatorIK(int layerIndex)
        {
            // The head follows the gaze slowly and only partly; the eyes do the rest. A head locked on the user
            // read as staring (first MetaHuman session).
            var goal = GazeGoal();
            _gazePoint = Vector3.SmoothDamp(_gazePoint, goal, ref _gazeVelocity, 0.35f);
            var eyes = _anim.GetBoneTransform(HumanBodyBones.Head);
            var behind = eyes != null && Vector3.Angle(transform.forward, Vector3.ProjectOnPlane(_gazePoint - eyes.position, Vector3.up)) > 110f;
            _anim.SetLookAtWeight(behind ? 0.3f : 1f, 0.08f, 0.45f, 1f, 0.6f);
            _anim.SetLookAtPosition(_gazePoint + Saccade());
        }

        Vector3 _saccade;
        float _nextSaccade;

        /// <summary>Small, quick eye jumps over their face (eyes, then the other eye, now and then the mouth) while
        /// she looks at them: eyes that never move look dead.</summary>
        Vector3 Saccade()
        {
            var onUser = _gaze == null || Time.time > _gazeUntil || _gaze.Target?.Kind == TargetKind.User;
            if (!onUser)
                return Vector3.zero;
            if (Time.time >= _nextSaccade)
            {
                _nextSaccade = Time.time + Random.Range(0.35f, 1.4f);
                var right = User.right * Random.Range(-0.035f, 0.035f);
                var down = Random.value < 0.2f ? -User.up * 0.07f : User.up * Random.Range(-0.015f, 0.015f);  // their mouth
                _saccade = right + down;
            }
            return _saccade;
        }

        Vector3 GazeGoal()
        {
            if (_gaze == null || Time.time > _gazeUntil)
                return User.position;
            var target = _gaze.Target;
            switch (target?.Kind)
            {
                case TargetKind.Anchor when target.Anchor != null && room.Anchors.TryGetValue(target.Anchor, out var anchor):
                    return anchor.GetAnchorCenter();
                case TargetKind.Point when target.Point != null:
                    return new Vector3(target.Point.X, target.Point.Y, target.Point.Z);
                default:
                    return User.position;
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
