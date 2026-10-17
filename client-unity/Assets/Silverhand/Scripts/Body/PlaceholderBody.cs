using System.Collections.Generic;
using Silverhand.Net;
using Silverhand.Protocol;
using Silverhand.World;
using UnityEngine;

namespace Silverhand.Body
{
    /// <summary>
    /// A stand-in for her body until the MetaHuman passes the Quest performance gate (docs/avatar-pipeline.md):
    /// a glowing orb at head height that her voice comes from. It carries out locomotion intents by gliding
    /// (walk, sit, lean, stand), bobs for a nod, pulses with her voice, and reports body_state and
    /// intent_status like the real body will. Gaze and gestures are logged.
    ///
    /// It also logs the transport checks (docs/transport-spike.md): how long after speaking_state "started" her
    /// voice is actually heard, and how many messages arrive.
    /// </summary>
    public class PlaceholderBody : MonoBehaviour
    {
        [SerializeField] SilverhandConnection connection;
        [SerializeField] RoomReporter room;
        [Tooltip("The user's head, for where she first appears.")]
        [SerializeField] Transform head;
        [SerializeField] float standingHeight = 1.5f;
        [SerializeField] float sittingHeight = 1.05f;

        static readonly Dictionary<string, float> Speeds = new() { ["slow"] = 0.5f, ["normal"] = 0.8f, ["brisk"] = 1.2f };

        VoiceMeter _meter;
        Intent _locomotion;
        Vector3 _target;
        string _posture = BodyStatePosture.Standing;
        string _anchor;
        float _nodUntil;
        float _nextState;
        float _speakingSince = -1f;
        readonly Dictionary<string, int> _received = new();
        float _nextReport;
        float _peakLevel;
        Vector3 _baseScale;

        void Start()
        {
            _baseScale = transform.localScale;
            connection.MessageReceived += OnMessage;
            connection.VoiceStreamStarted += voice => _meter = voice.gameObject.AddComponent<VoiceMeter>();
            connection.Connected += () => _nextState = 0f;
            var h = head != null ? head : Camera.main.transform;
            var ahead = Vector3.ProjectOnPlane(h.forward, Vector3.up).normalized;
            Floor = h.position + ahead * 1.6f;
            transform.position = Floor + Vector3.up * standingHeight;
            transform.rotation = Quaternion.LookRotation(-ahead);
        }

        Vector3 Floor { get; set; }

        void OnMessage(object message)
        {
            var type = message.GetType().Name;
            _received[type] = _received.GetValueOrDefault(type) + 1;
            switch (message)
            {
                case Intent intent:
                    Carry(intent);
                    break;
                case SpeakingState state:
                    _speakingSince = state.State == SpeakingStateState.Started ? Time.realtimeSinceStartup : -1f;
                    break;
                case Protocol.Emotion emotion:
                    Debug.Log($"[Silverhand] emotion {emotion.Name}");
                    break;
            }
        }

        void Carry(Intent intent)
        {
            var target = intent.Target;
            Debug.Log($"[Silverhand] intent {intent.Source}:{intent.Action} {intent.Name} {target?.Anchor ?? target?.Kind}");
            if (intent.Layer == IntentLayer.Gesture && intent.Name == "nod")
                _nodUntil = Time.time + 0.6f;
            if (intent.Layer != IntentLayer.Locomotion)
                return;

            if (_locomotion != null)
                Status(_locomotion, IntentStatusStatus.Interrupted);
            switch (intent.Action)
            {
                case IntentAction.WalkTo when target?.Kind == TargetKind.User:
                    // "Come here": a spot about a metre in front of them.
                    var user = head != null ? head : Camera.main.transform;
                    var front = user.position + Vector3.ProjectOnPlane(user.forward, Vector3.up).normalized * 1.0f;
                    Go(intent, new Vector3(front.x, 0f, front.z), BodyStatePosture.Standing, null);
                    break;
                case IntentAction.WalkTo when target?.Point != null:
                    Go(intent, new Vector3(target.Point.X, 0f, target.Point.Z), BodyStatePosture.Standing, null);
                    break;
                case IntentAction.WalkTo or IntentAction.LeanOn when target?.Anchor != null && room.Anchors.TryGetValue(target.Anchor, out var a):
                    var beside = a.transform.position + (Floor - a.transform.position).normalized * 0.6f;
                    Go(intent, new Vector3(beside.x, 0f, beside.z),
                        intent.Action == IntentAction.LeanOn ? BodyStatePosture.Leaning : BodyStatePosture.Standing,
                        intent.Action == IntentAction.LeanOn ? target.Anchor : null);
                    break;
                case IntentAction.SitOn when target?.Anchor != null && room.Seats.TryGetValue(target.Anchor, out var seats) && seats.Count > 0:
                    Go(intent, new Vector3(seats[0].position.x, 0f, seats[0].position.z), BodyStatePosture.Sitting, target.Anchor);
                    break;
                case IntentAction.SitOn when target?.Anchor != null && room.Anchors.TryGetValue(target.Anchor, out var seat):
                    var p = seat.transform.position;
                    Go(intent, new Vector3(p.x, 0f, p.z), BodyStatePosture.Sitting, target.Anchor);
                    break;
                case IntentAction.Stand or IntentAction.Idle or IntentAction.TurnTo:
                    _posture = BodyStatePosture.Standing;
                    _anchor = null;
                    Status(intent, IntentStatusStatus.Done);
                    _locomotion = null;
                    break;
                default:
                    Status(intent, IntentStatusStatus.Failed, "can't find that target");
                    _locomotion = null;
                    break;
            }
            _nextState = 0f;
        }

        string _goalPosture;
        string _goalAnchor;

        void Go(Intent intent, Vector3 floorTarget, string posture, string anchor)
        {
            _locomotion = intent;
            _target = floorTarget;
            _goalPosture = posture;
            _goalAnchor = anchor;
            _posture = BodyStatePosture.Walking;
            _anchor = null;
            Status(intent, IntentStatusStatus.Started);
        }

        void Update()
        {
            if (_locomotion != null)
            {
                var speed = Speeds.GetValueOrDefault(_locomotion.Speed, 0.8f);
                Floor = Vector3.MoveTowards(Floor, _target, speed * Time.deltaTime);
                if (Vector3.Distance(Floor, _target) < 0.02f)
                {
                    _posture = _goalPosture;
                    _anchor = _goalAnchor;
                    Status(_locomotion, IntentStatusStatus.Arrived);
                    _locomotion = null;
                    _nextState = 0f;
                }
            }
            var user = head != null ? head : Camera.main.transform;
            var toUser = Vector3.ProjectOnPlane(user.position - transform.position, Vector3.up);
            if (toUser.sqrMagnitude > 0.01f)
                transform.rotation = Quaternion.Slerp(transform.rotation, Quaternion.LookRotation(toUser), Time.deltaTime * 3f);
            var height = _posture == BodyStatePosture.Sitting ? sittingHeight : standingHeight;
            var bob = Time.time < _nodUntil ? Mathf.Sin((_nodUntil - Time.time) * Mathf.PI * 3.3f) * 0.04f : 0f;
            transform.position = Vector3.Lerp(transform.position, Floor + Vector3.up * (height + bob), Time.deltaTime * 6f);
            var level = _meter != null ? _meter.Level : 0f;
            _peakLevel = Mathf.Max(_peakLevel, level);
            transform.localScale = _baseScale * (1f + Mathf.Clamp01(level * 4f) * 0.35f);

            if (_speakingSince >= 0f && level > 0.02f)
            {
                Debug.Log($"[Silverhand] transport: her voice heard {(Time.realtimeSinceStartup - _speakingSince) * 1000f:F0} ms after speaking_state started");
                _speakingSince = -1f;
            }
            if (connection.IsConnected && Time.time >= _nextState)
            {
                _nextState = Time.time + 0.2f;
                var forward = transform.forward;
                connection.Send(new BodyState
                {
                    Position = new Vec3 { X = Floor.x, Y = 0f, Z = Floor.z },
                    Yaw = Mathf.Atan2(forward.x, forward.z) * Mathf.Rad2Deg,
                    Posture = _posture,
                    Anchor = _anchor,
                });
            }
            if (Time.time >= _nextReport)
            {
                _nextReport = Time.time + 10f;
                if (_received.Count > 0)
                    Debug.Log($"[Silverhand] received in the last 10 s: {string.Join(", ", _received)}; " +
                              $"her voice peak level {_peakLevel:F3} (meter {(_meter != null ? "on" : "missing")})");
                _received.Clear();
                _peakLevel = 0f;
            }
        }

        void Status(Intent intent, string status, string reason = "") =>
            connection.Send(new IntentStatus { Id = intent.Id, Status = status, Reason = reason });
    }
}
