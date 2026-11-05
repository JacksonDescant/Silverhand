using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Silverhand.Body;
using Silverhand.Net;
using Silverhand.Protocol;
using Silverhand.World;
using UnityEditor;
using UnityEngine;
using UnityEngine.AI;

namespace Silverhand.Editor
{
    /// <summary>Play Mode motor checks. No AI, audio synthesis, network, or prefab edits.</summary>
    [InitializeOnLoad]
    public class SimulatorTuning : EditorWindow
    {
        const string AutoRunKey = "Silverhand.SimulatorBaseline";
        static SimulatorTuning() => EditorApplication.update += AutoStart;

        [MenuItem("Silverhand/Simulator Tuning/Start Scene and Baseline")]
        public static void StartBaseline() => StartScene(false);

        [MenuItem("Silverhand/Simulator Tuning/Start Seat Fit Sweep")]
        public static void StartSeatSweep() => StartScene(true);

        static void StartScene(bool sweep)
        {
            if (!EditorApplication.isPlaying)
            {
                ProjectSetup.OpenSimulatorScene();
                if (UnityEditor.SceneManagement.EditorSceneManager.GetActiveScene().path != SceneBuilder.ScenePath)
                    return;
            }
            SessionState.SetBool(AutoRunKey, true);
            SessionState.SetBool(AutoRunKey + ".sweep", sweep);
            SessionState.SetFloat(AutoRunKey + ".at", (float)EditorApplication.timeSinceStartup);
            if (!EditorApplication.isPlaying) EditorApplication.EnterPlaymode();
        }

        static void AutoStart()
        {
            if (!SessionState.GetBool(AutoRunKey, false)) return;
            if (EditorApplication.timeSinceStartup - SessionState.GetFloat(AutoRunKey + ".at", 0) > 90)
            {
                SessionState.SetBool(AutoRunKey, false);
                Debug.LogError("[Silverhand tuning] Baseline could not start: no ready room/NavMesh within 90 seconds.");
                return;
            }
            if (!EditorApplication.isPlaying) return;
            var window = GetWindow<SimulatorTuning>("Simulator Tuning");
            window.Bind();
            if (!window.FloorReady) return;
            SessionState.SetBool(AutoRunKey, false);
            if (SessionState.GetBool(AutoRunKey + ".sweep", false)) window.BeginSeatSweep();
            else window.Begin();
        }
        static readonly string[] Fields = { "seatedFeetForward", "seatApproach", "walkClipSpeed",
            "faceUserBeyondDegrees", "quietArms", "talkingArms", "gesturingArms", "relaxedFingers", "talkHangover" };
        SilverhandConnection _connection;
        HumanoidBody _body;
        RoomReporter _room;
        BodyState _state;
        readonly List<object> _results = new();
        readonly Queue<Intent> _plan = new();
        readonly Dictionary<string, Pose> _trialSeats = new();
        List<Pose> _originalSeats;
        string _sweepAnchor;
        string _interruptSeatId;
        Intent _pending;
        Dictionary<string, float> _pendingValues;
        double _sentAt, _nextAt;
        string _expected, _message = "Enter Play Mode and wait for the room's NavMesh.";
        string _anchor, _notes = "";
        bool _running, _standingFromSeat;
        int _passed, _failed;

        [MenuItem("Silverhand/Simulator Tuning/Open Panel")]
        public static void Open() => GetWindow<SimulatorTuning>("Simulator Tuning");

        [MenuItem("Silverhand/Simulator Tuning/Run Motor Baseline")]
        public static void RunBaseline()
        {
            var window = GetWindow<SimulatorTuning>("Simulator Tuning");
            window.Bind();
            window.Begin();
        }

        void OnEnable()
        {
            // Unity restores inline serializable classes as empty instances, including a previously null Intent.
            // A restored diagnostic must never resume a half-finished action or reuse an old subscription.
            _pending = null; _running = false; _connection = null; _state = null;
            _plan.Clear(); _results.Clear(); _passed = _failed = 0;
            EditorApplication.update += Tick;
        }
        void OnDisable()
        {
            RestoreSeats();
            EditorApplication.update -= Tick;
            if (_connection != null) _connection.EditorMessageSent -= Observe;
        }

        void Bind()
        {
            if (!EditorApplication.isPlaying) return;
            var connection = UnityEngine.Object.FindFirstObjectByType<SilverhandConnection>();
            if (connection != _connection)
            {
                if (_connection != null) _connection.EditorMessageSent -= Observe;
                _connection = connection;
                if (_connection != null) _connection.EditorMessageSent += Observe;
            }
            _body = UnityEngine.Object.FindFirstObjectByType<HumanoidBody>();
            _room = UnityEngine.Object.FindFirstObjectByType<RoomReporter>();
        }

        bool Ready => EditorApplication.isPlaying && _body != null && _room != null &&
                      _connection != null && !_connection.IsConnected && _room.Anchors.Count > 0;

        bool FloorReady => Ready && _body.GetComponent<NavMeshAgent>().isOnNavMesh;

        void OnGUI()
        {
            Bind();
            EditorGUILayout.HelpBox("Local body checks using the real message handlers. Start without the AI server. " +
                "Changes below last for this Play Mode session; export records before stopping.", MessageType.Info);
            EditorGUILayout.LabelField(_message, EditorStyles.wordWrappedLabel);
            if (!Ready)
            {
                EditorGUILayout.HelpBox("Requires Play Mode, a loaded MRUK room, a humanoid, and no live server connection.", MessageType.Warning);
                return;
            }
            var anchors = _room.Anchors.Keys.OrderBy(x => x).ToArray();
            if (!anchors.Contains(_anchor)) _anchor = anchors.FirstOrDefault(a => a.StartsWith("couch_")) ?? anchors[0];
            _anchor = anchors[EditorGUILayout.Popup("Target", Array.IndexOf(anchors, _anchor), anchors)];
            EditorGUILayout.LabelField("Posture", _state?.Posture ?? "waiting for body state");
            using (new EditorGUI.DisabledScope(_running))
            {
                if (GUILayout.Button("Run motor baseline (stand, walk, sit, stand, invalid target)")) Begin();
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Sit on target")) Send(Move(IntentAction.SitOn, Anchor(_anchor)));
                if (GUILayout.Button("Stand")) Send(Move(IntentAction.Stand));
                if (GUILayout.Button("Walk near target")) Send(Move(IntentAction.WalkTo, Anchor(_anchor)));
                GUILayout.EndHorizontal();
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Look at target")) _connection.InjectEditorMessage(new Intent {
                    Id = Guid.NewGuid().ToString("N"), Layer = IntentLayer.Gaze, Action = IntentAction.LookAt,
                    Target = Anchor(_anchor), Duration = 3, Source = IntentSource.Brain });
                if (GUILayout.Button("Wave")) _connection.InjectEditorMessage(new Intent {
                    Id = Guid.NewGuid().ToString("N"), Layer = IntentLayer.Gesture, Action = IntentAction.Gesture,
                    Name = "wave", Source = IntentSource.Brain });
                if (GUILayout.Button("Interrupt gestures")) _connection.InjectEditorMessage(new SpeakingState {
                    State = SpeakingStateState.Interrupted });
                GUILayout.EndHorizontal();
            }
            if (_running && GUILayout.Button("Cancel baseline and stop movement"))
            {
                _running = false; _plan.Clear(); _pending = null;
                RestoreSeats();
                Send(Move(IntentAction.Idle));
            }
            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Trial values (Play Mode only)", EditorStyles.boldLabel);
            using (new EditorGUI.DisabledScope(_running || _pending != null))
            {
                var settings = new SerializedObject(_body);
                foreach (var name in Fields) EditorGUILayout.PropertyField(settings.FindProperty(name));
                settings.ApplyModifiedProperties();
                var fitter = _body.GetComponent<SeatedPoseFitter>();
                if (fitter != null)
                {
                    var fitSettings = new SerializedObject(fitter);
                    EditorGUILayout.PropertyField(fitSettings.FindProperty("fitEnabled"));
                    EditorGUILayout.PropertyField(fitSettings.FindProperty("hipClearance"));
                    fitSettings.ApplyModifiedProperties();
                }
            }
            _notes = EditorGUILayout.TextField("Visual observations", _notes);
            if (GUILayout.Button("Export trial values and results")) Export();
        }

        static Target Anchor(string id) => new() { Kind = TargetKind.Anchor, Anchor = id };
        static Intent Move(string action, Target target = null) => new() {
            Id = "sim-" + Guid.NewGuid().ToString("N"), Layer = IntentLayer.Locomotion,
            Action = action, Target = target, Speed = IntentSpeed.Normal, Source = IntentSource.Brain };

        void Begin()
        {
            if (_pending != null || _running) return;
            RestoreSeats();
            if (!FloorReady)
            {
                _message = "Baseline needs a loaded NavMesh and a disconnected local client.";
                Debug.LogWarning("[Silverhand tuning] " + _message);
                return;
            }
            var couch = _room.Seats.Where(x => x.Value.Count > 0).OrderBy(x => x.Key).Select(x => x.Key).FirstOrDefault();
            if (couch == null) { _message = "No MRUK seat poses available; select a furnished synthetic room."; return; }
            // Pick a short, complete path on the same floor, avoiding invented world coordinates.
            var origin = _body.transform.position;
            Vector3? destination = null;
            foreach (var direction in new[] { Vector3.right, Vector3.left, Vector3.forward, Vector3.back })
            {
                if (!NavMesh.SamplePosition(origin + direction * 0.8f, out var hit, 0.3f, NavMesh.AllAreas)) continue;
                var path = new NavMeshPath();
                if (Vector3.Distance(origin, hit.position) > 0.4f &&
                    NavMesh.CalculatePath(origin, hit.position, NavMesh.AllAreas, path) && path.status == NavMeshPathStatus.PathComplete)
                { destination = hit.position; break; }
            }
            if (!destination.HasValue) { _message = "No short complete walking path found near her."; return; }
            _results.Clear(); _plan.Clear(); _passed = _failed = 0; _pending = null;
            _anchor = couch;
            _plan.Enqueue(Move(IntentAction.Stand));
            var p = destination.Value;
            _plan.Enqueue(Move(IntentAction.WalkTo, new Target { Kind = TargetKind.Point,
                Point = new Vec3 { X = p.x, Y = p.y, Z = p.z } }));
            _plan.Enqueue(Move(IntentAction.SitOn, Anchor(couch)));
            _plan.Enqueue(Move(IntentAction.Stand));
            _plan.Enqueue(Move(IntentAction.SitOn, Anchor("__missing_simulator_anchor__")));
            _running = true; _nextAt = EditorApplication.timeSinceStartup;
        }

        void Send(Intent intent)
        {
            if (!Ready || _pending != null) return;
            if (_trialSeats.TryGetValue(intent.Id, out var trial) && _room.Seats.TryGetValue(_sweepAnchor, out var poses))
            {
                poses.Clear(); poses.Add(trial);
            }
            _pending = intent; _sentAt = EditorApplication.timeSinceStartup;
            _pendingValues = Values();
            _standingFromSeat = intent.Action == IntentAction.Stand && _body.GetComponent<Animator>().GetBool("Sitting");
            _expected = intent.Target?.Anchor == "__missing_simulator_anchor__" ? IntentStatusStatus.Failed : IntentStatusStatus.Arrived;
            _message = "Running: " + intent.Action;
            _connection.InjectEditorMessage(intent);
        }

        void Observe(object message)
        {
            if (message is BodyState state) { _state = state; return; }
            if (message is not IntentStatus status || _pending == null || status.Id != _pending.Id ||
                status.Status == IntentStatusStatus.Started) return;
            Finish(status.Status, status.Reason);
        }

        void Finish(string status, string reason)
        {
            var animator = _body.GetComponent<Animator>();
            var state = animator.GetCurrentAnimatorStateInfo(0);
            var checkPose = status == IntentStatusStatus.Arrived &&
                (_pending.Action == IntentAction.SitOn || _standingFromSeat);
            var poseReady = !checkPose || (!animator.IsInTransition(0) &&
                state.IsName(_pending.Action == IntentAction.SitOn ? "Sitting" : "Locomotion"));
            var fit = _body.GetComponent<SeatedPoseFitter>();
            var checkFit = checkPose && _pending.Action == IntentAction.SitOn && fit != null && fit.fitEnabled;
            var fitReady = !checkFit || (fit.HasFloor && !fit.Limited && fit.Weight > 0.99f &&
                Mathf.Abs(fit.HipError) < 0.02f && Mathf.Abs(fit.LeftSoleDistance) < 0.015f &&
                Mathf.Abs(fit.RightSoleDistance) < 0.015f && fit.LeftTargetError < 0.02f && fit.RightTargetError < 0.02f);
            if (_standingFromSeat && fit != null) fitReady &= fit.Weight < 0.01f;
            var ok = status == _expected && poseReady && fitReady;
            if (ok) _passed++; else _failed++;
            var hips = animator.GetBoneTransform(HumanBodyBones.Hips);
            var agent = _body.GetComponent<NavMeshAgent>();
            var build = NavMesh.GetSettingsByID(agent.agentTypeID);
            var floors = _room.Anchors.Where(a => a.Key.StartsWith("floor_")).Select(a => {
                var t = a.Value.transform;
                var normal = t.forward;
                if (Vector3.Dot(normal, Vector3.up) < 0) normal = -normal;
                return new { anchor = a.Key, position = Position(t.position), normal = Position(normal),
                    rootDistance = Vector3.Dot(_body.transform.position - t.position, normal) };
            }).ToArray();
            object seat = null;
            if (_pending.Action == IntentAction.SitOn && _pending.Target?.Anchor != null &&
                _room.Seats.TryGetValue(_pending.Target.Anchor, out var seats) && seats.Count > 0)
            {
                var nearest = seats.OrderBy(s => Vector3.Distance(s.position, _body.transform.position)).First();
                seat = new { position = Position(nearest.position), forward = Position(nearest.rotation * Vector3.forward) };
            }
            _results.Add(new { action = _pending.Action, target = _pending.Target, expected = _expected,
                actual = status, passed = ok, reason, seconds = EditorApplication.timeSinceStartup - _sentAt,
                values = _pendingValues, seat, fitReady,
                seatedFit = fit == null ? null : new { fit.fitEnabled, fit.hipClearance, fit.Weight, fit.HasFloor,
                    fit.Limited, fit.HipError, fit.LeftSoleDistance, fit.RightSoleDistance, fit.LeftTargetError, fit.RightTargetError },
                floors, navigation = new { agentType = agent.agentTypeID, baseOffset = agent.baseOffset,
                    overrideVoxelSize = build.overrideVoxelSize, voxelSize = build.voxelSize },
                poseReady, animationTransition = animator.IsInTransition(0), animationNormalizedTime = state.normalizedTime,
                animationClips = animator.GetCurrentAnimatorClipInfo(0).Select(c => new { name = c.clip.name, seconds = c.clip.length }).ToArray(),
                root = _body.transform.position, hips = hips != null ? Position(hips.position) : null,
                leftFoot = BonePosition(animator, HumanBodyBones.LeftFoot), rightFoot = BonePosition(animator, HumanBodyBones.RightFoot),
                leftToes = BonePosition(animator, HumanBodyBones.LeftToes), rightToes = BonePosition(animator, HumanBodyBones.RightToes) });
            _message = $"{_pending.Action}: {status}, pose ready={poseReady}, fit ready={fitReady} ({reason}). Passed {_passed}, failed {_failed}.";
            Debug.Log("[Silverhand tuning] " + _message);
            _pending = null; _nextAt = EditorApplication.timeSinceStartup + 0.75;
            Repaint();
        }

        void Tick()
        {
            if (!EditorApplication.isPlaying) { RestoreSeats(); _running = false; _plan.Clear(); _pending = null; return; }
            if (_pending != null && _pending.Id == _interruptSeatId)
            {
                var state = _body.GetComponent<Animator>().GetCurrentAnimatorStateInfo(0);
                if (state.IsName("SitDown") && state.normalizedTime > 0.3f)
                {
                    _interruptSeatId = null;
                    _expected = IntentStatusStatus.Interrupted;
                    var stand = Move(IntentAction.Stand);
                    _connection.InjectEditorMessage(stand); // observes the superseded sit's interruption first
                    _pending = stand; _sentAt = EditorApplication.timeSinceStartup;
                    _pendingValues = Values(); _standingFromSeat = true; _expected = IntentStatusStatus.Arrived;
                }
            }
            if (_pending != null && EditorApplication.timeSinceStartup - _sentAt > 40) Finish("timeout", "No terminal status within 40 seconds");
            if (!_running || _pending != null || EditorApplication.timeSinceStartup < _nextAt) return;
            if (!Ready) { RestoreSeats(); _running = false; _message = "Stopped: scene/client changed."; return; }
            if (_plan.Count > 0) Send(_plan.Dequeue());
            else { _running = false; Export(); RestoreSeats(); }
        }

        void BeginSeatSweep()
        {
            if (!FloorReady) return;
            RestoreSeats();
            _sweepAnchor = _room.Seats.FirstOrDefault(s => s.Value.Count > 0).Key;
            var floor = _room.Anchors.FirstOrDefault(a => a.Key.StartsWith("floor_")).Value;
            if (_sweepAnchor == null || floor == null) { _message = "Sweep needs a seat and a floor."; return; }
            var normal = floor.transform.forward;
            if (normal.y < 0) normal = -normal;
            var plane = new Plane(normal, floor.transform.position);
            Vector3? centre = null;
            var origin = _body.transform.position;
            foreach (var offset in new[] { Vector3.zero, Vector3.right, Vector3.left, Vector3.forward, Vector3.back })
            {
                if (!NavMesh.SamplePosition(origin + offset, out var hit, 0.3f, NavMesh.AllAreas)) continue;
                var clear = true;
                foreach (var direction in new[] { Vector3.forward, Vector3.right, Vector3.back, Vector3.left })
                {
                    var path = new NavMeshPath();
                    if (!NavMesh.SamplePosition(hit.position + direction * 0.55f, out var edge, 0.15f, NavMesh.AllAreas) ||
                        !NavMesh.CalculatePath(hit.position, edge.position, NavMesh.AllAreas, path) ||
                        path.status != NavMeshPathStatus.PathComplete) { clear = false; break; }
                }
                if (clear) { centre = plane.ClosestPointOnPlane(hit.position); break; }
            }
            if (!centre.HasValue) { _message = "Sweep needs a clear floor patch with four reachable approaches."; return; }
            _originalSeats = new List<Pose>(_room.Seats[_sweepAnchor]);
            _plan.Clear(); _results.Clear(); _passed = _failed = 0;
            _plan.Enqueue(Move(IntentAction.Stand));
            foreach (var height in new[] { 0.35f, 0.45f, 0.55f })
                foreach (var yaw in new[] { 0f, 90f, 180f })
                {
                    var sit = Move(IntentAction.SitOn, Anchor(_sweepAnchor));
                    _trialSeats[sit.Id] = new Pose(centre.Value + normal * height, Quaternion.Euler(0, yaw, 0));
                    _plan.Enqueue(sit); _plan.Enqueue(Move(IntentAction.Stand));
                }
            _plan.Enqueue(Move(IntentAction.SitOn, Anchor("__missing_simulator_anchor__")));
            var interrupt = Move(IntentAction.SitOn, Anchor(_sweepAnchor));
            _trialSeats[interrupt.Id] = new Pose(centre.Value + normal * 0.45f, Quaternion.identity);
            _interruptSeatId = interrupt.Id;
            _plan.Enqueue(interrupt);
            _notes = "Synthetic seat-pose sweep: 0.35/0.45/0.55 m above floor, yaw 0/90/180. " +
                "Temporary MRUK seat-list override on a reachable floor patch; no physical cushion geometry. " +
                "Verifies joint/sole estimates, release on standing and mid-sit stand recovery; not cushion-contact validation.";
            _running = true; _nextAt = EditorApplication.timeSinceStartup;
        }

        void RestoreSeats()
        {
            if (_originalSeats != null && _room != null && _sweepAnchor != null &&
                _room.Seats.TryGetValue(_sweepAnchor, out var seats))
            { seats.Clear(); seats.AddRange(_originalSeats); }
            _originalSeats = null; _sweepAnchor = null; _trialSeats.Clear();
            _interruptSeatId = null;
        }

        void Export()
        {
            if (_body == null) return;
            var values = Values();
            var path = Path.GetFullPath(Path.Combine(Application.dataPath, "../../data/simulator-tuning",
                DateTime.UtcNow.ToString("yyyyMMdd-HHmmss-fff") + ".json"));
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            // Explicit x/y/z fields avoid Unity Vector3's recursive normalized property during JSON serialization.
            var json = JsonConvert.SerializeObject(new { unity = Application.unityVersion, device = SystemInfo.deviceModel,
                platform = Application.platform.ToString(), notes = _notes, values, passed = _passed, failed = _failed,
                results = _results }, Formatting.Indented, new JsonSerializerSettings { Converters = { new VectorConverter() } });
            File.WriteAllText(path, json);
            Debug.Log("[Silverhand tuning] results: " + path);
            _message = "Exported: " + path;
            Repaint();
        }

        static object Position(Vector3 p) => new { x = p.x, y = p.y, z = p.z };

        Dictionary<string, float> Values()
        {
            var settings = new SerializedObject(_body);
            return Fields.ToDictionary(name => name, name => settings.FindProperty(name).floatValue);
        }

        static object BonePosition(Animator animator, HumanBodyBones bone)
        {
            var transform = animator.GetBoneTransform(bone);
            return transform != null ? Position(transform.position) : null;
        }

        class VectorConverter : JsonConverter<Vector3>
        {
            public override void WriteJson(JsonWriter writer, Vector3 value, JsonSerializer serializer) =>
                serializer.Serialize(writer, new { x = value.x, y = value.y, z = value.z });
            public override Vector3 ReadJson(JsonReader reader, Type type, Vector3 value, bool hasValue, JsonSerializer serializer) =>
                throw new NotSupportedException();
        }
    }
}
