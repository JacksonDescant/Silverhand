using System.Collections.Generic;
using System.Linq;
using Silverhand.Protocol;
using Silverhand.World;
using UnityEngine;
using UnityEngine.AI;

namespace Silverhand.Body
{
    /// <summary>Bounded procedural exercise poses. Navigation root stays fixed; IK restores neutral on completion/cancel.</summary>
    [RequireComponent(typeof(Animator))]
    public sealed class ExerciseMotor : MonoBehaviour
    {
        Animator _anim;
        Transform _hips, _leftHip, _rightHip, _leftKnee, _rightKnee, _leftShoulder, _rightShoulder;
        MotionSpec _motion;
        Plane _floor;
        float _start, _duration, _weight, _neutralHip, _leftLength, _rightLength;
        bool _basis, _cancel;
        Vector3 _leftFoot, _rightFoot, _leftHand, _rightHand;
        Quaternion _leftRotation, _rightRotation;
        Vector3 _leftGoal, _rightGoal;
        public bool Running => _motion != null;
        public string Failure { get; private set; }
        public float FootError { get; private set; }
        public float Weight => _weight;
        public string CurrentName => _motion?.Name;

        void Awake()
        {
            _anim = GetComponent<Animator>();
            _hips = _anim.GetBoneTransform(HumanBodyBones.Hips);
            _leftHip = _anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg);
            _rightHip = _anim.GetBoneTransform(HumanBodyBones.RightUpperLeg);
            _leftKnee = _anim.GetBoneTransform(HumanBodyBones.LeftLowerLeg);
            _rightKnee = _anim.GetBoneTransform(HumanBodyBones.RightLowerLeg);
            _leftShoulder = _anim.GetBoneTransform(HumanBodyBones.LeftUpperArm);
            _rightShoulder = _anim.GetBoneTransform(HumanBodyBones.RightUpperArm);
            var lf = _anim.GetBoneTransform(HumanBodyBones.LeftFoot);
            var rf = _anim.GetBoneTransform(HumanBodyBones.RightFoot);
            if (_leftHip && _leftKnee && lf) _leftLength = Vector3.Distance(_leftHip.position, _leftKnee.position) + Vector3.Distance(_leftKnee.position, lf.position);
            if (_rightHip && _rightKnee && rf) _rightLength = Vector3.Distance(_rightHip.position, _rightKnee.position) + Vector3.Distance(_rightKnee.position, rf.position);
        }

        public bool Begin(string name, float duration, RoomReporter room, out string reason)
        {
            reason = "";
            if (!Motions.All.TryGetValue(name, out var motion) || motion.Source != MotionSource.Exercise)
            { reason = "that exercise is not implemented"; return false; }
            if (room == null || !_hips || _leftLength <= 0 || _rightLength <= 0)
            { reason = "avatar or room geometry is not ready"; return false; }
            var floor = room.Anchors.Where(a => a.Key.StartsWith("floor_")).Select(a => a.Value.transform)
                .Where(t => Mathf.Abs(Vector3.Dot(t.forward, Vector3.up)) > 0.7f)
                .OrderBy(t => Mathf.Abs(t.position.y - transform.position.y)).FirstOrDefault();
            if (!floor) { reason = "no scanned floor is available"; return false; }
            var normal = Vector3.Dot(floor.forward, Vector3.up) < 0 ? -floor.forward : floor.forward;
            var plane = new Plane(normal, floor.position);
            if (!HasClearance(motion, room, plane, out reason)) return false;
            StartPose(motion, duration, plane);
            return true;
        }

        bool HasClearance(MotionSpec motion, RoomReporter room, Plane floor, out string reason)
        {
            reason = "";
            if (!NavMesh.SamplePosition(transform.position, out var origin, 0.2f, NavMesh.AllAreas))
            { reason = "not on a navigable floor"; return false; }
            for (var i = 0; i < 16; i++)
            {
                var angle = i * Mathf.PI / 8;
                var edge = origin.position + new Vector3(Mathf.Cos(angle), 0, Mathf.Sin(angle)) * motion.ClearanceRadius;
                if (!NavMesh.SamplePosition(edge, out var hit, 0.08f, NavMesh.AllAreas) ||
                    Vector3.Distance(hit.position, edge) > 0.08f || NavMesh.Raycast(origin.position, hit.position, out _, NavMesh.AllAreas))
                { reason = $"need a clearer floor area for {motion.Name.Replace('_', ' ')}"; return false; }
            }
            var centre = floor.ClosestPointOnPlane(transform.position) + Vector3.up * motion.ClearanceHeight / 2;
            var envelope = new Bounds(centre, new Vector3(2 * motion.ClearanceRadius, motion.ClearanceHeight, 2 * motion.ClearanceRadius));
            foreach (var pair in room.Anchors)
            {
                var anchor = pair.Value;
                if (pair.Key.StartsWith("ceiling_") && anchor.GetAnchorCenter().y - floor.ClosestPointOnPlane(transform.position).y < motion.ClearanceHeight)
                { reason = "not enough scanned overhead clearance"; return false; }
                if (!anchor.VolumeBounds.HasValue || pair.Key.StartsWith("global_mesh") || pair.Key.StartsWith("floor_") || pair.Key.StartsWith("ceiling_")) continue;
                if (envelope.Intersects(RoomReporter.WorldBounds(anchor)))
                { reason = $"scanned obstacle {pair.Key} is inside the movement area"; return false; }
            }
            return true;
        }

        void StartPose(MotionSpec motion, float duration, Plane floor)
        {
            _motion = motion; _floor = floor; _duration = duration > 0 ? Mathf.Clamp(duration, motion.Length, 20f) : motion.Length;
            _start = Time.time; _weight = 0; _basis = false; _cancel = false; Failure = null; FootError = 0;
        }

#if UNITY_EDITOR
        public bool ProbeMode;
        void OnAnimatorIK(int layerIndex) { if (ProbeMode && layerIndex == 0) Apply(); }
        public void BeginPoseProbe(string name, float duration, float floorY = 0)
        {
            // Pose-only diagnostics: explicitly bypasses live scanned-room clearance.
            ProbeMode = true;
            StartPose(Motions.All[name], duration, new Plane(Vector3.up, new Vector3(0, floorY, 0)));
        }
#endif
        public void Cancel() => _cancel = true;

        public void Apply()
        {
            if (_motion == null) return;
            if (!_basis)
            {
                _leftRotation = _anim.GetIKRotation(AvatarIKGoal.LeftFoot);
                _rightRotation = _anim.GetIKRotation(AvatarIKGoal.RightFoot);
                _leftFoot = Ground(_anim.GetIKPosition(AvatarIKGoal.LeftFoot), _leftRotation, _anim.leftFeetBottomHeight);
                _rightFoot = Ground(_anim.GetIKPosition(AvatarIKGoal.RightFoot), _rightRotation, _anim.rightFeetBottomHeight);
                _leftHand = _anim.GetIKPosition(AvatarIKGoal.LeftHand); _rightHand = _anim.GetIKPosition(AvatarIKGoal.RightHand);
                _neutralHip = _hips.position.y; _basis = true;
            }
            var age = Time.time - _start;
            var t = Mathf.Clamp01(age / _duration);
            var envelope = Mathf.SmoothStep(0, 1, Mathf.Min(t / 0.22f, (1 - t) / 0.22f));
            if (_cancel) _weight = Mathf.MoveTowards(_weight, 0, Time.deltaTime / 0.25f);
            else _weight = envelope;
            if ((age >= _duration || _cancel) && _weight <= 0.001f)
            { _motion = null; _weight = 0; return; }
            var up = 0f; var down = 0f; var sway = Vector3.zero;
            var left = _leftFoot; var right = _rightFoot;
            var name = _motion.Name;
            if (name == "squat") down = 0.24f;
            if (name == "split")
            {
                var height = 0.22f;
                down = Mathf.Max(0, _neutralHip - (_floor.ClosestPointOnPlane(_hips.position).y + height));
                var span = Mathf.Sqrt(Mathf.Max(0, Mathf.Pow(Mathf.Min(_leftLength, _rightLength) * 0.97f, 2) - height * height));
                var mid = (_leftFoot + _rightFoot) / 2;
                left = mid - transform.right * (span + 0.06f); right = mid + transform.right * (span + 0.06f);
            }
            if (name == "hop")
            {
                // A small hop: preparation, flight and landing. Every joint target lifts together.
                var flight = Mathf.InverseLerp(0.25f, 0.75f, t);
                up = (t > 0.25f && t < 0.75f) ? 0.14f * Mathf.Sin(Mathf.PI * flight) : 0;
                down = t < 0.25f ? 0.06f * Mathf.Sin(Mathf.PI * t / 0.25f) : 0;
                left += Vector3.up * up; right += Vector3.up * up;
            }
            if (name == "slow_dance")
            {
                sway = transform.right * (0.07f * Mathf.Sin(age * 1.2f));
                left += transform.right * (0.06f * Mathf.Sin(age * 1.2f));
                right += transform.right * (0.06f * Mathf.Sin(age * 1.2f));
                left += Vector3.up * (0.025f * Mathf.Max(0, Mathf.Sin(age * 1.2f)));
                right += Vector3.up * (0.025f * Mathf.Max(0, -Mathf.Sin(age * 1.2f)));
            }
            var desiredHip = _neutralHip - down;
            if (name == "stretch_overhead") desiredHip += 0.025f;
            _anim.bodyPosition += (Vector3.up * (desiredHip - _hips.position.y) + sway) * _weight + Vector3.up * up;
            _leftGoal = Vector3.Lerp(_leftFoot, left, _weight); _rightGoal = Vector3.Lerp(_rightFoot, right, _weight);
            Foot(AvatarIKGoal.LeftFoot, AvatarIKHint.LeftKnee, _leftGoal, _leftRotation, _leftKnee);
            Foot(AvatarIKGoal.RightFoot, AvatarIKHint.RightKnee, _rightGoal, _rightRotation, _rightKnee);
            var armsUp = name == "arms_overhead" || name == "stretch_overhead";
            var armsOut = name == "arms_out"; var armsForward = name == "arms_forward" || name == "squat";
            var dance = name == "slow_dance";
            Hand(AvatarIKGoal.LeftHand, AvatarIKHint.LeftElbow, _leftShoulder, _leftHand, -1,
                armsUp || name == "raise_left_arm", armsOut, armsForward, dance, name == "lower_arms");
            Hand(AvatarIKGoal.RightHand, AvatarIKHint.RightElbow, _rightShoulder, _rightHand, 1,
                armsUp || name == "raise_right_arm", armsOut, armsForward, dance, name == "lower_arms");
        }

        Vector3 Ground(Vector3 point, Quaternion rotation, float bottom)
        {
            var offset = rotation * Vector3.down * bottom;
            return _floor.ClosestPointOnPlane(point + offset) - offset;
        }
        void Foot(AvatarIKGoal goal, AvatarIKHint hint, Vector3 point, Quaternion rotation, Transform knee)
        {
            _anim.SetIKPositionWeight(goal, _weight); _anim.SetIKRotationWeight(goal, _weight);
            _anim.SetIKPosition(goal, point); _anim.SetIKRotation(goal, rotation);
            _anim.SetIKHintPositionWeight(hint, _weight);
            _anim.SetIKHintPosition(hint, knee.position + transform.forward * 0.35f);
        }
        void Hand(AvatarIKGoal goal, AvatarIKHint hint, Transform shoulder, Vector3 rest, float side,
                  bool up, bool outward, bool forward, bool dance, bool lower)
        {
            if (!shoulder) return;
            var active = up || outward || forward || dance || lower;
            var point = rest;
            if (up) point = shoulder.position + Vector3.up * 0.55f + transform.right * side * 0.08f;
            else if (outward) point = shoulder.position + transform.right * side * 0.58f;
            else if (forward) point = shoulder.position + transform.forward * 0.5f + Vector3.down * 0.06f;
            else if (dance) point = shoulder.position + transform.right * side * 0.25f + transform.forward * 0.22f + Vector3.down * 0.17f;
            else if (lower) point = shoulder.position + Vector3.down * 0.52f + transform.right * side * 0.05f;
            _anim.SetIKPositionWeight(goal, active ? _weight : 0);
            if (!active) return;
            _anim.SetIKPosition(goal, point);
            _anim.SetIKHintPositionWeight(hint, _weight);
            var elbowDown = dance || lower || forward ? Vector3.down * 0.23f : Vector3.zero;
            _anim.SetIKHintPosition(hint, shoulder.position + transform.right * side * 0.25f + transform.forward * 0.15f + elbowDown);
        }
        void LateUpdate()
        {
            if (!_basis || !Running || _weight < 0.9f) return;
            var lf = _anim.GetBoneTransform(HumanBodyBones.LeftFoot); var rf = _anim.GetBoneTransform(HumanBodyBones.RightFoot);
            FootError = Mathf.Max(Vector3.Distance(lf.position, _leftGoal), Vector3.Distance(rf.position, _rightGoal));
            if (_motion.Name == "split" && FootError > 0.12f)
            { Failure = "this avatar cannot reach that split pose cleanly"; Cancel(); }
        }
    }
}
