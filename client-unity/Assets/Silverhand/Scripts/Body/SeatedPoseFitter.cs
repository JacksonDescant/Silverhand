using System.Linq;
using Silverhand.World;
using UnityEngine;

namespace Silverhand.Body
{
    /// <summary>Fits the seated animation to a reported cushion and floor, without moving the navigation root.</summary>
    [RequireComponent(typeof(Animator))]
    public sealed class SeatedPoseFitter : MonoBehaviour
    {
        public bool fitEnabled = true;
        [Range(0.02f, 0.15f)] public float hipClearance = 0.08f;
        [Range(0.1f, 0.6f)] public float blendSeconds = 0.25f;
        [Range(0.05f, 0.4f)] public float maxHeightAdjustment = 0.25f;

        Animator _anim;
        Transform _hips, _leftHip, _rightHip, _leftKnee, _rightKnee, _leftFoot, _rightFoot;
        float _leftLength, _rightLength;
        Quaternion _leftFlat, _rightFlat;
        bool _basisReady, _configured;
        bool _reported;
        Plane _floor;
        Vector3 _seat, _leftTarget, _rightTarget;
        float _weight;

        public float Weight => _weight;
        public bool HasFloor => _configured;
        public bool Limited { get; private set; }
        public float HipError { get; private set; }
        public float LeftSoleDistance { get; private set; }
        public float RightSoleDistance { get; private set; }
        public float LeftTargetError { get; private set; }
        public float RightTargetError { get; private set; }

        void Awake()
        {
            _anim = GetComponent<Animator>();
            _hips = _anim.GetBoneTransform(HumanBodyBones.Hips);
            _leftHip = _anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg);
            _rightHip = _anim.GetBoneTransform(HumanBodyBones.RightUpperLeg);
            _leftKnee = _anim.GetBoneTransform(HumanBodyBones.LeftLowerLeg);
            _rightKnee = _anim.GetBoneTransform(HumanBodyBones.RightLowerLeg);
            _leftFoot = _anim.GetBoneTransform(HumanBodyBones.LeftFoot);
            _rightFoot = _anim.GetBoneTransform(HumanBodyBones.RightFoot);
            if (_leftHip && _leftKnee && _leftFoot)
                _leftLength = Vector3.Distance(_leftHip.position, _leftKnee.position) + Vector3.Distance(_leftKnee.position, _leftFoot.position);
            if (_rightHip && _rightKnee && _rightFoot)
                _rightLength = Vector3.Distance(_rightHip.position, _rightKnee.position) + Vector3.Distance(_rightKnee.position, _rightFoot.position);
        }

        public void SetSeat(Vector3 seat, RoomReporter room)
        {
            _seat = seat;
            _reported = false;
            var floor = room.Anchors.Where(a => a.Key.StartsWith("floor_"))
                .Select(a => a.Value.transform)
                .Where(t => Mathf.Abs(Vector3.Dot(t.forward, Vector3.up)) > 0.7f)
                .OrderBy(t => Mathf.Abs(Vector3.Dot(seat - t.position, t.forward))).FirstOrDefault();
            _configured = floor != null && _hips && _leftLength > 0 && _rightLength > 0;
            if (_configured)
            {
                var normal = floor.forward;
                if (Vector3.Dot(normal, Vector3.up) < 0) normal = -normal;
                _floor = new Plane(normal, floor.position);
            }
        }

        /// <summary>Called once from the full-body base layer's OnAnimatorIK, before upper-body overlays.</summary>
        public void Apply()
        {
            if (!_basisReady)
            {
                // IK goal orientation, rather than the imported bone's local axes, defines the foot's sole.
                _leftFlat = Quaternion.Inverse(transform.rotation) * _anim.GetIKRotation(AvatarIKGoal.LeftFoot);
                _rightFlat = Quaternion.Inverse(transform.rotation) * _anim.GetIKRotation(AvatarIKGoal.RightFoot);
                _basisReady = true;
            }
            var state = _anim.GetCurrentAnimatorStateInfo(0);
            var target = 0f;
            if (_configured && fitEnabled && _anim.GetBool("Sitting"))
            {
                if (state.IsName("Sitting")) target = 1f;
                else if (state.IsName("SitDown")) target = Mathf.SmoothStep(0, 1, Mathf.InverseLerp(0.45f, 0.95f, state.normalizedTime));
            }
            _weight = Mathf.MoveTowards(_weight, target, Time.deltaTime / Mathf.Max(0.1f, blendSeconds));
            Limited = false;
            if (_weight > 0)
            {
                var delta = _seat.y + hipClearance - _hips.position.y;
                Limited = Mathf.Abs(delta) > maxHeightAdjustment;
                var shift = Vector3.up * (Mathf.Clamp(delta, -maxHeightAdjustment, maxHeightAdjustment) * _weight);
                _anim.bodyPosition += shift;
                FitFoot(AvatarIKGoal.LeftFoot, AvatarIKHint.LeftKnee, _leftHip, _leftKnee, _leftLength,
                    _leftFlat, _anim.leftFeetBottomHeight, shift, out _leftTarget);
                FitFoot(AvatarIKGoal.RightFoot, AvatarIKHint.RightKnee, _rightHip, _rightKnee, _rightLength,
                    _rightFlat, _anim.rightFeetBottomHeight, shift, out _rightTarget);
            }
            else
            {
                _anim.SetIKPositionWeight(AvatarIKGoal.LeftFoot, 0);
                _anim.SetIKPositionWeight(AvatarIKGoal.RightFoot, 0);
                _anim.SetIKRotationWeight(AvatarIKGoal.LeftFoot, 0);
                _anim.SetIKRotationWeight(AvatarIKGoal.RightFoot, 0);
                _anim.SetIKHintPositionWeight(AvatarIKHint.LeftKnee, 0);
                _anim.SetIKHintPositionWeight(AvatarIKHint.RightKnee, 0);
            }
        }

        void FitFoot(AvatarIKGoal goal, AvatarIKHint hint, Transform hip, Transform knee, float length,
            Quaternion flat, float bottomHeight, Vector3 shift, out Vector3 target)
        {
            var rotation = Quaternion.FromToRotation(Vector3.up, _floor.normal) * transform.rotation * flat;
            var soleOffset = rotation * (Vector3.down * bottomHeight);
            target = _floor.ClosestPointOnPlane(_anim.GetIKPosition(goal) + soleOffset) - soleOffset;
            var fromHip = target - (hip.position + shift);
            if (fromHip.magnitude > length * 0.995f)
            {
                target = hip.position + shift + fromHip.normalized * length * 0.995f;
                Limited = true; // never stretch a leg to claim floor contact
            }
            _anim.SetIKPositionWeight(goal, _weight);
            _anim.SetIKRotationWeight(goal, _weight);
            _anim.SetIKPosition(goal, target);
            _anim.SetIKRotation(goal, rotation);
            _anim.SetIKHintPositionWeight(hint, _weight);
            _anim.SetIKHintPosition(hint, knee.position + transform.forward * 0.15f + shift);
        }

        void LateUpdate()
        {
            if (!_configured || !_leftFoot || !_rightFoot) return;
            HipError = _hips.position.y - (_seat.y + hipClearance);
            LeftSoleDistance = _floor.GetDistanceToPoint(_leftFoot.position) - _anim.leftFeetBottomHeight;
            RightSoleDistance = _floor.GetDistanceToPoint(_rightFoot.position) - _anim.rightFeetBottomHeight;
            LeftTargetError = Vector3.Distance(_leftFoot.position, _leftTarget);
            RightTargetError = Vector3.Distance(_rightFoot.position, _rightTarget);
            if (!_reported && _weight > 0.99f)
            {
                _reported = true;
                Debug.Log($"[Silverhand] seated fit: hip error {HipError:F4} m, sole estimates {LeftSoleDistance:F4}/{RightSoleDistance:F4} m, limited={Limited}");
            }
        }
    }
}
