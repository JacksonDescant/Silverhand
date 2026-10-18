using System.Collections.Generic;
using UnityEngine;

namespace Silverhand.Body
{
    /// <summary>
    /// Small gestures done on her bones, over whatever her body is already doing (docs/animations.md): nods, head
    /// shakes, shrugs, laughs, chuckles and sighs. Mixamo's clips for these replaced her whole upper body with one
    /// canned take, the same every time (the user's verdict, 2026-10-17). These add a few degrees to her neck,
    /// head, chest and shoulders after the Animator and gaze IK have run, with the size and speed varied every time,
    /// so the conversation mocap underneath keeps moving. Listening nods from the Mac's director are smaller than
    /// the ones she chooses herself.
    /// </summary>
    [RequireComponent(typeof(Animator))]
    public class BoneGestures : MonoBehaviour
    {
        public static readonly HashSet<string> Names = new() { "nod", "shake_head", "shrug", "laugh", "chuckle", "sigh" };

        class Active
        {
            public string Kind;
            public float Start, Duration, Size, Count;
        }

        Animator _anim;
        Transform _neck, _head, _chest, _leftShoulder, _rightShoulder, _leftEye, _rightEye;
        readonly List<Active> _active = new();

        void Awake() => FindBones();

        void FindBones()
        {
            if (_anim != null)
                return;
            _anim = GetComponent<Animator>();
            _neck = _anim.GetBoneTransform(HumanBodyBones.Neck);
            _head = _anim.GetBoneTransform(HumanBodyBones.Head);
            _chest = _anim.GetBoneTransform(HumanBodyBones.UpperChest) ?? _anim.GetBoneTransform(HumanBodyBones.Chest);
            _leftShoulder = _anim.GetBoneTransform(HumanBodyBones.LeftShoulder);
            _rightShoulder = _anim.GetBoneTransform(HumanBodyBones.RightShoulder);
            _leftEye = _anim.GetBoneTransform(HumanBodyBones.LeftEye);
            _rightEye = _anim.GetBoneTransform(HumanBodyBones.RightEye);
        }

        /// <summary>Starts the gesture if it's one of <see cref="Names"/>; false if it isn't (a clip's job).</summary>
        public bool Play(string name, bool subtle)
        {
            FindBones();
            if (name == null || !Names.Contains(name) || _head == null)
                return false;
            _active.RemoveAll(a => a.Kind == name);
            _active.Add(Make(name, subtle, true));
            return true;
        }

        /// <summary>Poses her bones as the gesture would be <paramref name="t"/> (0..1) of the way through, at its usual
        /// size: for still checks in the Editor (PoseCheck.Gestures), on top of whatever pose she's in.</summary>
        public void PoseAt(string name, float t)
        {
            FindBones();
            var gesture = Make(name, false, false);
            Apply(gesture, t * gesture.Duration);
        }

        static Active Make(string name, bool subtle, bool varied)
        {
            var scale = (subtle ? 0.55f : 1f) * (varied ? Random.Range(0.8f, 1.2f) : 1f);
            var pace = varied ? Random.Range(0.85f, 1.15f) : 1f;
            var gesture = name switch
            {
                // degrees at the peak, seconds, and how many nods or turns
                "nod" => new Active { Size = 9f, Count = subtle || !varied || Random.value < 0.6f ? 1 : 2 },
                "shake_head" => new Active { Size = 10f, Count = !varied || Random.value < 0.5f ? 2 : 3 },
                "shrug" => new Active { Size = 12f, Duration = 0.9f },
                "laugh" => new Active { Size = 1f, Duration = 1.5f },
                "chuckle" => new Active { Size = 0.5f, Duration = 0.8f },
                _ => new Active { Size = 1f, Duration = 1.9f },  // sigh
            };
            gesture.Kind = name;
            gesture.Start = Time.time;
            gesture.Size *= scale;
            gesture.Duration = name switch
            {
                "nod" => 0.42f * gesture.Count,
                "shake_head" => 0.36f * gesture.Count + 0.2f,
                _ => gesture.Duration,
            } * pace;
            return gesture;
        }

        void LateUpdate()
        {
            for (var i = _active.Count - 1; i >= 0; i--)
            {
                var age = Time.time - _active[i].Start;
                if (age >= _active[i].Duration)
                    _active.RemoveAt(i);
                else
                    Apply(_active[i], age);
            }
        }

        void Apply(Active g, float age)
        {
            // Her own axes, from her eyes: right runs from her left eye to her right, so a nod pitches about the line
            // through her eyes wherever her gaze has turned her head.
            var right = _leftEye != null && _rightEye != null ? (_rightEye.position - _leftEye.position).normalized : transform.right;
            var up = Vector3.up;
            var forward = Vector3.Cross(right, up).normalized;
            var t = age / g.Duration;
            switch (g.Kind)
            {
                case "nod":  // down and back, once or twice
                    var nod = g.Size * Mathf.Pow(Mathf.Sin(Mathf.PI * g.Count * t), 2f);
                    Turn(_neck, right, nod * 0.35f);
                    Turn(_head, right, nod * 0.65f);
                    break;
                case "shake_head":
                    var shake = g.Size * Envelope(t, 0.12f, 0.7f) * Mathf.Sin(2f * Mathf.PI * g.Count * t);
                    Turn(_neck, up, shake * 0.4f);
                    Turn(_head, up, shake * 0.6f);
                    break;
                case "shrug":  // shoulders up, head tipped a little, back down
                    var shrug = Envelope(t, 0.3f, 0.55f);
                    Lift(_leftShoulder, g.Size * shrug);
                    Lift(_rightShoulder, g.Size * shrug);
                    Turn(_head, forward, 4f * shrug);
                    Turn(_chest, right, -2f * shrug);
                    break;
                case "laugh":
                case "chuckle":  // head back a touch, chest and shoulders bouncing ~4.5 times a second
                    var laugh = Envelope(t, 0.1f, 0.6f);
                    var bounce = Mathf.Sin(2f * Mathf.PI * 4.5f * age);
                    Turn(_head, right, -5f * g.Size * laugh);
                    Turn(_chest, right, 2.5f * g.Size * laugh * bounce);
                    Lift(_leftShoulder, 3f * g.Size * laugh * (0.5f + 0.5f * bounce));
                    Lift(_rightShoulder, 3f * g.Size * laugh * (0.5f + 0.5f * bounce));
                    break;
                case "sigh":  // breathe in (shoulders and chest rise), let it go (they sink, head drops)
                    var inhale = Envelope(t, 0.4f, 0.45f);
                    var exhale = Mathf.Clamp01((t - 0.45f) / 0.25f) * (1f - Mathf.Clamp01((t - 0.75f) / 0.25f));
                    Lift(_leftShoulder, 6f * g.Size * inhale);
                    Lift(_rightShoulder, 6f * g.Size * inhale);
                    Turn(_chest, right, -2f * g.Size * inhale + 3f * g.Size * exhale);
                    Turn(_head, right, 4f * g.Size * exhale);
                    break;
            }
        }

        /// <summary>0 -> 1 over the first <paramref name="rise"/> of the gesture, held, 1 -> 0 from
        /// <paramref name="fall"/> to the end; eased both ways.</summary>
        static float Envelope(float t, float rise, float fall) =>
            Mathf.SmoothStep(0f, 1f, t / rise) * (1f - Mathf.SmoothStep(0f, 1f, (t - fall) / (1f - fall)));

        static void Turn(Transform bone, Vector3 axis, float degrees)
        {
            if (bone != null && degrees != 0f)
                bone.rotation = Quaternion.AngleAxis(degrees, axis) * bone.rotation;
        }

        /// <summary>Raises a shoulder: turns the clavicle so its outward end moves up.</summary>
        void Lift(Transform clavicle, float degrees)
        {
            if (clavicle == null || clavicle.childCount == 0 || degrees == 0f)
                return;
            var outward = Vector3.ProjectOnPlane(clavicle.GetChild(0).position - clavicle.position, Vector3.up);
            if (outward.sqrMagnitude < 1e-6f)
                return;
            Turn(clavicle, Vector3.Cross(outward.normalized, Vector3.up), degrees);
        }
    }
}
