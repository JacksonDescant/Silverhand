using System;
using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json.Linq;
using Silverhand.Net;
using Silverhand.Protocol;
using UnityEngine;
using Random = UnityEngine.Random;

namespace Silverhand.Body
{
    /// <summary>
    /// Her face, from the shapes baked out of the MetaHuman rig (scripts/avatar/bake_face.py):
    /// - the recorded face of the conversation her body is playing (BEAT, scripts/avatar/beat_segments.py ->
    ///   face.json): brows, blinks, squints, cheeks and smiles from the same moment as her body's motion, crossfaded
    ///   with it. Her jaw and lips never come from the recording: they follow her own voice;
    /// - her jaw and lips shape the sounds she's making: `mouth` tracks from the Mac (server/voice/mouth.py), played in
    ///   time with her voice by MouthTracks. Without one (the Mac can't time them, or one is late), they follow the
    ///   loudness of her voice;
    /// - her upper lids follow her eyes: down when she looks down, up when she looks up;
    /// - `emotion` messages from the Mac ease her face into a preset (smile for warm, brows down for irritated…)
    ///   that relaxes toward neutral over time, since nobody holds an expression for a whole conversation;
    /// - without the recording, she blinks every few seconds, sometimes twice.
    /// A face that showed nothing but blinks and a talking jaw read as emotionless (2026-10-17). Shapes it doesn't
    /// find on the mesh are skipped, so any avatar with ARKit-named blendshapes works.
    /// </summary>
    public class FaceDriver : MonoBehaviour
    {
        [SerializeField] SilverhandConnection connection;
        [SerializeField] SkinnedMeshRenderer face;
        [Tooltip("Her body, for which conversation clip it's playing.")]
        [SerializeField] HumanoidBody body;
        [Tooltip("The recorded faces, one per conversation clip (Animations/BEAT/face.json).")]
        [SerializeField] TextAsset faceMocap;
        [Tooltip("How much of the recorded face she shows (1 = as recorded). Phone-captured weights are small, and her baked " +
                 "shapes are mild at small weights, so a little more than recorded.")]
        [SerializeField] float mocapStrength = 1.25f;
        [Tooltip("How far her jaw opens at full voice loudness (0..1 of jawOpen).")]
        [SerializeField] float jawAtFullVoice = 0.55f;
        [Tooltip("Seconds for an expression to relax to a third of its strength.")]
        [SerializeField] float emotionHold = 7f;

        public static readonly Dictionary<string, Dictionary<string, float>> Emotions = new()
        {
            ["neutral"] = new(),
            ["warm"] = new() { ["mouthSmileLeft"] = 0.45f, ["mouthSmileRight"] = 0.45f, ["cheekSquintLeft"] = 0.25f, ["cheekSquintRight"] = 0.25f },
            ["amused"] = new() { ["mouthSmileLeft"] = 0.7f, ["mouthSmileRight"] = 0.6f, ["cheekSquintLeft"] = 0.4f, ["cheekSquintRight"] = 0.35f, ["eyeSquintLeft"] = 0.2f, ["eyeSquintRight"] = 0.2f },
            ["wry"] = new() { ["mouthSmileLeft"] = 0.45f, ["mouthDimpleRight"] = 0.3f, ["browOuterUpLeft"] = 0.25f },
            ["irritated"] = new() { ["browDownLeft"] = 0.55f, ["browDownRight"] = 0.55f, ["noseSneerLeft"] = 0.2f, ["noseSneerRight"] = 0.2f, ["mouthPress"] = 0.3f },
            ["tired"] = new() { ["eyeBlinkLeft"] = 0.25f, ["eyeBlinkRight"] = 0.25f, ["browInnerUp"] = 0.15f, ["mouthFrownLeft"] = 0.1f, ["mouthFrownRight"] = 0.1f },
            ["excited"] = new() { ["mouthSmileLeft"] = 0.6f, ["mouthSmileRight"] = 0.6f, ["eyeWideLeft"] = 0.35f, ["eyeWideRight"] = 0.35f, ["browOuterUpLeft"] = 0.35f, ["browOuterUpRight"] = 0.35f },
            ["sad"] = new() { ["browInnerUp"] = 0.6f, ["mouthFrownLeft"] = 0.4f, ["mouthFrownRight"] = 0.4f, ["mouthPress"] = 0.15f },
            ["curious"] = new() { ["browOuterUpLeft"] = 0.4f, ["browOuterUpRight"] = 0.25f, ["browInnerUp"] = 0.25f },
        };

        /// <summary>The recorded shapes she takes: what a face does around words, not the words themselves.</summary>
        static readonly HashSet<string> FromRecording = new()
        {
            "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
            "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
            "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight",
            "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight",
        };

        readonly Dictionary<string, int> _index = new();
        readonly Dictionary<string, float> _target = new();
        readonly Dictionary<string, float> _emotion = new();  // eased toward the preset, kept between frames
        readonly Dictionary<string, float> _weights = new();  // this frame: recording + emotion + voice + lids + blink
        float _emotionSince;
        float _emotionIntensity;
        float _nextBlink;
        float _blinkUntil;
        bool _secondBlink;
        float _jaw;
        readonly MouthTracks _mouth = new();
        float _voicePeak, _voiceAt;  // for Report: since she started talking
        int _trackFrames, _loudnessFrames;

        // The recording: per clip, frames x shapes bytes; the shapes she takes, as (column, name).
        readonly Dictionary<string, byte[]> _clips = new();
        (int column, string shape)[] _recorded = Array.Empty<(int, string)>();
        int _columns;
        float _fps = 30f;
        string _ownClip;  // played on her face alone while her body isn't in a conversation clip
        float _ownSeconds;

        Transform _head, _leftEye, _rightEye;
        Quaternion _leftEyeRest, _rightEyeRest;
        Vector3 _headForward, _headUp;

        void Start()
        {
            var mesh = face.sharedMesh;
            for (var i = 0; i < mesh.blendShapeCount; i++)
                _index[mesh.GetBlendShapeName(i)] = i;
            connection.MessageReceived += OnMessage;
            _nextBlink = Time.time + Random.Range(1.5f, 4f);
            LoadRecording();
            RememberEyes();
            Debug.Log($"[Silverhand] face: {_index.Count} shapes on {face.name}; recorded faces for {_clips.Count} clips, " +
                      $"{_recorded.Length} shapes from them");
        }

        void LoadRecording()
        {
            if (faceMocap == null)
                return;
            var data = JObject.Parse(faceMocap.text);
            _fps = (float?)data["fps"] ?? 30f;
            var shapes = data["shapes"]!.Select(t => (string)t).ToArray();
            _columns = shapes.Length;
            _recorded = shapes.Select((shape, column) => (column, shape))
                .Where(c => FromRecording.Contains(c.shape) && _index.ContainsKey(c.shape)).ToArray();
            foreach (var (clip, bytes) in (JObject)data["clips"]!)
                _clips[clip] = Convert.FromBase64String((string)bytes!);
        }

        /// <summary>The recorded face (the shapes she takes from it) <paramref name="seconds"/> into a clip: for still
        /// checks in the Editor (PoseCheck.Faces).</summary>
        public static Dictionary<string, float> RecordedFace(TextAsset json, string clip, float seconds)
        {
            var data = JObject.Parse(json.text);
            var shapes = data["shapes"]!.Select(t => (string)t).ToArray();
            var bytes = Convert.FromBase64String((string)data["clips"]![clip]!);
            var frame = Mathf.Clamp((int)(seconds * ((float?)data["fps"] ?? 30f)), 0, bytes.Length / shapes.Length - 1);
            return shapes.Select((shape, column) => (shape, column)).Where(c => FromRecording.Contains(c.shape))
                .ToDictionary(c => c.shape, c => bytes[frame * shapes.Length + c.column] / 255f);
        }

        void RememberEyes()
        {
            var animator = GetComponent<Animator>();
            if (animator == null)
                return;
            _head = animator.GetBoneTransform(HumanBodyBones.Head);
            _leftEye = animator.GetBoneTransform(HumanBodyBones.LeftEye);
            _rightEye = animator.GetBoneTransform(HumanBodyBones.RightEye);
            if (_head == null || _leftEye == null || _rightEye == null)
                return;
            // At Start she's in her rest pose, looking straight ahead.
            var toHead = Quaternion.Inverse(_head.rotation);
            _leftEyeRest = toHead * _leftEye.rotation;
            _rightEyeRest = toHead * _rightEye.rotation;
            _headForward = toHead * transform.forward;
            _headUp = toHead * Vector3.up;
        }

        void OnMessage(object message)
        {
            switch (message)
            {
                case Mouth mouth:
                    _mouth.Add(mouth, AudioSettings.dspTime);
                    return;
                case SpeakingState { State: SpeakingStateState.Started }:
                    _mouth.Begin(AudioSettings.dspTime);
                    return;
                case SpeakingState { State: SpeakingStateState.Interrupted }:
                    _mouth.Clear();
                    return;
            }
            if (message is not Protocol.Emotion emotion || !Emotions.TryGetValue(emotion.Name, out var preset))
                return;
            _target.Clear();
            foreach (var (shape, weight) in preset)
                _target[shape] = weight;
            _emotionSince = Time.time;
            _emotionIntensity = Mathf.Clamp01(emotion.Intensity <= 0 ? 1f : emotion.Intensity);
        }

        // After the Animator and gaze IK, so her lids follow where her eyes ended up this frame.
        void LateUpdate()
        {
            var fade = Mathf.Lerp(1f, 0.33f, (Time.time - _emotionSince) / emotionHold) * _emotionIntensity;
            _weights.Clear();
            foreach (var shape in _index.Keys)
            {
                var goal = _target.TryGetValue(shape, out var w) ? w * fade : 0f;
                _emotion[shape] = Mathf.MoveTowards(_emotion.GetValueOrDefault(shape), goal, Time.deltaTime * 1.5f);
                _weights[shape] = _emotion[shape];
            }

            var recorded = Recording();

            // Voice: her mouth shapes the sounds she's making, from the Mac's track; failing that, jaw and a little lip
            // movement follow loudness, with a quick attack and a slower release.
            var meter = connection.Meter;
            if (meter != null)
                while (meter.Onsets.TryDequeue(out var onset))
                    _mouth.Onset(onset);
            var level = meter != null ? Mathf.Clamp01(meter.Level * 6f) : 0f;
            _jaw = level > _jaw ? Mathf.Lerp(_jaw, level, Time.deltaTime * 25f) : Mathf.Lerp(_jaw, level, Time.deltaTime * 12f);
            var tracked = _mouth.Sample(AudioSettings.dspTime, Add);
            if (!tracked)
            {
                Add("jawOpen", _jaw * jawAtFullVoice);
                Add("mouthFunnel", _jaw * 0.15f);
                Add("mouthLowerDownLeft", _jaw * 0.2f);
                Add("mouthLowerDownRight", _jaw * 0.2f);
            }
            Report(meter, tracked);

            Lids();
            if (!recorded)  // the recording blinks on its own
                Blink();
            foreach (var (shape, weight) in _weights)
                face.SetBlendShapeWeight(_index[shape], Mathf.Clamp01(weight) * 100f);
        }

        /// <summary>Once each time she stops talking, to the headset's log: how loud her voice reached her meter, and how
        /// much of the time her lips came from the Mac's tracks rather than her loudness. Tracks that arrive while
        /// she's never heard mean the meter isn't hearing her voice.</summary>
        void Report(VoiceMeter meter, bool tracked)
        {
            var level = meter != null ? meter.Level : 0f;
            if (level > 0.015f)
            {
                if (_trackFrames + _loudnessFrames == 0)
                    _voicePeak = 0f;
                _voiceAt = Time.time;
                _voicePeak = Mathf.Max(_voicePeak, level);
                if (tracked)
                    _trackFrames++;
                else
                    _loudnessFrames++;
                return;
            }
            var heard = _trackFrames + _loudnessFrames > 0;
            if (heard ? Time.time - _voiceAt < 1.5f : _mouth.Received < 3)
                return;
            Debug.Log(heard
                ? $"[Silverhand] mouth: her voice peaked at {_voicePeak:F3}; lips from the Mac's tracks " +
                  $"{100f * _trackFrames / (_trackFrames + _loudnessFrames):F0}% of the time ({_mouth.Received} received, " +
                  $"{_mouth.Played} played), from her loudness otherwise"
                : $"[Silverhand] mouth: {_mouth.Received} tracks from the Mac but her voice never reached the meter " +
                  $"({(meter != null ? "silent" : "missing")})");
            _trackFrames = _loudnessFrames = 0;
            _mouth.ResetCounts();
        }

        /// <summary>Adds the recorded face of the clip her body is playing (crossfading as it does), or keeps playing
        /// the last one on its own while her body is walking, sitting or leaning. False if there's no recording.</summary>
        bool Recording()
        {
            if (_clips.Count == 0 || _recorded.Length == 0)
                return false;
            if (body != null && body.StancePlayback(out var clip, out var seconds, out var next, out var nextSeconds, out var blend, out var weight)
                && weight > 0.5f && _clips.ContainsKey(clip))
            {
                var fading = next != null && _clips.ContainsKey(next);
                _ownClip = fading && blend > 0.5f ? next : clip;
                _ownSeconds = _ownClip == clip ? seconds : nextSeconds;
                Sample(clip, seconds, mocapStrength * (fading ? 1f - blend : 1f));
                if (fading)
                    Sample(next, nextSeconds, mocapStrength * blend);
                return true;
            }
            _ownClip ??= _clips.Keys.FirstOrDefault(k => k.StartsWith("calm_")) ?? _clips.Keys.First();
            _ownSeconds += Time.deltaTime;
            if (_ownSeconds * _fps >= _clips[_ownClip].Length / _columns - 1)
                _ownSeconds = 0f;
            Sample(_ownClip, _ownSeconds, mocapStrength);
            return true;
        }

        void Sample(string clip, float seconds, float strength)
        {
            var bytes = _clips[clip];
            var frames = bytes.Length / _columns;
            var at = Mathf.Clamp(seconds * _fps, 0f, frames - 1);
            var a = (int)at;
            var b = Mathf.Min(a + 1, frames - 1);
            var t = at - a;
            foreach (var (column, shape) in _recorded)
                Add(shape, Mathf.Lerp(bytes[a * _columns + column], bytes[b * _columns + column], t) / 255f * strength);
        }

        /// <summary>Upper lids follow the eyes: looking down lowers them, looking up lifts them.</summary>
        void Lids()
        {
            if (_head == null || _leftEye == null)
                return;
            var toHead = Quaternion.Inverse(_head.rotation);
            var left = toHead * _leftEye.rotation * Quaternion.Inverse(_leftEyeRest) * _headForward;
            var right = toHead * _rightEye.rotation * Quaternion.Inverse(_rightEyeRest) * _headForward;
            var pitch = Mathf.Asin(Mathf.Clamp(Vector3.Dot((left + right).normalized, _headUp), -1f, 1f)) * Mathf.Rad2Deg;
            var down = Mathf.Clamp01(-pitch / 25f);
            var up = Mathf.Clamp01(pitch / 20f);
            Add("eyeBlinkLeft", 0.4f * down);
            Add("eyeBlinkRight", 0.4f * down);
            Add("eyeWideLeft", 0.3f * up);
            Add("eyeWideRight", 0.3f * up);
        }

        void Add(string shape, float weight)
        {
            if (_index.ContainsKey(shape))
                _weights[shape] = _weights.GetValueOrDefault(shape) + weight;
        }

        void Blink()
        {
            if (Time.time >= _nextBlink)
            {
                _blinkUntil = Time.time + 0.16f;
                _secondBlink = !_secondBlink && Random.value < 0.15f;
                _nextBlink = Time.time + (_secondBlink ? 0.3f : Random.Range(2.5f, 6f));
            }
            if (Time.time >= _blinkUntil)
                return;
            var t = 1f - Mathf.Abs((_blinkUntil - Time.time) / 0.16f * 2f - 1f);  // 0 -> 1 -> 0 over the blink
            foreach (var shape in new[] { "eyeBlinkLeft", "eyeBlinkRight" })
                if (_index.ContainsKey(shape))
                    _weights[shape] = Mathf.Max(_weights.GetValueOrDefault(shape), Mathf.SmoothStep(0f, 1f, t));
        }
    }
}
