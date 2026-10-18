using System.Collections.Generic;
using Silverhand.Net;
using Silverhand.Protocol;
using UnityEngine;

namespace Silverhand.Body
{
    /// <summary>
    /// Her face, from the shapes baked out of the MetaHuman rig (scripts/avatar/bake_face.py):
    /// - blinks every few seconds, sometimes twice;
    /// - her jaw and lips follow the loudness of her voice (a stand-in until viseme lip-sync, docs/m5-body.md
    ///   Phase 5);
    /// - `emotion` messages from the Mac ease her face into a preset (smile for warm, brows down for irritated…)
    ///   that relaxes toward neutral over time, since nobody holds an expression for a whole conversation.
    /// Shapes it doesn't find on the mesh are skipped, so any avatar with ARKit-named blendshapes works.
    /// </summary>
    public class FaceDriver : MonoBehaviour
    {
        [SerializeField] SilverhandConnection connection;
        [SerializeField] SkinnedMeshRenderer face;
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

        readonly Dictionary<string, int> _index = new();
        readonly Dictionary<string, float> _target = new();
        readonly Dictionary<string, float> _emotion = new();  // eased toward the preset, kept between frames
        readonly Dictionary<string, float> _weights = new();  // this frame: emotion + voice + blink
        float _emotionSince;
        float _emotionIntensity;
        float _nextBlink;
        float _blinkUntil;
        bool _secondBlink;
        VoiceMeter _meter;
        float _jaw;

        void Start()
        {
            var mesh = face.sharedMesh;
            for (var i = 0; i < mesh.blendShapeCount; i++)
                _index[mesh.GetBlendShapeName(i)] = i;
            connection.MessageReceived += OnMessage;
            connection.VoiceStreamStarted += voice => _meter = voice.GetComponent<VoiceMeter>() ?? voice.gameObject.AddComponent<VoiceMeter>();
            _nextBlink = Time.time + Random.Range(1.5f, 4f);
            Debug.Log($"[Silverhand] face: {_index.Count} shapes on {face.name}");
        }

        void OnMessage(object message)
        {
            if (message is not Protocol.Emotion emotion || !Emotions.TryGetValue(emotion.Name, out var preset))
                return;
            _target.Clear();
            foreach (var (shape, weight) in preset)
                _target[shape] = weight;
            _emotionSince = Time.time;
            _emotionIntensity = Mathf.Clamp01(emotion.Intensity <= 0 ? 1f : emotion.Intensity);
        }

        void Update()
        {
            var fade = Mathf.Lerp(1f, 0.33f, (Time.time - _emotionSince) / emotionHold) * _emotionIntensity;
            _weights.Clear();
            foreach (var shape in _index.Keys)
            {
                var goal = _target.TryGetValue(shape, out var w) ? w * fade : 0f;
                _emotion[shape] = Mathf.MoveTowards(_emotion.GetValueOrDefault(shape), goal, Time.deltaTime * 1.5f);
                _weights[shape] = _emotion[shape];
            }

            // Voice: jaw and a little lip movement follow loudness, with a quick attack and a slower release.
            var level = _meter != null ? Mathf.Clamp01(_meter.Level * 6f) : 0f;
            _jaw = level > _jaw ? Mathf.Lerp(_jaw, level, Time.deltaTime * 25f) : Mathf.Lerp(_jaw, level, Time.deltaTime * 12f);
            Add("jawOpen", _jaw * jawAtFullVoice);
            Add("mouthFunnel", _jaw * 0.15f);
            Add("mouthLowerDownLeft", _jaw * 0.2f);
            Add("mouthLowerDownRight", _jaw * 0.2f);

            Blink();
            foreach (var (shape, weight) in _weights)
                face.SetBlendShapeWeight(_index[shape], Mathf.Clamp01(weight) * 100f);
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
