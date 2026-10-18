using System.Collections.Generic;
using System.Linq;
using Silverhand.Net;
using UnityEngine;
using UnityEngine.XR;

namespace Silverhand.Body
{
    /// <summary>
    /// What she costs the headset (docs/avatar-fidelity.md): every two seconds, one log line with the frame rate, the
    /// app's GPU and CPU time per frame (Meta's perf metrics), GPU and CPU load, and whether she was in view, how far
    /// away and whether she was talking. `make quest-perf` collects the lines and summarizes them, split by whether
    /// she was in view, so each fidelity change can be measured against the 72 fps budget (13.9 ms a frame).
    /// </summary>
    public class PerfMeter : MonoBehaviour
    {
        [SerializeField] SilverhandConnection connection;
        [Tooltip("The user's head: the camera rig's centre eye.")]
        [SerializeField] Transform head;
        [SerializeField] float every = 2f;

        Renderer[] _her;
        VoiceMeter _meter;
        readonly List<float> _frames = new();
        float _gpu, _cpu;
        int _gpuSamples, _cpuSamples, _visible, _speaking, _windows;
        float _distance;
        float _next;

        void Start()
        {
            _her = GetComponentsInChildren<Renderer>();
            connection.VoiceStreamStarted += voice => _meter = voice.GetComponent<VoiceMeter>() ?? voice.gameObject.AddComponent<VoiceMeter>();
            _next = Time.unscaledTime + every;
        }

        /// <summary>Logged with each window's line, so a measurement started after the app always has it: the eye
        /// buffers only have their size once XR is running.</summary>
        string Setup()
        {
            // Index counts, not triangles: the mesh isn't readable in a build
            var tris = GetComponentsInChildren<SkinnedMeshRenderer>()
                .Sum(r => Enumerable.Range(0, r.sharedMesh.subMeshCount).Sum(i => (long)r.sharedMesh.GetIndexCount(i)) / 3);
            return $"eye texture {XRSettings.eyeTextureWidth}x{XRSettings.eyeTextureHeight}, " +
                   $"render scale {XRSettings.eyeTextureResolutionScale:F2}, refresh {OVRPlugin.systemDisplayFrequency:F0} Hz, " +
                   $"her {tris} triangles in {_her.Sum(r => r.sharedMaterials.Length)} parts";
        }

        void Update()
        {
            _frames.Add(Time.unscaledDeltaTime);
            if (OVRPlugin.GetPerfMetricsFloat(OVRPlugin.PerfMetrics.App_GpuTime_Float) is { } gpu && gpu > 0f)
            {
                _gpu += Ms(gpu);
                _gpuSamples++;
            }
            if (OVRPlugin.GetPerfMetricsFloat(OVRPlugin.PerfMetrics.App_CpuTime_Float) is { } cpu && cpu > 0f)
            {
                _cpu += Ms(cpu);
                _cpuSamples++;
            }
            // In the user's view: her chest inside the centre eye's frustum. (Renderer.isVisible also counts the
            // shadow pass, so it's always true.)
            var eye = head != null ? head.GetComponent<Camera>() : Camera.main;
            if (eye != null)
            {
                var chest = eye.WorldToViewportPoint(transform.position + Vector3.up * 1.3f);
                if (chest.z > 0f && chest.x is > 0f and < 1f && chest.y is > 0f and < 1f)
                    _visible++;
            }
            if (_meter != null && _meter.Level > 0.015f)
                _speaking++;
            _distance += head != null ? Vector3.Distance(head.position, transform.position + Vector3.up * 1.5f) : 0f;

            if (Time.unscaledTime < _next)
                return;
            _next = Time.unscaledTime + every;
            var n = _frames.Count;
            var seconds = _frames.Sum();
            var worst = _frames.Max();
            // Load is logged as the runtime reports it (0..1 or 0..100).
            var gpuUtil = OVRPlugin.GetPerfMetricsFloat(OVRPlugin.PerfMetrics.System_GpuUtilPercentage_Float);
            var cpuUtil = OVRPlugin.GetPerfMetricsFloat(OVRPlugin.PerfMetrics.System_CpuUtilAveragePercentage_Float);
            var cpuWorst = OVRPlugin.GetPerfMetricsFloat(OVRPlugin.PerfMetrics.System_CpuUtilWorstPercentage_Float);
            var dropped = OVRPlugin.GetPerfMetricsInt(OVRPlugin.PerfMetrics.Compositor_DroppedFrameCount_Int);
            var spacewarp = OVRPlugin.GetPerfMetricsInt(OVRPlugin.PerfMetrics.Compositor_SpaceWarp_Mode_Int);
            if (_windows++ % 15 == 0)  // every 30 s
                Debug.Log($"[Silverhand] perf setup: {Setup()}");
            Debug.Log("[Silverhand] perf " + string.Join(" ",
                $"fps={n / seconds:F1}", $"fps_min={1f / worst:F1}",
                $"gpu_ms={(_gpuSamples > 0 ? _gpu / _gpuSamples : -1f):F2}",
                $"cpu_ms={(_cpuSamples > 0 ? _cpu / _cpuSamples : -1f):F2}",
                $"gpu_util={gpuUtil ?? -1f:F2}", $"cpu_util={cpuUtil ?? -1f:F2}", $"cpu_worst={cpuWorst ?? -1f:F2}",
                $"dropped={dropped ?? -1}", $"spacewarp={spacewarp ?? -1}",
                $"her_visible={(float)_visible / n:F2}", $"her_dist={_distance / n:F2}", $"speaking={(float)_speaking / n:F2}"));
            _frames.Clear();
            _gpu = _cpu = _distance = 0f;
            _gpuSamples = _cpuSamples = _visible = _speaking = 0;
        }

        // Frame times come in seconds or milliseconds depending on the runtime; a frame never takes a second.
        static float Ms(float time) => time < 1f ? time * 1000f : time;
    }
}
