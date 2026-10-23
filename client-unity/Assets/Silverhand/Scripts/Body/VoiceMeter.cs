using System.Collections.Concurrent;
using UnityEngine;

namespace Silverhand.Body
{
    /// <summary>
    /// How loud her voice is right now (RMS, 0..1), and when each of her sounds starts after a pause (Onsets, on the
    /// audio clock, AudioSettings.dspTime), which her mouth tracks are anchored to (MouthTracks). It reads the audio
    /// thread's buffer, so it must sit after LiveKit's AudioProbe on the voice GameObject: SilverhandConnection keeps
    /// one there (Meter), re-adding it whenever LiveKit's probe is re-added behind it.
    /// </summary>
    public class VoiceMeter : MonoBehaviour
    {
        // An onset: a sample above Loud after at least Quiet seconds under Soft (server/voice/mouth.py onsets() marks
        // the same moments in the chunk's audio).
        const float Loud = 0.02f, Soft = 0.006f, Quiet = 0.15f;

        public float Level { get; private set; }
        public readonly ConcurrentQueue<double> Onsets = new();
        volatile float _rms;
        int _rate;
        double _quietSeconds = Quiet;

        void Awake() => _rate = AudioSettings.outputSampleRate;

        void OnAudioFilterRead(float[] data, int channels)
        {
            var now = AudioSettings.dspTime;
            var sum = 0f;
            for (var i = 0; i < data.Length; i++)
                sum += data[i] * data[i];
            _rms = data.Length > 0 ? Mathf.Sqrt(sum / data.Length) : 0f;
            if (_rate <= 0 || channels <= 0)
                return;
            var frames = data.Length / channels;
            for (var f = 0; f < frames; f++)
            {
                var sample = Mathf.Abs(data[f * channels]);
                if (sample > Loud && _quietSeconds >= Quiet)
                    Onsets.Enqueue(now + (double)f / _rate);
                _quietSeconds = sample > Soft ? 0 : _quietSeconds + 1.0 / _rate;
            }
        }

        void Update()
        {
            // Fast attack, slower release, like a VU meter.
            var target = _rms;
            Level = target > Level ? target : Mathf.Lerp(Level, target, Time.deltaTime * 8f);
        }
    }
}
