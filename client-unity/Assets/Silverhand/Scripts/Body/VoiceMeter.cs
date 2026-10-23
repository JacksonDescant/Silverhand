using System;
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
        public float Level { get; private set; }
        public readonly ConcurrentQueue<double> Onsets = new();
        readonly OnsetDetector _onsets = new();
        volatile float _rms;
        int _rate;

        void Awake() => _rate = AudioSettings.outputSampleRate;

        void OnAudioFilterRead(float[] data, int channels)
        {
            var now = AudioSettings.dspTime;
            var sum = 0f;
            for (var i = 0; i < data.Length; i++)
                sum += data[i] * data[i];
            _rms = data.Length > 0 ? Mathf.Sqrt(sum / data.Length) : 0f;
            if (_rate > 0 && channels > 0)
                _onsets.Feed(data, channels, _rate, now, Onsets.Enqueue);
        }

        void Update()
        {
            // Fast attack, slower release, like a VU meter.
            var target = _rms;
            Level = target > Level ? target : Mathf.Lerp(Level, target, Time.deltaTime * 8f);
        }
    }

    /// <summary>
    /// Where sounds start after a pause in a stream of audio, block by block, by the rule server/voice/mouth.py
    /// onsets() uses on each chunk, so the onsets heard here are the ones her mouth tracks list: 10 ms frames; a sound
    /// starts at a frame louder than 30 dB under her voice's peak after at least 0.15 s of quieter ones. The Mac knows a
    /// chunk's peak in advance; here it's the loudest recent frame, fading over a few seconds, but never so low that
    /// her voice's own noise floor (about 1e-4 RMS between words) counts as sound.
    /// It replaced a per-sample rule (a sample over 0.02 after 0.15 s of samples under 0.006) that never fired: a
    /// voice rises through 0.006 before it reaches 0.02, which restarted the quiet each time, so no mouth track ever
    /// started on the headset (2026-10-23, `make quest-mouth-timing`).
    /// </summary>
    public class OnsetDetector
    {
        const double Hop = 0.01, PeakFade = 5.0;  // s
        const int QuietFrames = 15;  // 0.15 s
        const float Below = 0.0316f;  // -30 dB
        const float Floor = 0.0008f, PeakFloor = 0.025f;  // RMS
        double _sum, _frameStart;
        int _count;
        int _quietFrames = QuietFrames;  // the stream's start counts as quiet
        float _peak = PeakFloor;

        /// <summary>Reads one block of interleaved audio starting at audio-clock time <paramref name="start"/>, and
        /// calls <paramref name="onset"/> with the time of each sound that starts in it.</summary>
        public void Feed(float[] data, int channels, int rate, double start, Action<double> onset)
        {
            var hop = Math.Max(1, (int)(rate * Hop));
            var fade = (float)Math.Exp(-Hop / PeakFade);
            var frames = data.Length / channels;
            for (var f = 0; f < frames; f++)
            {
                if (_count == 0)
                    _frameStart = start + (double)f / rate;
                var sample = data[f * channels];
                _sum += sample * sample;
                if (++_count < hop)
                    continue;
                var rms = (float)Math.Sqrt(_sum / _count);
                _sum = 0;
                _count = 0;
                _peak = Math.Max(rms, Math.Max(PeakFloor, _peak * fade));
                var loud = rms > Math.Max(_peak * Below, Floor);
                if (loud && _quietFrames >= QuietFrames)
                    onset(_frameStart);
                _quietFrames = loud ? 0 : _quietFrames + 1;
            }
        }
    }
}
