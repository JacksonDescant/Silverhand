using System;
using System.Collections.Generic;
using Silverhand.Protocol;

namespace Silverhand.Body
{
    /// <summary>
    /// Her lips from the Mac (`mouth` messages, server/voice/mouth.py): one track of mouth-shape weights per chunk of her
    /// voice, played in time with that chunk's sound. Messages and audio reach the headset by different paths, so a
    /// track isn't played from when it arrives: it starts when the chunk's first sound plays, as VoiceMeter hears it on
    /// the audio clock, and each later sound that follows a pause pulls it back in step (the track lists where those
    /// are). A track that arrives after its chunk has started is anchored to the sound that just began.
    /// </summary>
    public class MouthTracks
    {
        const double Resync = 0.25;  // an onset this close to one the track expects is that one
        const double Stale = 30;  // a track never started within this is dropped

        class Track
        {
            public float Fps;
            public float[] Onsets;
            public string[] Shapes;
            public byte[] Frames;
            public int Count;
            public double Received;
            public double Duration => Count / Fps;
        }

        readonly Queue<Track> _pending = new();
        Track _active;
        public int Received { get; private set; }  // tracks, since Clear or ResetCounts
        public int Played { get; private set; }
        double _anchor;  // audio-clock time of the active track's t = 0
        double _lastOnset = -1;

        public void Add(Mouth message, double now)
        {
            var frames = Convert.FromBase64String(message.Frames);
            var shapes = message.Shapes.ToArray();
            if (shapes.Length == 0 || frames.Length < shapes.Length || message.Fps <= 0f)
                return;
            Received++;
            _pending.Enqueue(new Track
            {
                Fps = message.Fps, Onsets = message.Onsets.Count > 0 ? message.Onsets.ToArray() : new[] { 0f },
                Shapes = shapes, Frames = frames, Count = frames.Length / shapes.Length, Received = now,
            });
        }

        /// <summary>A sound started after a pause, at this audio-clock time.</summary>
        public void Onset(double at)
        {
            _lastOnset = at;
            if (_active != null)
            {
                var t = at - _anchor;
                if (t < _active.Duration + Resync)
                {
                    foreach (var expected in _active.Onsets)
                        if (Math.Abs(t - expected) < Resync)
                        {
                            _anchor = at - expected;
                            return;
                        }
                    if (t < _active.Duration)
                        return;  // a sound the track didn't expect (a breath, a click): keep going
                }
                _active = null;
            }
            Start(at);
        }

        void Start(double onset)
        {
            if (_pending.Count == 0)
                return;
            _active = _pending.Dequeue();
            _anchor = onset - _active.Onsets[0];
            Played++;
        }

        public void ResetCounts() => Received = Played = 0;

        public void Clear()
        {
            _pending.Clear();
            _active = null;
        }

        /// <summary>Adds the mouth at audio-clock time <paramref name="now"/> through <paramref name="add"/>; false
        /// when no track covers it (so the caller can fall back to her loudness).</summary>
        public bool Sample(double now, Action<string, float> add)
        {
            while (_pending.Count > 0 && now - _pending.Peek().Received > Stale)
                _pending.Dequeue();
            if (_active == null && _lastOnset >= 0 && _pending.Count > 0 && now - _lastOnset < _pending.Peek().Duration)
                Start(_lastOnset);  // it came after its chunk had started playing
            if (_active == null)
                return false;
            var t = now - _anchor;
            if (t >= _active.Duration)
            {
                _active = null;
                return false;
            }
            if (t < 0)
                return false;
            var at = (float)(t * _active.Fps);
            var a = Math.Min((int)at, _active.Count - 1);
            var b = Math.Min(a + 1, _active.Count - 1);
            var blend = at - a;
            var columns = _active.Shapes.Length;
            for (var c = 0; c < columns; c++)
            {
                var weight = (_active.Frames[a * columns + c] * (1f - blend) + _active.Frames[b * columns + c] * blend) / 255f;
                if (weight > 0f)
                    add(_active.Shapes[c], weight);
            }
            return true;
        }
    }
}
