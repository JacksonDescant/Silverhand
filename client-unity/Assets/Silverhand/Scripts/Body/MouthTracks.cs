using System;
using System.Collections.Generic;
using Silverhand.Protocol;

namespace Silverhand.Body
{
    /// <summary>
    /// Her lips from the Mac (`mouth` messages, server/voice/mouth.py): tracks of mouth-shape weights, a few per chunk of
    /// her voice (its sections, sent while its audio is still being made), played in time with its sound on the audio
    /// clock. Messages and audio reach the headset by different paths, and a reply's first can arrive after it has
    /// started playing. Where each one goes:
    /// - a reply's first chunk starts at the reply's first sound: the first onset VoiceMeter heard since the last
    ///   track ended, less how late a reply's first sound tends to be heard: 0 to 0.14 s in captured sessions,
    ///   varying with the receiver's jitter buffer, so it's learnt from how far the next sound heard in that reply
    ///   pulls its track back in step;
    /// - each later one follows the one before it, where that one ended plus the pause the Mac put in between (`gap`;
    ///   none between a chunk's sections), whether or not its first sound is heard (with pauses of about 0.15 s
    ///   between chunks, often not);
    /// - every sound heard after a pause pulls the playing track back in step with the one it lists nearby, and a
    ///   track placed without hearing its first sound takes the first one heard soon after as that.
    /// Before, a track started only at an onset (or at the last one heard, if it came late): with most tracks late and
    /// a chunk's first sound often unheard, her lips were in time with her voice 12% of the time (2026-10-23,
    /// `make quest-mouth-timing`).
    /// </summary>
    public class MouthTracks
    {
        const double Resync = 0.25;  // an onset this close to one the track expects is that one
        const double FirstSound = 0.8;  // a track placed without its first sound: an onset this soon after is it
        const double Stale = 30;  // a track never started within this is dropped
        const double Memory = 30;  // seconds of onsets kept
        const double Learn = 0.3, MostLate = 0.3;  // how fast the reply-start delay is learnt; its limit (s)

        class Track
        {
            public int Id;  // in the order received
            public float Fps;
            public float[] Onsets;
            public string[] Shapes;
            public byte[] Frames;
            public int Count;
            public double Received;
            public double Gap;  // after the reply's previous chunk; < 0 for its first
            public bool ChunkStart;  // a chunk's first section: it starts where the chunk's sound does
            public double FirstOnset => Onsets.Length > 0 ? Onsets[0] : 0;
            public double Duration => Count / Fps;
        }

        readonly Queue<Track> _pending = new();
        readonly List<double> _heard = new();  // onsets, oldest first
        Track _active;
        double _anchor;  // audio-clock time of the active track's t = 0
        bool _confirmed;  // the active track has heard a sound it lists
        bool _replyStart;  // the active track is a reply's first chunk, placed by its first sound
        bool _learning;  // nothing since this reply's start has pulled a track in step yet
        double _startLate = 0.05;  // how much later a reply's first sound is heard than it is in its chunk
        double _lastEnd = double.NegativeInfinity;  // when the last track to play ended
        double _replySince = double.NegativeInfinity;
        int _received, _countedFrom;

        public int Received => _received - _countedFrom;  // tracks, since ResetCounts
        public int Played { get; private set; }

        public void Add(Mouth message, double now)
        {
            var frames = Convert.FromBase64String(message.Frames);
            var shapes = message.Shapes.ToArray();
            if (shapes.Length == 0 || frames.Length < shapes.Length || message.Fps <= 0f)
                return;
            _pending.Enqueue(new Track
            {
                Id = _received++,
                Fps = message.Fps, Onsets = message.Onsets.ToArray(), Shapes = shapes, Frames = frames,
                Count = frames.Length / shapes.Length, Received = now, Gap = message.Gap, ChunkStart = message.Section == 0,
            });
        }

        /// <summary>A sound started after a pause, at this audio-clock time.</summary>
        public void Onset(double at)
        {
            _heard.Add(at);
            while (_heard[0] < at - Memory)
                _heard.RemoveAt(0);
            if (_active != null)
            {
                var t = at - _anchor;
                if (t < _active.Duration + Resync)
                {
                    for (var i = 0; i < _active.Onsets.Length; i++)
                        if (Math.Abs(t - _active.Onsets[i]) < Resync)
                        {
                            if (!_replyStart || i > 0)  // the reply's first sound is what placed it
                                Snap(at - _active.Onsets[i]);
                            return;
                        }
                    if (!_confirmed && _active.ChunkStart && t < _active.FirstOnset + FirstSound)
                    {
                        _anchor = at - _active.FirstOnset;  // its first sound came late (her audio stalled?)
                        _confirmed = true;
                        _learning = false;
                        return;
                    }
                    if (t < _active.Duration)
                        return;  // a sound the track didn't expect (a breath, a click): keep going
                }
                Finish();
            }
            Next(at);
        }

        /// <summary>Pulls the playing track in step: its t = 0 is at <paramref name="anchor"/>. The first time in a reply,
        /// how far it moves is how far off the allowance for the reply's first sound was (everything since was placed
        /// from that sound, end to end).</summary>
        void Snap(double anchor)
        {
            if (_learning)
            {
                _startLate = Math.Clamp(_startLate + Learn * (_anchor - anchor), 0, MostLate);
                _learning = false;
            }
            _anchor = anchor;
            _confirmed = true;
        }

        void Finish()
        {
            _lastEnd = _anchor + _active.Duration;
            _active = null;
        }

        /// <summary>Starts the next track if its place on the audio clock has come by <paramref name="now"/>.</summary>
        void Next(double now)
        {
            while (_active == null && _pending.Count > 0)
            {
                var track = _pending.Peek();
                if (now - track.Received > Stale)
                {
                    _pending.Dequeue();
                    continue;
                }
                double anchor;
                var follows = track.Gap >= 0 && now - _lastEnd < track.Gap + track.Duration + 2 * FirstSound;
                if (follows)
                {
                    anchor = _lastEnd + track.Gap;
                    if (now < anchor)
                        return;
                    if (now >= anchor + track.Duration)
                    {
                        _pending.Dequeue();  // over before it arrived: keep the chain going for the next one
                        _lastEnd = anchor + track.Duration;
                        continue;
                    }
                }
                else
                {
                    // A reply's first chunk (or one whose chunk before never played): at the first sound heard since
                    // the last track ended, if that's recent enough to be this chunk's.
                    var since = double.IsNegativeInfinity(_replySince) ? now - track.Duration : _replySince;
                    var first = _heard.FindIndex(h => h > _lastEnd && h >= since);
                    if (first < 0)
                        return;
                    anchor = _heard[first] - _startLate - track.FirstOnset;
                    if (now >= anchor + track.Duration)
                    {
                        // Late first section: keep its real end so following sections retain the correct clock.
                        _pending.Dequeue();
                        _lastEnd = anchor + track.Duration;
                        continue;
                    }
                }
                _pending.Dequeue();
                _active = track;
                _anchor = anchor;
                _confirmed = !follows;
                _replyStart = !follows;
                _learning |= !follows;
                Played++;
                if (follows)
                    Confirm(now);
            }
        }

        /// <summary>Pulls a track just placed after the one before it in step with a sound already heard that it lists.</summary>
        void Confirm(double now)
        {
            foreach (var heard in _heard)
            {
                if (heard < _anchor - Resync || heard > now)
                    continue;
                foreach (var expected in _active.Onsets)
                    if (Math.Abs(heard - _anchor - expected) < Resync)
                    {
                        Snap(heard - expected);
                        return;
                    }
            }
        }

        public void ResetCounts()
        {
            _countedFrom = _received;
            Played = 0;
        }

        /// <summary>She was cut off: what's queued won't play.</summary>
        public void Clear()
        {
            _pending.Clear();
            _active = null;
            _heard.Clear();
            _lastEnd = double.NegativeInfinity;
            _replySince = double.NegativeInfinity;
        }

        /// <summary>A new reply started. Retain its first sound even when its first mouth section arrives late.</summary>
        public void Begin(double now)
        {
            // Audio and reliable data can arrive in either order. Keep a small look-back for already-heard audio.
            var recent = _heard.FindAll(h => h >= now - Resync);
            Clear();
            _heard.AddRange(recent);
            _replySince = now - Resync;
        }

        /// <summary>For replaying captured sessions (Editor/MouthTiming.cs): which track is playing (its number in the
        /// order received, -1 for none) and how far into it <paramref name="now"/> is.</summary>
        public int Playing(double now, out double seconds)
        {
            seconds = _active != null ? now - _anchor : 0;
            return _active?.Id ?? -1;
        }

        /// <summary>Adds the mouth at audio-clock time <paramref name="now"/> through <paramref name="add"/>; false
        /// when no track covers it (so the caller can fall back to her loudness).</summary>
        public bool Sample(double now, Action<string, float> add)
        {
            if (_active != null && now - _anchor >= _active.Duration)
                Finish();
            if (_active == null)
                Next(now);
            if (_active == null)
                return false;
            var t = now - _anchor;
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
