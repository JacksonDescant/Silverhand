using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using Silverhand.Body;
using Silverhand.Protocol;
using UnityEngine;

namespace Silverhand.Editor
{
    /// <summary>
    /// Her mouth's timing replayed on a captured session (`make quest-mouth-timing`): her voice and messages as the
    /// fake headset got them (`scripts/body_smoke.py --capture`, data/body-smoke/capture/) go through the headset's own
    /// onset detection (OnsetDetector) and track timing (MouthTracks), on the audio clock the headset would have: each
    /// frame of her voice plays when it arrives or when the one before it ends, silence in between. Writes, at 72 fps,
    /// which track is playing and how far into it (data/body-smoke/capture/timing.json), for scripts/mouth_timing.py to
    /// score against where each track's sounds really are.
    /// </summary>
    public static class MouthTiming
    {
        const double Tick = 1.0 / 72;
        const int Block = 480;  // samples per block fed to the detector, like an audio callback

        public static void Run()
        {
            ValidateLateStart();
            var dir = Environment.GetEnvironmentVariable("SILVERHAND_MOUTH_CAPTURE_DIR") ??
                Path.GetFullPath(Path.Combine("..", "data", "body-smoke", "capture"));
            var capture = JObject.Parse(File.ReadAllText(Path.Combine(dir, "capture.json")));
            var rate = (int)capture["rate"]!;
            var bytes = File.ReadAllBytes(Path.Combine(dir, "voice.pcm"));
            var pcm = new float[bytes.Length / 2];
            for (var i = 0; i < pcm.Length; i++)
                pcm[i] = BitConverter.ToInt16(bytes, 2 * i) / 32768f;
            var messages = capture["messages"]!.Select(m => ((double)m[0]!, m[1]!.ToString(Newtonsoft.Json.Formatting.None)))
                .OrderBy(m => m.Item1).ToList();

            // The audio clock: every frame starts when it arrives or when the previous one ends, whichever is later.
            var timeline = new List<(double start, int offset, int count)>();
            double end = 0;
            var offset = 0;
            foreach (var frame in capture["frames"]!)
            {
                var start = Math.Max((double)frame[0]!, end);
                var count = (int)frame[1]!;
                timeline.Add((start, offset, count));
                offset += count;
                end = start + (double)count / rate;
            }

            var detector = new OnsetDetector();
            var tracks = new MouthTracks();
            var onsets = new List<double>();
            var ticks = new JArray();
            var received = new JArray();
            var next = 0;
            var tick = 0.0;
            var block = new float[Block];
            var clock = 0.0;

            void Deliver(double now)
            {
                for (; next < messages.Count && messages[next].Item1 <= now; next++)
                {
                    var message = Messages.ParseServer(messages[next].Item2);
                    if (message is Mouth mouth)
                    {
                        tracks.Add(mouth, now);
                        received.Add(new JArray(Math.Round(now, 4), mouth.Onsets.Count > 0 ? mouth.Onsets[0] : 0f));
                    }
                    else if (message is SpeakingState { State: SpeakingStateState.Interrupted })
                        tracks.Clear();
                    else if (message is SpeakingState { State: SpeakingStateState.Started })
                        tracks.Begin(now);
                }
            }

            void Play(float[] samples, int count, double start)
            {
                Deliver(start);
                var data = count == samples.Length ? samples : samples.Take(count).ToArray();
                detector.Feed(data, 1, rate, start, at =>
                {
                    onsets.Add(at);
                    tracks.Onset(at);
                });
                var blockEnd = start + (double)count / rate;
                for (; tick < blockEnd; tick += Tick)
                {
                    Deliver(tick);
                    var jaw = 0f;
                    var tracked = tracks.Sample(tick, (shape, weight) => { if (shape == "jawOpen") jaw = weight; });
                    var id = tracks.Playing(tick, out var seconds);
                    if (!tracked)
                        id = -1;
                    ticks.Add(new JArray(Math.Round(tick, 4), id, Math.Round(seconds, 4), Math.Round(jaw, 3)));
                }
            }

            var silence = new float[Block];
            foreach (var (start, at, count) in timeline)
            {
                for (; clock + (double)Block / rate <= start; clock += (double)Block / rate)
                    Play(silence, Block, clock);  // nothing arriving: the headset plays silence
                for (var i = 0; i < count; i += Block)
                {
                    var n = Math.Min(Block, count - i);
                    Array.Copy(pcm, at + i, block, 0, n);
                    Play(block, n, start + (double)i / rate);
                }
                clock = start + (double)count / rate;
            }

            var result = new JObject
            {
                ["onsets"] = new JArray(onsets.Select(o => Math.Round(o, 4))),
                ["received"] = received,
                ["ticks"] = ticks,
                ["timeline"] = new JArray(timeline.Select(f => new JArray(Math.Round(f.start, 4), f.offset, f.count))),
            };
            File.WriteAllText(Path.Combine(dir, "timing.json"), result.ToString(Newtonsoft.Json.Formatting.None));
            Debug.Log($"[Silverhand] mouth timing: {onsets.Count} onsets heard, {received.Count} tracks, " +
                      $"{ticks.Count(t => (int)t[1] >= 0)} of {ticks.Count} ticks on a track -> {dir}/timing.json");
        }

        static void ValidateLateStart()
        {
            Mouth Section(int frames, int section) => new Mouth
            {
                Fps = 50, Shapes = new List<string> { "jawOpen" },
                Frames = Convert.ToBase64String(new byte[frames]), Onsets = new List<float> { 0.1f },
                Gap = section == 0 ? -1 : 0, Section = section,
            };
            var tracks = new MouthTracks();
            tracks.Begin(0.2);
            tracks.Onset(0.3);
            tracks.Add(Section(30, 0), 0.95); // first 0.6 s has already played
            tracks.Sample(0.95, (_, _) => { });
            tracks.Add(Section(50, 1), 1.1);
            if (!tracks.Sample(1.1, (_, _) => { }) || tracks.Playing(1.1, out var at) != 1 || Math.Abs(at - 0.35) > 0.001)
                throw new Exception("Late first mouth section lost the reply's original onset.");
            tracks.Clear();
            tracks.Begin(4);
            tracks.Onset(4.1);
            tracks.Add(Section(50, 0), 4.2);
            tracks.Sample(4.2, (_, _) => { });
            if (tracks.Playing(4.2, out at) != 2 || Math.Abs(at - 0.25) > 0.001)
                throw new Exception("Interrupted mouth track leaked into the next reply.");
            Debug.Log("[Silverhand] mouth regression checks: late-start chain and interrupted-reply reset passed");
        }
    }
}
