using UnityEngine;

namespace Silverhand.Body
{
    /// <summary>
    /// How loud her voice is right now (RMS, 0..1). It reads the audio thread's buffer, so it must sit after
    /// LiveKit's AudioProbe on the voice GameObject: SilverhandConnection adds it when her voice starts.
    /// </summary>
    public class VoiceMeter : MonoBehaviour
    {
        public float Level { get; private set; }
        volatile float _rms;

        void OnAudioFilterRead(float[] data, int channels)
        {
            var sum = 0f;
            for (var i = 0; i < data.Length; i++)
                sum += data[i] * data[i];
            _rms = data.Length > 0 ? Mathf.Sqrt(sum / data.Length) : 0f;
        }

        void Update()
        {
            // Fast attack, slower release, like a VU meter.
            var target = _rms;
            Level = target > Level ? target : Mathf.Lerp(Level, target, Time.deltaTime * 8f);
        }
    }
}
