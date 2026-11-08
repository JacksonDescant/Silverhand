using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Text;
using LiveKit;
using LiveKit.Proto;
using Newtonsoft.Json.Linq;
using Silverhand.Body;
using Silverhand.Protocol;
using Room = LiveKit.Room;
using RoomOptions = LiveKit.RoomOptions;
using UnityEngine;
using UnityEngine.Networking;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

namespace Silverhand.Net
{
    /// <summary>
    /// The link to her on the Mac. It asks the bot for a session (POST /start {"transport": "livekit"}), joins
    /// the LiveKit room, sends the microphone up (with echo cancellation against what the headset plays), plays
    /// her voice from <see cref="voice"/> (on her head, spatialized), and carries the data channel
    /// (protocol/README.md). If the Mac goes away it keeps retrying.
    ///
    /// It only connects while the app has focus: if the app is paused mid-connect (taking the headset off, or the
    /// system's own screens while it wakes), LiveKit's native layer times out and is broken for good ("FFI panic").
    /// If that happens anyway, the app restarts itself. Once connected, it keeps checking that the microphone is
    /// still capturing, and restarts it if not (WatchMicrophone).
    ///
    /// The Mac's address is <see cref="serverHost"/>, or silverhand.json in the app's files folder, so it can
    /// change without a rebuild: {"server": "192.168.1.69"}
    ///   adb push silverhand.json /sdcard/Android/data/com.silverhand.companion/files/
    /// </summary>
    public class SilverhandConnection : MonoBehaviour
    {
        [SerializeField] string serverHost = "192.168.1.69";
        [SerializeField] int serverPort = 7860;
        [Tooltip("Where her voice plays from: an AudioSource on her head.")]
        [SerializeField] AudioSource voice;
        [SerializeField] bool echoCancellation = true;
        [SerializeField] float retrySeconds = 3f;
        [Tooltip("Seconds the app must have had focus before it connects (the headset settling after it wakes).")]
        [SerializeField] float settleSeconds = 2f;

        /// <summary>The room is joined and she (the bot) is in it, so messages will be heard. Fires again if
        /// she rejoins. LiveKit doesn't keep data for participants who join later, so announce state here.</summary>
        public event Action Connected;
        public event Action Disconnected;
        public event Action<object> MessageReceived;
#if UNITY_EDITOR
        // Local motor tests use the same subscribers as received network messages, without running an AI model.
        public event Action<object> EditorMessageSent;
        public bool HasEditorObservers => EditorMessageSent != null;
        public void InjectEditorMessage(object message)
        {
            if (IsConnected)
                throw new InvalidOperationException("Disconnect the AI server before running local body tests.");
            DispatchServer(message);
        }
#endif
        /// <summary>Her voice started streaming into <see cref="Voice"/>.</summary>
        public event Action<AudioSource> VoiceStreamStarted;

        public bool IsConnected => _room != null && _connected;
        public AudioSource Voice => voice;
        /// <summary>How loud her voice is and where its sounds start (<see cref="VoiceMeter"/>), for her mouth, body and
        /// the perf log. Null until her voice streams. It can be replaced (KeepMeterAfterProbe), so read it each time.
        /// </summary>
        public VoiceMeter Meter { get; private set; }

        Room _room;
        bool _connected;
        AudioStream _herVoice;
        MicrophoneSource _mic;
        GameObject _micObject;
        float _focusedSince;
        bool _restarting;
        string _micDevice;
        readonly List<MonoBehaviour> _voiceParts = new();
        int _micPosition;
        float _micMovedAt;
        ActionSequencer _sequences;

        void Awake()
        {
            _sequences = GetComponent<ActionSequencer>() ?? gameObject.AddComponent<ActionSequencer>();
            _sequences.Bind(this, message => MessageReceived?.Invoke(message));
            // Plain lines for routine logs: with a stack trace on every line, the headset's log buffer rolled over in
            // under two minutes and lost the evidence of a failed session (2026-10-17).
            Application.SetStackTraceLogType(LogType.Log, StackTraceLogType.None);
            Application.SetStackTraceLogType(LogType.Warning, StackTraceLogType.None);
        }

        void OnEnable() => Application.logMessageReceived += WatchForPanic;
        void OnDisable() => Application.logMessageReceived -= WatchForPanic;
        void OnApplicationFocus(bool focused) => _focusedSince = focused ? Time.realtimeSinceStartup : float.MaxValue;

        IEnumerator Start()
        {
#if UNITY_EDITOR
            // Editor and brain share a Mac. Preserve the saved LAN address for the Quest build.
            serverHost = "127.0.0.1";
            Application.runInBackground = true;
#endif
            LoadOverride();
#if UNITY_EDITOR
            if (Environment.GetEnvironmentVariable("SILVERHAND_EDITOR_NO_MIC") != "1")
                yield return RequestMicrophone();
#else
            yield return RequestMicrophone();
#endif
            while (true)
            {
                while (!ReadyForSession)
                    yield return null;
                yield return Session();
                yield return new WaitForSeconds(retrySeconds);
            }
        }

        bool ReadyForSession
        {
            get
            {
#if UNITY_EDITOR
                // XR Simulator owns focus while the user moves the simulated head/controllers.
                return true;
#else
                return Application.isFocused && Time.realtimeSinceStartup - _focusedSince >= settleSeconds;
#endif
            }
        }

        /// <summary>Send a client message (protocol/README.md). Poses go lossy; everything else reliable.</summary>
        public void Send(object message, bool reliable = true)
        {
            _sequences?.Observe(message);
#if UNITY_EDITOR
            EditorMessageSent?.Invoke(message);
#endif
            if (!IsConnected)
                return;
            _room.LocalParticipant.PublishData(Encoding.UTF8.GetBytes(Messages.Serialize(message)), reliable: reliable);
        }

        void LoadOverride()
        {
            var path = Path.Combine(Application.persistentDataPath, "silverhand.json");
            if (!File.Exists(path))
                return;
            try
            {
                var config = JObject.Parse(File.ReadAllText(path));
                serverHost = (string)config["server"] ?? serverHost;
                serverPort = (int?)config["port"] ?? serverPort;
                Debug.Log($"[Silverhand] server from {path}: {serverHost}:{serverPort}");
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[Silverhand] ignoring {path}: {e.Message}");
            }
        }

        IEnumerator RequestMicrophone()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            if (!Permission.HasUserAuthorizedPermission(Permission.Microphone))
            {
                Permission.RequestUserPermission(Permission.Microphone);
                while (!Permission.HasUserAuthorizedPermission(Permission.Microphone))
                    yield return new WaitForSeconds(0.5f);
            }
#endif
#if UNITY_EDITOR_OSX
            if (!Application.HasUserAuthorization(UserAuthorization.Microphone))
                yield return Application.RequestUserAuthorization(UserAuthorization.Microphone);
            if (!Application.HasUserAuthorization(UserAuthorization.Microphone))
                Debug.LogWarning("[Silverhand] microphone denied. Allow Unity in macOS System Settings > Privacy & Security > Microphone.");
#endif
            yield break;
        }

        IEnumerator Session()
        {
            var start = new UnityWebRequest($"http://{serverHost}:{serverPort}/start", "POST")
            {
                uploadHandler = new UploadHandlerRaw(Encoding.UTF8.GetBytes("{\"transport\": \"livekit\"}")),
                downloadHandler = new DownloadHandlerBuffer(),
                timeout = 10,
            };
            start.SetRequestHeader("Content-Type", "application/json");
            yield return start.SendWebRequest();
            if (start.result != UnityWebRequest.Result.Success)
            {
                Debug.LogWarning($"[Silverhand] no session from {serverHost}:{serverPort} ({start.error}). Is `make headset` running?");
                yield break;
            }
            var session = JObject.Parse(start.downloadHandler.text);
            var url = (string)session["url"];
            var token = (string)session["token"];

            _room = new Room();
            _room.TrackSubscribed += OnTrackSubscribed;
            _room.DataReceived += OnData;
            _room.Disconnected += _ => _connected = false;
            _room.ParticipantConnected += _ => Connected?.Invoke();  // she joined after us: tell her everything
            var connect = _room.Connect(url, token, new RoomOptions());
            yield return connect;
            if (connect.IsError)
            {
                Debug.LogWarning($"[Silverhand] couldn't join her room at {url}");
                _room = null;
                yield break;
            }
            _connected = true;
            Debug.Log($"[Silverhand] joined her room at {url}");
            yield return PublishMicrophone();
            if (_room.RemoteParticipants.Count > 0)  // she was already there
                Connected?.Invoke();

            while (_connected)
                yield return null;
            Debug.Log("[Silverhand] disconnected from her room");
            Cleanup();
            Disconnected?.Invoke();
        }

        IEnumerator PublishMicrophone()
        {
#if UNITY_EDITOR
            if (Environment.GetEnvironmentVariable("SILVERHAND_EDITOR_NO_MIC") == "1")
            {
                Debug.Log("[Silverhand] automated voice test: local microphone disabled");
                yield break;
            }
#endif
            // As LiveKit's Meet sample does: starting Unity's microphone first makes Microphone.devices available on Android.
            Microphone.Start(null, true, 10, 44100);
            if (Microphone.devices.Length == 0)
            {
                Debug.LogError("[Silverhand] no microphone");
                yield break;
            }
            _micObject = new GameObject("Microphone");
            _micObject.transform.SetParent(transform);
            var processing = new AudioProcessingOptions
            {
                EchoCancellation = echoCancellation,  // her voice from the headset speakers must not reach the Mac's VAD
                NoiseSuppression = true,
                AutoGainControl = true,
            };
            _micDevice = Microphone.devices[0];
            _mic = new MicrophoneSource(_micDevice, _micObject, processing);
            var track = LocalAudioTrack.CreateAudioTrack("microphone", _mic, _room);
            var publish = _room.LocalParticipant.PublishTrack(track, new TrackPublishOptions
            {
                AudioEncoding = new AudioEncoding { MaxBitrate = 48000 },
                Source = TrackSource.SourceMicrophone,
            });
            var giveUp = Time.realtimeSinceStartup + 10f;
            while (!publish.IsDone && Time.realtimeSinceStartup < giveUp)
                yield return null;
            if (!publish.IsDone || publish.IsError)
            {
                Debug.LogError($"[Silverhand] couldn't publish the microphone ({(publish.IsDone ? "error" : "no answer in 10 s")}); reconnecting");
                _connected = false;  // Session() tears the room down and starts again
                yield break;
            }
            _mic.Start();
            Debug.Log($"[Silverhand] microphone on ({Microphone.devices[0]}; audio processing {(_mic.AudioProcessingEnabled ? "on" : "off")})");
        }

        void Update()
        {
            WatchMicrophone();
            KeepMeterAfterProbe();
        }

        /// <summary>
        /// Her voice's meter has to sit after LiveKit's AudioProbe, which writes her audio into the buffer: audio
        /// filters run in the order of the GameObject's components, so one before it reads silence. LiveKit destroys and
        /// re-adds its probe whenever Unity's audio configuration changes (an output device change or an audio reset),
        /// at the end, behind any meter already there. Each part used to add its own meter once, when her voice started,
        /// and the face reused the first: after such a restart it would hear nothing, so no loudness and no onsets to
        /// start her mouth's tracks. Her mouth didn't move at all on 2026-10-23. So there is one meter, here, and every
        /// frame it's re-added if a probe is behind it.
        /// </summary>
        void KeepMeterAfterProbe()
        {
            if (_herVoice == null)
                return;
            voice.GetComponents(_voiceParts);
            int probe = -1, meter = -1;
            for (var i = 0; i < _voiceParts.Count; i++)
            {
                if (_voiceParts[i] == null)
                    continue;
                if (_voiceParts[i] == Meter)
                    meter = i;
                else if (_voiceParts[i].GetType().Name == "AudioProbe")  // LiveKit's class is internal
                    probe = i;
            }
            if (Meter != null && meter > probe)
                return;
            if (Meter != null)
                Destroy(Meter);
            Meter = voice.gameObject.AddComponent<VoiceMeter>();
            Debug.Log($"[Silverhand] her voice meter {(meter < 0 ? "added" : "re-added after LiveKit's new audio probe (audio restarted)")}");
        }

        /// <summary>
        /// The microphone can stop for good without anything noticing: when the app resumes, LiveKit gives it 2 s to
        /// produce audio, and while the headset wakes the system keeps it muted for longer. The session then carries
        /// silence (2026-10-17: the room joined, the track published, she heard nothing). Every frame: if the
        /// microphone's write position hasn't moved for 3 s, restart it. Every frame, not every second: the capture
        /// buffer loops once a second and its position moves in blocks, so readings a second apart often matched
        /// exactly, and the first version restarted a working microphone every few seconds, chopping up what the user
        /// said.
        /// </summary>
        void WatchMicrophone()
        {
            if (_mic == null || !_connected || !ReadyForSession)
            {
                _micMovedAt = Time.unscaledTime;
                return;
            }
            var position = Microphone.IsRecording(_micDevice) ? Microphone.GetPosition(_micDevice) : -1;
            if (position >= 0 && position != _micPosition)
            {
                _micPosition = position;
                _micMovedAt = Time.unscaledTime;
                return;
            }
            if (Time.unscaledTime - _micMovedAt < 3f)
                return;
            Debug.LogWarning($"[Silverhand] microphone {(position < 0 ? "not recording" : "producing no audio")} for 3 s; restarting it");
            try
            {
                _mic.Stop();
                _mic.Start();
            }
            catch (Exception e)
            {
                Debug.LogError($"[Silverhand] couldn't restart the microphone: {e.Message}");
            }
            _micMovedAt = Time.unscaledTime;  // give the restart its 3 s
        }

        void WatchForPanic(string message, string stack, LogType type)
        {
            if (_restarting || type is not (LogType.Error or LogType.Exception) || !message.Contains("FFI panic"))
                return;
            // At most once a minute, so a panic that comes back straight away doesn't loop.
            var last = PlayerPrefs.GetString("silverhand.restart", "");
            if (DateTime.TryParse(last, null, System.Globalization.DateTimeStyles.RoundtripKind, out var at) && (DateTime.UtcNow - at).TotalSeconds < 60)
            {
                Debug.LogError("[Silverhand] LiveKit's native layer broke again within a minute of restarting; restart the app by hand");
                return;
            }
            _restarting = true;
            PlayerPrefs.SetString("silverhand.restart", DateTime.UtcNow.ToString("o"));
            PlayerPrefs.Save();
            Debug.LogError("[Silverhand] LiveKit's native layer broke (paused mid-connect?); restarting the app");
            Restart();
        }

        /// <summary>Relaunches the app's own activity in a fresh task, then ends this process.</summary>
        static void Restart()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            using var player = new AndroidJavaClass("com.unity3d.player.UnityPlayer");
            using var activity = player.GetStatic<AndroidJavaObject>("currentActivity");
            using var packages = activity.Call<AndroidJavaObject>("getPackageManager");
            using var intent = packages.Call<AndroidJavaObject>("getLaunchIntentForPackage", activity.Call<string>("getPackageName"));
            intent.Call<AndroidJavaObject>("addFlags", 0x10000000 | 0x00008000);  // FLAG_ACTIVITY_NEW_TASK | FLAG_ACTIVITY_CLEAR_TASK
            activity.Call("startActivity", intent);
            using var process = new AndroidJavaClass("android.os.Process");
            process.CallStatic("killProcess", process.CallStatic<int>("myPid"));
#endif
        }

        void OnTrackSubscribed(IRemoteTrack track, RemoteTrackPublication publication, RemoteParticipant participant)
        {
            if (track is not RemoteAudioTrack audio)
                return;
            _herVoice?.Dispose();
            _herVoice = new AudioStream(audio, voice);
            Debug.Log($"[Silverhand] her voice is playing from {voice.name}");
            KeepMeterAfterProbe();
            VoiceStreamStarted?.Invoke(voice);
        }

        void OnData(byte[] data, Participant participant, DataPacketKind kind, string topic)
        {
            object message;
            try
            {
                message = Messages.ParseServer(Encoding.UTF8.GetString(data));
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[Silverhand] unreadable message: {e.Message}");
                return;
            }
            DispatchServer(message);
        }

        void DispatchServer(object message)
        {
            if (message is ActionSequence sequence)
            {
                _sequences.Submit(sequence);
                return;
            }
            if (message is SpeakingState { State: SpeakingStateState.Interrupted }) _sequences.Cancel();
            if (message is Intent && _sequences.Running) return;
            if (message != null)
                MessageReceived?.Invoke(message);
        }

        void Cleanup()
        {
            _sequences?.Cancel("connection closed");
            _herVoice?.Dispose();
            _herVoice = null;
            _mic?.Dispose();
            _mic = null;
            if (_micObject != null)
                Destroy(_micObject);
            if (_room is { IsConnected: true })
                _room.Disconnect();  // given up on (the microphone never published): leave, so the Mac ends that session
            _room = null;
        }

        void OnDestroy()
        {
            _room?.Disconnect();
            Cleanup();
        }
    }
}
