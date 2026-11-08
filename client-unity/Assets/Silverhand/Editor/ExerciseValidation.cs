using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Silverhand.Body;
using Silverhand.Protocol;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Silverhand.Editor
{
    /// <summary>Automated native IK pose diagnostics on a flat stage; not scanned-room collision validation.</summary>
    [InitializeOnLoad]
    public static class ExerciseValidation
    {
        const string Key = "Silverhand.ExerciseValidation";
        static Animator _anim;
        static ExerciseMotor _motor;
        static Camera _camera;
        static GameObject _her;
        static string[] _names;
        static int _index, _row;
        static float _started, _next, _neutralHip, _minHip, _maxFeet, _maxSpread, _maxLeft, _maxRight, _maxForward, _maxError;
        static bool _captured, _settling;
        static string _failure;
        static Texture2D _sheet;
        static readonly List<object> Results = new();
        static string Dir => Environment.GetEnvironmentVariable("SILVERHAND_EXERCISE_REPORT_DIR") ?? Path.GetFullPath("../data/exercise-validation");
        static ExerciseValidation() => EditorApplication.update += Tick;

        public static void Run()
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene);
            SessionState.SetBool(Key, true);
            SessionState.SetFloat(Key + ".timeout", (float)EditorApplication.timeSinceStartup + 180);
            EditorApplication.EnterPlaymode();
        }
        static void Setup()
        {
            Directory.CreateDirectory(Dir);
            _names = Motions.All.Values.Where(m => m.Source == MotionSource.Exercise).Select(m => m.Name).ToArray();
            _her = UnityEngine.Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(HerAvatar.Model));
            _her.transform.position = Vector3.zero;
            _anim = _her.GetComponent<Animator>() ?? _her.AddComponent<Animator>();
            _anim.avatar = AssetDatabase.LoadAllAssetsAtPath(HerAvatar.Model).OfType<Avatar>().First();
            _anim.runtimeAnimatorController = AssetDatabase.LoadAssetAtPath<RuntimeAnimatorController>(BodyAnimation.ControllerPath);
            _anim.cullingMode = AnimatorCullingMode.AlwaysAnimate; _anim.applyRootMotion = false;
            _motor = _her.AddComponent<ExerciseMotor>();
            var light = new GameObject("Key").AddComponent<Light>(); light.type = LightType.Directional; light.intensity = 1.3f;
            light.transform.rotation = Quaternion.Euler(30, -30, 0);
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(.55f,.55f,.55f);
            var ground = GameObject.CreatePrimitive(PrimitiveType.Cube); ground.transform.position = new Vector3(0,-.025f,0); ground.transform.localScale = new Vector3(10,.05f,10);
            ground.GetComponent<Renderer>().sharedMaterial = new Material(Shader.Find("Universal Render Pipeline/Lit")) { color = new Color(.35f,.38f,.4f) };
            _camera = new GameObject("ProbeCamera").AddComponent<Camera>(); _camera.clearFlags = CameraClearFlags.SolidColor;
            _camera.backgroundColor = new Color(.72f,.76f,.8f); _camera.fieldOfView = 35; _camera.nearClipPlane = .05f;
            _camera.targetTexture = new RenderTexture(400,400,24);
            _sheet = new Texture2D(800,400*_names.Length,TextureFormat.RGB24,false);
            Time.timeScale = 3;
            _index = -1; _next = Time.time + 1; Results.Clear();
            Debug.Log("[Silverhand exercise probe] flat-stage pose-only validation; scanned clearance bypassed explicitly");
        }
        static void Tick()
        {
            if (!SessionState.GetBool(Key,false)) return;
            if (EditorApplication.timeSinceStartup > SessionState.GetFloat(Key+".timeout",0)) { Finish("native pose probe timed out"); return; }
            if (!EditorApplication.isPlaying || EditorApplication.isCompiling || EditorApplication.isUpdating) return;
            try
            {
                if (_motor == null) { Setup(); return; }
                if (Time.time < _next) return;
                if (_index < 0 || _settling)
                {
                    if (_settling) SaveResult();
                    _settling = false;
                    _index++;
                    if (_index >= _names.Length) { Finish(null); return; }
                    _neutralHip = Bone(HumanBodyBones.Hips).position.y;
                    _minHip = _neutralHip; _maxFeet = _maxSpread = _maxLeft = _maxRight = _maxForward = _maxError = 0;
                    _captured = false; _failure = null;
                    _motor.BeginPoseProbe(_names[_index],0);
                    _started = Time.time;
                    return;
                }
                var lf = Bone(HumanBodyBones.LeftFoot); var rf = Bone(HumanBodyBones.RightFoot);
                _minHip = Mathf.Min(_minHip,Bone(HumanBodyBones.Hips).position.y);
                _maxFeet = Mathf.Max(_maxFeet,Mathf.Min(lf.position.y-_anim.leftFeetBottomHeight,rf.position.y-_anim.rightFeetBottomHeight));
                _maxSpread = Mathf.Max(_maxSpread,Vector3.Distance(lf.position,rf.position));
                _maxLeft = Mathf.Max(_maxLeft,Bone(HumanBodyBones.LeftHand).position.y);
                _maxRight = Mathf.Max(_maxRight,Bone(HumanBodyBones.RightHand).position.y);
                _maxForward = Mathf.Max(_maxForward,_her.transform.InverseTransformPoint(Bone(HumanBodyBones.LeftHand).position).z);
                _maxError = Mathf.Max(_maxError,_motor.FootError);
                _failure ??= _motor.Failure;
                if (!_captured && Time.time-_started >= Motions.All[_names[_index]].Length*.45f)
                { Capture(); _captured = true; }
                if (!_motor.Running) { _settling = true; _next = Time.time+.5f; }
            }
            catch (Exception e) { Finish(e.ToString()); }
        }
        static Transform Bone(HumanBodyBones b) => _anim.GetBoneTransform(b);
        static void SaveResult()
        {
            var name = _names[_index];
            var recovered = Mathf.Abs(Bone(HumanBodyBones.Hips).position.y-_neutralHip) < .06f;
            var good = recovered && _failure == null;
            if (name == "squat") good &= _neutralHip-_minHip > .15f;
            if (name == "split") good &= _maxSpread > 1.1f && _neutralHip-_minHip > .4f;
            if (name == "hop") good &= _maxFeet > .06f;
            if (name is "arms_overhead" or "stretch_overhead") good &= Mathf.Min(_maxLeft,_maxRight) > 1.65f;
            if (name == "raise_left_arm") good &= _maxLeft > 1.65f;
            if (name == "raise_right_arm") good &= _maxRight > 1.65f;
            if (name == "arms_forward") good &= _maxForward > .35f;
            Results.Add(new { name, passed = good, recovered, failure = _failure, hipDrop = _neutralHip-_minHip,
                feetLift = _maxFeet, feetSpread = _maxSpread, leftHandMax = _maxLeft, rightHandMax = _maxRight,
                handForward = _maxForward, maxFootTargetError = _maxError });
            Debug.Log($"[Silverhand exercise probe] {name}: passed={good}, failure={_failure}, hip drop={_neutralHip-_minHip:F3}, feet lift={_maxFeet:F3}");
        }
        static void Capture()
        {
            var tile = new Texture2D(400,400,TextureFormat.RGB24,false);
            var old = RenderTexture.active;
            for (var side = 0; side < 2; side++)
            {
                _camera.transform.position = side == 0 ? new Vector3(0,1.1f,4) : new Vector3(4,1.1f,0);
                _camera.transform.LookAt(new Vector3(0,.95f,0));
                _camera.Render(); RenderTexture.active = _camera.targetTexture;
                tile.ReadPixels(new Rect(0,0,400,400),0,0); tile.Apply();
                _sheet.SetPixels(side*400,(_names.Length-1-_index)*400,400,400,tile.GetPixels());
            }
            RenderTexture.active = old; UnityEngine.Object.Destroy(tile);
        }
        static void Finish(string error)
        {
            SessionState.SetBool(Key,false);
            Directory.CreateDirectory(Dir);
            File.WriteAllText(Path.Combine(Dir,"poses.json"),JsonConvert.SerializeObject(new { error, conditions="Flat-stage native IK, 3x time scale, no room-clearance bypass in normal runtime", results=Results },Formatting.Indented));
            if (_sheet != null) { _sheet.Apply(); File.WriteAllBytes(Path.Combine(Dir,"poses.png"),_sheet.EncodeToPNG()); }
            Debug.Log($"[Silverhand exercise probe] finished: {error ?? "results saved"}");
            EditorApplication.Exit(error == null ? 0 : 1);
        }
    }
}
