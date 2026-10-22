using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Silverhand.Body;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Silverhand.Editor
{
    /// <summary>
    /// The generated-gesture experiment's Unity half (`make gesture-spike`, PLAN.md M8b, scripts/gesture_spike.py):
    /// 1. imports StreamTalk's motion of her replies (SMPL-X, made FBX by scripts/blender/smplx_clips.py, in
    ///    client-unity/Imports/Mocap/StreamTalk/FBX) as in-place Humanoid clips, mapped by BodyAnimation.SmplxBones;
    /// 2. renders each reply as frames of her twice, side by side and front on: on the left the generated motion, on
    ///    the right what she does now while talking (BEAT talk clips, each started 0-2 s in and crossfaded over 1 s
    ///    to the next before it ends, as HumanoidBody.Stance plays them). Neither has her face or gaze, so only the
    ///    body differs. Frames go to client-unity/Imports/Checks/spike/&lt;reply&gt;/; scripts/gesture_spike.py --video
    ///    puts them together with her voice.
    /// Spike clips live in Assets/Silverhand/Animations/Spike (git-ignored): the experiment isn't part of her build.
    /// </summary>
    public static class GestureSpike
    {
        const string ClipDir = "Assets/Silverhand/Animations/Spike/StreamTalk";
        const int Width = 1280, Height = 720, Fps = 30;
        const float StanceFade = 1f;  // HumanoidBody's crossfade between conversation clips

        public static void ImportAndRender()
        {
            Import();
            Render();
        }

        public static void Import()
        {
            var source = Path.GetFullPath(Path.Combine("Imports", "Mocap", "StreamTalk", "FBX"));
            var files = Directory.Exists(source) ? Directory.GetFiles(source, "*.fbx") : Array.Empty<string>();
            if (files.Length == 0)
                throw new InvalidOperationException($"no generated motion at {source}: run scripts/blender/smplx_clips.py first");
            Directory.CreateDirectory(ClipDir);
            foreach (var file in files)
                File.Copy(file, $"{ClipDir}/{Path.GetFileName(file)}", true);
            AssetDatabase.Refresh();
            Avatar avatar = null;  // the first clip's skeleton; they all share it
            foreach (var path in files.Select(Path.GetFileName).OrderBy(n => n).Select(n => $"{ClipDir}/{n}"))
            {
                var importer = (ModelImporter)AssetImporter.GetAtPath(path);
                importer.animationType = ModelImporterAnimationType.Human;
                importer.avatarSetup = avatar == null ? ModelImporterAvatarSetup.CreateFromThisModel : ModelImporterAvatarSetup.CopyFromOther;
                importer.sourceAvatar = avatar;
                if (avatar == null)
                    importer.humanDescription = BodyAnimation.SmplxBones(importer.humanDescription);
                var take = importer.defaultClipAnimations.First();
                take.name = Path.GetFileNameWithoutExtension(path);
                // In place, like her BEAT clips: the sway stays in the pose.
                take.lockRootRotation = take.keepOriginalOrientation = true;
                take.lockRootPositionXZ = take.keepOriginalPositionXZ = true;
                take.lockRootHeightY = take.heightFromFeet = true;
                importer.clipAnimations = new[] { take };
                importer.SaveAndReimport();
                if (avatar != null)
                    continue;
                avatar = AssetDatabase.LoadAllAssetsAtPath(path).OfType<Avatar>().First();
                Debug.Log($"[Silverhand] SMPL-X skeleton: humanoid {(avatar.isHuman && avatar.isValid ? "valid" : "INVALID")}, " +
                          $"{importer.humanDescription.human.Length} bones mapped");
            }
            Debug.Log($"[Silverhand] imported {files.Length} generated clips into {ClipDir}");
        }

        [MenuItem("Silverhand/Render Gesture Spike")]
        public static void Render()
        {
            ShaderUtil.allowAsyncCompilation = false;
            EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
            var generated = UnityEngine.Object.FindFirstObjectByType<HumanoidBody>()?.gameObject
                            ?? throw new InvalidOperationException("no humanoid her in the scene: make quest-scene first");
            var current = UnityEngine.Object.Instantiate(generated);
            generated.transform.SetPositionAndRotation(new Vector3(-0.5f, 0f, 0f), Quaternion.identity);
            current.transform.SetPositionAndRotation(new Vector3(0.5f, 0f, 0f), Quaternion.identity);
            var talk = Directory.GetFiles(BodyAnimation.MocapDir, "talk_*.fbx").OrderBy(f => f)
                .Select(f => AssetDatabase.LoadAllAssetsAtPath(f).OfType<AnimationClip>().First(c => !c.name.StartsWith("__preview__")))
                .ToList();
            if (talk.Count == 0)
                throw new InvalidOperationException($"no talk clips in {BodyAnimation.MocapDir}: make quest-animations first");

            var camera = new GameObject("Spike Camera").AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.42f, 0.4f, 0.38f);
            camera.fieldOfView = 2f * Mathf.Atan(0.7f / 3f) * Mathf.Rad2Deg;  // 1.4 m tall at 3 m: mid-thigh up
            camera.transform.position = new Vector3(0f, 1.1f, 3f);
            camera.transform.LookAt(new Vector3(0f, 1.1f, 0f));
            var target = new RenderTexture(Width, Height, 24) { antiAliasing = 4 };
            camera.targetTexture = target;
            var frame = new Texture2D(Width, Height, TextureFormat.RGB24, false);
            var bodies = new[] { new Baked(generated), new Baked(current) };

            foreach (var clip in AssetDatabase.FindAssets("t:AnimationClip", new[] { ClipDir })
                         .Select(AssetDatabase.GUIDToAssetPath).Distinct().OrderBy(p => p)
                         .Select(p => AssetDatabase.LoadAllAssetsAtPath(p).OfType<AnimationClip>().First(c => !c.name.StartsWith("__preview__"))))
            {
                var outDir = Path.GetFullPath(Path.Combine("Imports", "Checks", "spike", clip.name));
                if (Directory.Exists(outDir))
                    Directory.Delete(outDir, true);
                Directory.CreateDirectory(outDir);
                var stance = new Stance(current, talk, new System.Random(clip.name.GetHashCode() & 0x7fffffff));
                var frames = Mathf.RoundToInt(clip.length * Fps);
                for (var i = 0; i < frames; i++)
                {
                    clip.SampleAnimation(generated, i / (float)Fps);
                    stance.Pose(1f / Fps);
                    foreach (var body in bodies)
                        body.Bake();
                    camera.Render();
                    RenderTexture.active = target;
                    frame.ReadPixels(new Rect(0, 0, Width, Height), 0, 0);
                    RenderTexture.active = null;
                    File.WriteAllBytes(Path.Combine(outDir, $"{i:00000}.png"), frame.EncodeToPNG());
                }
                Debug.Log($"[Silverhand] gesture spike {clip.name}: {frames} frames ({clip.length:F1} s) -> {outDir}");
            }
        }

        /// <summary>Her skinned meshes as plain meshes, re-baked each frame: bones posed in edit mode aren't re-skinned
        /// in a render (PoseCheck does the same).</summary>
        internal class Baked
        {
            readonly List<(SkinnedMeshRenderer skin, Mesh mesh)> _parts = new();

            public Baked(GameObject her)
            {
                foreach (var skin in her.GetComponentsInChildren<SkinnedMeshRenderer>())
                {
                    var mesh = new Mesh();
                    var still = new GameObject($"{skin.name} (baked)");
                    still.transform.SetParent(skin.transform, false);
                    still.AddComponent<MeshFilter>().sharedMesh = mesh;
                    still.AddComponent<MeshRenderer>().sharedMaterials = skin.sharedMaterials;
                    skin.enabled = false;
                    _parts.Add((skin, mesh));
                }
            }

            /// <summary>For every vertex (in WorldVertices' order), the name of the bone that weighs most on it.</summary>
            public IEnumerable<string> MainBones()
            {
                foreach (var (skin, _) in _parts)
                {
                    var weights = skin.sharedMesh.boneWeights;
                    foreach (var w in weights)
                        yield return skin.bones[w.boneIndex0] is { } bone ? bone.name : "";
                }
            }

            /// <summary>Every baked vertex, in world space, part by part (after Bake).</summary>
            public IEnumerable<Vector3> WorldVertices()
            {
                foreach (var (skin, mesh) in _parts)
                {
                    var toWorld = skin.transform.localToWorldMatrix;
                    foreach (var v in mesh.vertices)
                        yield return toWorld.MultiplyPoint3x4(v);
                }
            }

            public void Bake()
            {
                foreach (var (skin, mesh) in _parts)
                {
                    skin.BakeMesh(mesh, true);
                    mesh.RecalculateBounds();
                }
            }
        }

        /// <summary>Her talking body as HumanoidBody.Stance plays it: a random talk clip from 0-2 s in, and another
        /// crossfaded in over StanceFade before it ends. Crossfades blend the two clips' humanoid muscles.</summary>
        class Stance
        {
            readonly GameObject _her;
            readonly List<AnimationClip> _clips;
            readonly System.Random _rng;
            readonly HumanPoseHandler _handler;
            AnimationClip _clip, _next;
            float _time, _nextTime, _fade = -1f;
            HumanPose _a, _b;

            public Stance(GameObject her, List<AnimationClip> clips, System.Random rng)
            {
                _her = her;
                _clips = clips;
                _rng = rng;
                _handler = new HumanPoseHandler(her.GetComponent<Animator>().avatar, her.transform);
                _clip = Pick(null);
                _time = (float)_rng.NextDouble() * 2f;
            }

            AnimationClip Pick(AnimationClip not)
            {
                var clip = _clips[_rng.Next(_clips.Count)];
                return clip == not && _clips.Count > 1 ? _clips[(_clips.IndexOf(clip) + 1) % _clips.Count] : clip;
            }

            public void Pose(float dt)
            {
                if (_fade < 0f && _clip.length - _time < StanceFade + 0.2f)
                {
                    _next = Pick(_clip);
                    _nextTime = (float)_rng.NextDouble() * 2f;
                    _fade = 0f;
                }
                _clip.SampleAnimation(_her, Mathf.Min(_time, _clip.length));
                if (_fade >= 0f)
                {
                    _handler.GetHumanPose(ref _a);
                    _next.SampleAnimation(_her, _nextTime);
                    _handler.GetHumanPose(ref _b);
                    var w = Mathf.Clamp01(_fade / StanceFade);
                    for (var m = 0; m < _a.muscles.Length; m++)
                        _a.muscles[m] = Mathf.Lerp(_a.muscles[m], _b.muscles[m], w);
                    _a.bodyPosition = Vector3.Lerp(_a.bodyPosition, _b.bodyPosition, w);
                    _a.bodyRotation = Quaternion.Slerp(_a.bodyRotation, _b.bodyRotation, w);
                    _handler.SetHumanPose(ref _a);
                    _nextTime += dt;
                    _fade += dt;
                    if (_fade >= StanceFade)
                    {
                        (_clip, _time, _fade) = (_next, _nextTime, -1f);
                        return;
                    }
                }
                _time += dt;
            }
        }
    }
}
