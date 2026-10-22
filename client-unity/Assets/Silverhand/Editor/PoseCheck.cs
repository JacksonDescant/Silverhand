using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using Silverhand.Body;
using Silverhand.Protocol;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Silverhand.Editor
{
    /// <summary>
    /// Renders her in a few frames of some clips, front and side, into one contact sheet (`make quest-poses`), so
    /// clips can be checked without the headset: arms through the body, feet below the floor, a clip that turns her
    /// round. Clips come from SILVERHAND_POSE_CLIPS (comma-separated names, default calm_00,talk_00,idle_breathing),
    /// each at a quarter of the way through by default or at given seconds (talk_03@1.5/4/6.2/9); the sheet goes to
    /// client-unity/Imports/Checks/poses.png. Needs graphics, so it runs without -nographics.
    /// </summary>
    public static class PoseCheck
    {
        // Faces(): one physical window round her head, 30 x 36 cm, rendered at the headset's pixel density for each
        // distance and shown at one tile size, so the sheet shows what the Quest actually resolves.
        const float WindowWidth = 0.30f, WindowHeight = 0.36f;
        const int TileWidth = 360, TileHeight = 432;

        const int Width = 240, Height = 400;
        static readonly float[] Times = { 0f, 0.25f, 0.5f, 0.75f };

        [MenuItem("Silverhand/Render Pose Check")]
        public static void Render()
        {
            var rows = (Environment.GetEnvironmentVariable("SILVERHAND_POSE_CLIPS") ?? "calm_00,talk_00,idle_breathing").Split(',')
                .Select(r => r.Split('@')).ToList();
            var names = rows.Select(r => r[0]).ToArray();
            var clips = AssetDatabase.FindAssets("t:AnimationClip", new[] { BodyAnimation.ClipDir, BodyAnimation.MocapDir })
                .Select(AssetDatabase.GUIDToAssetPath).Distinct().SelectMany(AssetDatabase.LoadAllAssetsAtPath).OfType<AnimationClip>()
                .Where(c => !c.name.StartsWith("__preview__")).GroupBy(c => c.name).ToDictionary(g => g.Key, g => g.First());

            ShaderUtil.allowAsyncCompilation = false;  // or the first renders come out with shaders still compiling
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene);
            var her = (GameObject)UnityEngine.Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(HerAvatar.Model));
            var animator = her.GetComponent<Animator>() ?? her.AddComponent<Animator>();
            animator.avatar = AssetDatabase.LoadAllAssetsAtPath(HerAvatar.Model).OfType<Avatar>().First();
            var light = new GameObject("Key").AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.3f;
            light.transform.rotation = Quaternion.Euler(35f, 150f, 0f);
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(0.45f, 0.45f, 0.48f);
            var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
            floor.GetComponent<Renderer>().sharedMaterial = new Material(Shader.Find("Universal Render Pipeline/Lit")) { color = new Color(0.55f, 0.55f, 0.55f) };

            var camera = new GameObject("Camera").AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.78f, 0.8f, 0.83f);
            camera.fieldOfView = 26f;
            var target = new RenderTexture(Width, Height, 24);
            camera.targetTexture = target;
            var found = rows.Where(r => clips.ContainsKey(r[0])).ToList();
            var sheet = new Texture2D(Width * Times.Length * 2, Height * found.Count, TextureFormat.RGB24, false);
            var tile = new Texture2D(Width, Height, TextureFormat.RGB24, false);

            for (var row = 0; row < found.Count; row++)
            {
                var clip = clips[found[row][0]];
                var times = found[row].Length > 1
                    ? found[row][1].Split('/').Select(t => float.Parse(t, System.Globalization.CultureInfo.InvariantCulture)).ToArray()
                    : Times.Select(t => t * clip.length).ToArray();
                for (var i = 0; i < Math.Min(times.Length, Times.Length); i++)
                {
                    clip.SampleAnimation(her, times[i]);
                    foreach (var (view, column) in new[] { (Vector3.forward, i * 2), (Vector3.right, i * 2 + 1) })
                    {
                        camera.transform.position = new Vector3(0f, 0.95f, 0f) + view * 4.6f;
                        camera.transform.LookAt(new Vector3(0f, 0.9f, 0f));
                        camera.Render();
                        RenderTexture.active = target;
                        tile.ReadPixels(new Rect(0, 0, Width, Height), 0, 0);
                        sheet.SetPixels(column * Width, (found.Count - 1 - row) * Height, Width, Height, tile.GetPixels());
                    }
                }
            }
            RenderTexture.active = null;
            var outDir = Path.GetFullPath(Path.Combine("Imports", "Checks"));
            Directory.CreateDirectory(outDir);
            var path = Path.Combine(outDir, "poses.png");
            File.WriteAllBytes(path, sheet.EncodeToPNG());
            Debug.Log($"[Silverhand] pose check: {string.Join(", ", found.Select(r => string.Join("@", r)))}, front and side -> {path}" +
                      (found.Count < names.Length ? $"; not found: {string.Join(", ", names.Except(found.Select(r => r[0])))}" : ""));
        }

        /// <summary>
        /// Her face as the headset shows it (`make quest-faces`, docs/avatar-fidelity.md), in the built scene with its
        /// lighting: columns at 2 m, 1 m, 1 m from three-quarters and 0.5 m, each rendered at the Quest's pixels per
        /// degree (SILVERHAND_PPD, default 20) with 4x MSAA like the headset; rows neutral (lit from behind the
        /// viewer, then from behind her), warm, talking and blinking. Writes client-unity/Imports/Checks/faces.png.
        /// </summary>
        [MenuItem("Silverhand/Render Face Check")]
        public static void Faces()
        {
            var ppd = float.TryParse(Environment.GetEnvironmentVariable("SILVERHAND_PPD"), System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var p) ? p : 20f;
            ShaderUtil.allowAsyncCompilation = false;  // or the first renders come out with shaders still compiling
            EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
            var her = UnityEngine.Object.FindFirstObjectByType<HumanoidBody>()?.gameObject
                      ?? throw new InvalidOperationException("no humanoid her in the scene: make quest-scene first");
            her.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            her.transform.localScale = Vector3.one;  // BakeMesh ignores her root's scale; the window is framed on her face anyway
            var animator = her.GetComponent<Animator>();
            var stand = AssetDatabase.LoadAllAssetsAtPath($"{BodyAnimation.MocapDir}/calm_00.fbx").OfType<AnimationClip>()
                .FirstOrDefault(c => !c.name.StartsWith("__preview__"));
            if (stand != null)
                stand.SampleAnimation(her, 0f);
            var face = her.GetComponentsInChildren<SkinnedMeshRenderer>().First(r => r.sharedMesh.blendShapeCount > 0);
            var light = UnityEngine.Object.FindObjectsByType<Light>(FindObjectsSortMode.None).First(l => l.type == LightType.Directional);
            var sceneLight = light.transform.rotation;
            var eyes = (animator.GetBoneTransform(HumanBodyBones.LeftEye).position + animator.GetBoneTransform(HumanBodyBones.RightEye).position) / 2f;
            var centre = eyes + Vector3.down * 0.04f;  // the window's centre: a little below her eyes

            var rows = new (string name, Dictionary<string, float> shapes, bool behindHer)[]
            {
                ("neutral", new(), false),
                ("neutral, lit from behind her", new(), true),
                ("warm", FaceDriver.Emotions["warm"], false),
                ("talking", new() { ["jawOpen"] = 0.3f, ["mouthFunnel"] = 0.08f, ["mouthLowerDownLeft"] = 0.12f, ["mouthLowerDownRight"] = 0.12f }, false),
                ("blink", new() { ["eyeBlinkLeft"] = 1f, ["eyeBlinkRight"] = 1f }, false),
            };
            // Her recorded face (FaceDriver, from BEAT) at a few moments of one talking clip, as she shows it (x0.9).
            var recorded = AssetDatabase.LoadAssetAtPath<TextAsset>(BodyAnimation.FaceMocap);
            if (recorded != null)
                rows = rows.Concat(new[] { 2.5f, 6f, 9.5f }.Select(at => ($"recorded, talk_03 at {at} s",
                    FaceDriver.RecordedFace(recorded, "talk_03", at).ToDictionary(kv => kv.Key, kv => kv.Value * 0.9f), false))).ToArray();
            var columns = new (string name, float distance, float yaw)[] { ("2 m", 2f, 0f), ("1 m", 1f, 0f), ("1 m, 3/4", 1f, 35f), ("0.5 m", 0.5f, 0f) };

            var camera = new GameObject("Face Camera").AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.42f, 0.4f, 0.38f);
            camera.nearClipPlane = 0.05f;
            var sheet = new Texture2D(TileWidth * columns.Length, TileHeight * rows.Length, TextureFormat.RGB24, false);
            var sizes = new List<string>();
            var mesh = face.sharedMesh;
            string Shape(string name)
            {
                var index = mesh.GetBlendShapeIndex(name);
                if (index < 0)
                    return $"{name} missing";
                var deltas = new Vector3[mesh.vertexCount];
                mesh.GetBlendShapeFrameVertices(index, mesh.GetBlendShapeFrameCount(index) - 1, deltas, null, null);
                return $"{name} frame weight {mesh.GetBlendShapeFrameWeight(index, mesh.GetBlendShapeFrameCount(index) - 1)}, " +
                       $"largest move {deltas.Max(d => d.magnitude) * 1000f:F1} mm";
            }
            Debug.Log($"[Silverhand] face check: {mesh.blendShapeCount} shapes on {face.name}; {Shape("eyeBlinkLeft")}; {Shape("jawOpen")}; " +
                      $"{Shape("mouthSmileLeft")}");
            // Edit-mode renders don't re-skin her for blendshape changes, so each expression is baked into a plain mesh
            // (with her pose) and that is what the camera sees.
            var baked = new Mesh();
            var still = new GameObject("Her (baked)");
            still.transform.SetPositionAndRotation(face.transform.position, face.transform.rotation);
            still.AddComponent<MeshFilter>().sharedMesh = baked;
            still.AddComponent<MeshRenderer>().sharedMaterials = face.sharedMaterials;
            face.enabled = false;
            for (var r = 0; r < rows.Length; r++)
            {
                var row = rows[r];
                for (var i = 0; i < face.sharedMesh.blendShapeCount; i++)
                    face.SetBlendShapeWeight(i, row.shapes.TryGetValue(face.sharedMesh.GetBlendShapeName(i), out var w) ? w * 100f : 0f);
                face.BakeMesh(baked, true);
                baked.RecalculateBounds();  // or the still keeps the empty mesh's bounds and is culled
                // The scene's key light travels toward +Z: onto her back while she faces +Z. "Lit from behind the
                // viewer" turns it round to light her face.
                light.transform.rotation = row.behindHer ? sceneLight : Quaternion.Euler(0f, 180f, 0f) * sceneLight;
                for (var c = 0; c < columns.Length; c++)
                {
                    var column = columns[c];
                    var fov = 2f * Mathf.Atan(WindowHeight / 2f / column.distance) * Mathf.Rad2Deg;
                    var height = Mathf.Max(8, Mathf.RoundToInt(ppd * fov));
                    var width = Mathf.Max(8, Mathf.RoundToInt(height * WindowWidth / WindowHeight));
                    if (r == 0)
                        sizes.Add($"{column.name} {width}x{height}");
                    var direction = Quaternion.Euler(0f, column.yaw, 0f) * Vector3.forward;
                    camera.transform.position = centre + direction * column.distance;
                    camera.transform.LookAt(centre);
                    camera.fieldOfView = fov;
                    var target = new RenderTexture(width, height, 24) { antiAliasing = 4 };
                    camera.targetTexture = target;
                    camera.Render();
                    camera.Render();  // the first render of a material can miss its textures
                    var shot = new Texture2D(width, height, TextureFormat.RGB24, false);
                    RenderTexture.active = target;
                    shot.ReadPixels(new Rect(0, 0, width, height), 0, 0);
                    RenderTexture.active = null;
                    camera.targetTexture = null;
                    target.Release();
                    // Shown at tile size: blocky where the headset has fewer pixels than the tile, as it is.
                    var tile = Resize(shot, TileWidth, TileHeight, width < TileWidth);
                    sheet.SetPixels(c * TileWidth, (rows.Length - 1 - r) * TileHeight, TileWidth, TileHeight, tile.GetPixels());
                }
            }
            light.transform.rotation = sceneLight;
            var outDir = Path.GetFullPath(Path.Combine("Imports", "Checks"));
            Directory.CreateDirectory(outDir);
            var path = Path.Combine(outDir, "faces.png");
            File.WriteAllBytes(path, sheet.EncodeToPNG());
            Debug.Log($"[Silverhand] face check at {ppd} px/degree (rendered {string.Join(", ", sizes)}): rows {string.Join(" | ", rows.Select(x => x.name))} -> {path}");
        }

        /// <summary>
        /// Her bone-level gestures (BoneGestures, protocol/motions.yaml) at their strokes, front and side, over her calm
        /// standing pose (`make quest-gestures`): neutral, then each one at the moment it lands on her word, plus a head
        /// shake's other way and a sigh letting go. Writes client-unity/Imports/Checks/gestures.png.
        /// </summary>
        [MenuItem("Silverhand/Render Gesture Check")]
        public static void Gestures()
        {
            ShaderUtil.allowAsyncCompilation = false;
            EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
            var her = UnityEngine.Object.FindFirstObjectByType<HumanoidBody>()?.gameObject
                      ?? throw new InvalidOperationException("no humanoid her in the scene: make quest-scene first");
            her.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            her.transform.localScale = Vector3.one;
            var animator = her.GetComponent<Animator>();
            var gestures = her.GetComponent<BoneGestures>() ?? her.AddComponent<BoneGestures>();
            var stand = AssetDatabase.LoadAllAssetsAtPath($"{BodyAnimation.MocapDir}/calm_00.fbx").OfType<AnimationClip>()
                .First(c => !c.name.StartsWith("__preview__"));
            var rows = new List<(string label, string gesture, float t)> { ("neutral", null, 0f) };
            foreach (var motion in Motions.All.Values.Where(m => m.Source == MotionSource.Bone))
            {
                var stroke = BoneGestures.StrokeAt(motion.Name);
                rows.Add((motion.Name.Replace('_', ' '), motion.Name, stroke));
                if (motion.Name == "shake_head")
                    rows.Add(("shake, the other way", motion.Name, stroke + 0.25f));
                if (motion.Name == "sigh")
                    rows.Add(("sigh, out", motion.Name, 0.65f));
            }
            stand.SampleAnimation(her, 0f);
            var head = animator.GetBoneTransform(HumanBodyBones.Head).position;
            var centre = head + Vector3.down * 0.12f;
            // Bones moved by hand aren't re-skinned in an edit-mode render, so each pose is baked into a plain mesh.
            var skin = her.GetComponentsInChildren<SkinnedMeshRenderer>().First(m => m.sharedMesh.blendShapeCount > 0);
            var baked = new Mesh();
            var still = new GameObject("Her (baked)");
            still.transform.SetPositionAndRotation(skin.transform.position, skin.transform.rotation);
            still.AddComponent<MeshFilter>().sharedMesh = baked;
            still.AddComponent<MeshRenderer>().sharedMaterials = skin.sharedMaterials;
            skin.enabled = false;
            var camera = new GameObject("Gesture Camera").AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.42f, 0.4f, 0.38f);
            camera.fieldOfView = 2f * Mathf.Atan(0.75f / 2f / 1.8f) * Mathf.Rad2Deg;  // a 75 cm tall window at 1.8 m
            var target = new RenderTexture(TileWidth, TileHeight, 24) { antiAliasing = 4 };
            camera.targetTexture = target;
            var views = new[] { Vector3.forward, Vector3.right };
            var sheet = new Texture2D(TileWidth * views.Length * 2, TileHeight * ((rows.Count + 1) / 2), TextureFormat.RGB24, false);
            var shot = new Texture2D(TileWidth, TileHeight, TextureFormat.RGB24, false);
            for (var r = 0; r < rows.Count; r++)
            {
                stand.SampleAnimation(her, 0f);
                var headBone = animator.GetBoneTransform(HumanBodyBones.Head);
                var shoulder = animator.GetBoneTransform(HumanBodyBones.LeftUpperArm);
                var before = (headBone.rotation, shoulder.position);
                if (rows[r].gesture != null)
                    gestures.PoseAt(rows[r].gesture, rows[r].t);
                Debug.Log($"[Silverhand] gesture check {rows[r].label}: head turned {Quaternion.Angle(before.Item1, headBone.rotation):F1} deg, " +
                          $"shoulder rose {(shoulder.position.y - before.Item2.y) * 100f:F1} cm");
                skin.BakeMesh(baked, true);
                baked.RecalculateBounds();
                for (var v = 0; v < views.Length; v++)
                {
                    camera.transform.position = centre + views[v] * 1.8f;
                    camera.transform.LookAt(centre);
                    camera.Render();
                    camera.Render();
                    RenderTexture.active = target;
                    shot.ReadPixels(new Rect(0, 0, TileWidth, TileHeight), 0, 0);
                    RenderTexture.active = null;
                    var column = (r % 2) * views.Length + v;
                    sheet.SetPixels(column * TileWidth, (sheet.height / TileHeight - 1 - r / 2) * TileHeight, TileWidth, TileHeight, shot.GetPixels());
                }
            }
            var path = Path.Combine(Path.GetFullPath(Path.Combine("Imports", "Checks")), "gestures.png");
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.WriteAllBytes(path, sheet.EncodeToPNG());
            Debug.Log($"[Silverhand] gesture check: {string.Join(" | ", rows.Select(x => x.label))} (two per row, front and side) -> {path}");
        }

        static Texture2D Resize(Texture2D source, int width, int height, bool blocky)
        {
            var pixels = new Color[width * height];
            for (var y = 0; y < height; y++)
                for (var x = 0; x < width; x++)
                {
                    float u = (x + 0.5f) / width, v = (y + 0.5f) / height;
                    pixels[y * width + x] = blocky
                        ? source.GetPixel(Mathf.Min((int)(u * source.width), source.width - 1), Mathf.Min((int)(v * source.height), source.height - 1))
                        : source.GetPixelBilinear(u, v);
                }
            var result = new Texture2D(width, height, TextureFormat.RGB24, false);
            result.SetPixels(pixels);
            return result;
        }
    }
}
