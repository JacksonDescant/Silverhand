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
        /// How much her arms are up and moving in each conversation clip (`make quest-arms`): for every calm_* and
        /// talk_* clip, sampled at 10 fps with her arms settled part way toward the resting pose (SILVERHAND_ARMS,
        /// comma-separated weights, default 0,0.4,0.6,0.85, as the QuietArms layer does), the share of time either
        /// wrist is above her hips (forearm lifted), the mean height of her wrists against her hips, and how fast they
        /// move. Logs one line per clip and weight.
        /// </summary>
        public static void Arms()
        {
            var weights = (Environment.GetEnvironmentVariable("SILVERHAND_ARMS") is { Length: > 0 } list ? list : "0,0.4,0.6,0.85").Split(',')
                .Select(w => float.Parse(w, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
            EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
            var her = UnityEngine.Object.FindFirstObjectByType<HumanoidBody>()?.gameObject
                      ?? throw new InvalidOperationException("no humanoid her in the scene: make quest-scene first");
            her.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            var animator = her.GetComponent<Animator>();
            var handler = new HumanPoseHandler(animator.avatar, her.transform);
            var idle = AssetDatabase.LoadAllAssetsAtPath($"{BodyAnimation.ClipDir}/idle_breathing.fbx").OfType<AnimationClip>()
                .First(c => !c.name.StartsWith("__preview__"));
            var clips = AssetDatabase.FindAssets("t:AnimationClip", new[] { BodyAnimation.MocapDir })
                .Select(AssetDatabase.GUIDToAssetPath).Distinct().SelectMany(AssetDatabase.LoadAllAssetsAtPath).OfType<AnimationClip>()
                .Where(c => c.name.StartsWith("calm_") || c.name.StartsWith("talk_")).GroupBy(c => c.name).Select(g => g.First())
                .OrderBy(c => c.name).ToList();
            var hips = animator.GetBoneTransform(HumanBodyBones.Hips);
            var wrists = new[] { animator.GetBoneTransform(HumanBodyBones.LeftHand), animator.GetBoneTransform(HumanBodyBones.RightHand) };
            foreach (var clip in clips)
            {
                var parts = new List<string>();
                foreach (var weight in weights)
                {
                    int frames = 0, raised = 0;
                    float height = 0f, speed = 0f;
                    var last = new Vector3[2];
                    for (var t = 0f; t < clip.length; t += 0.1f, frames++)
                    {
                        clip.SampleAnimation(her, t);
                        if (weight > 0f)
                            BlendTowardIdle(her, handler, idle, t, weight, 0f);
                        var up = false;
                        for (var w = 0; w < 2; w++)
                        {
                            var local = hips.InverseTransformPoint(wrists[w].position);
                            var above = wrists[w].position.y - hips.position.y;
                            up |= above > 0f;
                            height += above / 2f;
                            if (frames > 0)
                                speed += Vector3.Distance(local, last[w]) / 0.1f / 2f;
                            last[w] = local;
                        }
                        raised += up ? 1 : 0;
                    }
                    parts.Add($"arms {weight:F2}: up {100f * raised / frames:F0}%, wrists {100f * height / frames:F0} cm, " +
                              $"{100f * speed / Mathf.Max(1, frames - 1):F0} cm/s");
                }
                Debug.Log($"[Silverhand] arms {clip.name} ({clip.length:F1} s): {string.Join(" | ", parts)}");
            }
        }

        /// <summary>
        /// Her shirt and shorts (`make quest-clothes`, docs/avatar-fidelity.md), standing in the built scene with its
        /// lighting: columns from the front at 2 m and 1 m, from three-quarters and from behind at 1 m, and the shirt's
        /// hem close up at 0.5 m; rows lit from behind the viewer at the headset's pixels per degree (SILVERHAND_PPD,
        /// default 20), lit from behind her at the same, and lit from behind the viewer at 60 px/degree, sharper than
        /// the headset, to see the maps themselves. Writes client-unity/Imports/Checks/clothes.png (SILVERHAND_CHECK_NAME
        /// renames it, e.g. clothes-before).
        /// </summary>
        public static void Clothes()
        {
            var ppd = float.TryParse(Environment.GetEnvironmentVariable("SILVERHAND_PPD"), System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var p) ? p : 20f;
            ShaderUtil.allowAsyncCompilation = false;
            EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
            var her = UnityEngine.Object.FindFirstObjectByType<HumanoidBody>()?.gameObject
                      ?? throw new InvalidOperationException("no humanoid her in the scene: make quest-scene first");
            her.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            her.transform.localScale = Vector3.one;
            var animator = her.GetComponent<Animator>();
            var stand = AssetDatabase.LoadAllAssetsAtPath($"{BodyAnimation.MocapDir}/calm_00.fbx").OfType<AnimationClip>()
                .FirstOrDefault(c => !c.name.StartsWith("__preview__"));
            if (stand != null)
                stand.SampleAnimation(her, 0f);
            new GestureSpike.Baked(her).Bake();  // edit-mode renders don't re-skin her
            var light = UnityEngine.Object.FindObjectsByType<Light>(FindObjectsSortMode.None).First(l => l.type == LightType.Directional);
            var sceneLight = light.transform.rotation;
            var hips = animator.GetBoneTransform(HumanBodyBones.Hips).position;
            var neck = animator.GetBoneTransform(HumanBodyBones.Neck).position;
            var waist = Vector3.Lerp(hips, neck, 0.3f);

            var rows = new (string name, float ppd, bool behindHer)[]
            {
                ($"{ppd} px/degree", ppd, false), ($"{ppd} px/degree, lit from behind her", ppd, true), ("60 px/degree", 60f, false),
            };
            // A window 0.85 m tall round her waist (neck to mid-thigh), 0.4 m for the close-up; tiles keep its shape.
            var columns = new (string name, float distance, float yaw, Vector3 centre, float window)[]
            {
                ("2 m", 2f, 0f, waist, 0.85f), ("1 m", 1f, 0f, waist, 0.85f), ("1 m, 3/4", 1f, 35f, waist, 0.85f),
                ("1 m, behind", 1f, 180f, waist, 0.85f), ("0.5 m, hem", 0.5f, 20f, hips + Vector3.up * 0.06f, 0.4f),
            };
            var camera = new GameObject("Clothes Camera").AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.42f, 0.4f, 0.38f);
            camera.nearClipPlane = 0.05f;
            var sheet = new Texture2D(TileWidth * columns.Length, TileHeight * rows.Length, TextureFormat.RGB24, false);
            for (var r = 0; r < rows.Length; r++)
            {
                light.transform.rotation = rows[r].behindHer ? sceneLight : Quaternion.Euler(0f, 180f, 0f) * sceneLight;
                for (var c = 0; c < columns.Length; c++)
                {
                    var column = columns[c];
                    var fov = 2f * Mathf.Atan(column.window / 2f / column.distance) * Mathf.Rad2Deg;
                    var height = Mathf.Max(8, Mathf.RoundToInt(rows[r].ppd * fov));
                    var width = Mathf.Max(8, Mathf.RoundToInt(height * (float)TileWidth / TileHeight));
                    camera.transform.position = column.centre + Quaternion.Euler(0f, column.yaw, 0f) * Vector3.forward * column.distance;
                    camera.transform.LookAt(column.centre);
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
                    var tile = Resize(shot, TileWidth, TileHeight, width < TileWidth);
                    sheet.SetPixels(c * TileWidth, (rows.Length - 1 - r) * TileHeight, TileWidth, TileHeight, tile.GetPixels());
                }
            }
            light.transform.rotation = sceneLight;
            var outDir = Path.GetFullPath(Path.Combine("Imports", "Checks"));
            Directory.CreateDirectory(outDir);
            var path = Path.Combine(outDir, $"{Environment.GetEnvironmentVariable("SILVERHAND_CHECK_NAME") ?? "clothes"}.png");
            File.WriteAllBytes(path, sheet.EncodeToPNG());
            Debug.Log($"[Silverhand] clothes check: columns {string.Join(" | ", columns.Select(x => x.name))}; rows " +
                      $"{string.Join(" | ", rows.Select(x => x.name))} -> {path}");
        }

        /// <summary>
        /// Her hands in poses that show how they're skinned (`make quest-hands`): relaxed, a fist, and the forearm turned
        /// palm down and palm up, each from the back of the hand and the side, with how much the skin of her forearm and
        /// hand stretches in each (Distortion). Writes client-unity/Imports/Checks/hands.png.
        /// </summary>
        public static void Hands()
        {
            ShaderUtil.allowAsyncCompilation = false;
            EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
            var her = UnityEngine.Object.FindFirstObjectByType<HumanoidBody>()?.gameObject
                      ?? throw new InvalidOperationException("no humanoid her in the scene: make quest-scene first");
            her.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            var animator = her.GetComponent<Animator>();
            var idle = AssetDatabase.LoadAllAssetsAtPath($"{BodyAnimation.ClipDir}/idle_breathing.fbx").OfType<AnimationClip>()
                .First(c => !c.name.StartsWith("__preview__"));
            var handler = new HumanPoseHandler(animator.avatar, her.transform);
            var baked = new GestureSpike.Baked(her);
            int Muscle(string name) => Array.IndexOf(HumanTrait.MuscleName, name);
            void Set(ref HumanPose pose, string name, float value)
            {
                if (Muscle(name) is var m and >= 0)
                    pose.muscles[m] = value;
            }
            var rows = new (string name, Action<HumanPose> shape)[]
            {
                ("relaxed", _ => { }),
                ("fist", null),
                ("palm down", null),
                ("palm up", null),
            };
            const int tile = 360;
            var camera = new GameObject("Hands Camera").AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.42f, 0.4f, 0.38f);
            camera.nearClipPlane = 0.02f;
            camera.fieldOfView = 2f * Mathf.Atan(0.26f / 2f / 0.5f) * Mathf.Rad2Deg;  // 26 cm at 50 cm
            var target = new RenderTexture(tile, tile, 24) { antiAliasing = 4 };
            camera.targetTexture = target;
            var sheet = new Texture2D(tile * 2, tile * rows.Length, TextureFormat.RGB24, false);
            var shot = new Texture2D(tile, tile, TextureFormat.RGB24, false);
            for (var r = 0; r < rows.Length; r++)
            {
                idle.SampleAnimation(her, 0.5f);
                var pose = new HumanPose();
                handler.GetHumanPose(ref pose);
                RelaxHands(ref pose);
                // Her left arm forward at chest height, so the hand is clear of her body.
                Set(ref pose, "Left Arm Down-Up", 0.1f);
                Set(ref pose, "Left Arm Front-Back", 0.6f);
                Set(ref pose, "Left Forearm Stretch", 0.3f);
                foreach (var finger in new[] { "Thumb", "Index", "Middle", "Ring", "Little" })
                    foreach (var j in new[] { "1", "2", "3" })
                        if (rows[r].name == "fist")
                            Set(ref pose, $"Left {finger} {j} Stretched", -1f);
                if (rows[r].name == "palm down")
                    Set(ref pose, "Left Forearm Twist In-Out", 1f);
                if (rows[r].name == "palm up")
                    Set(ref pose, "Left Forearm Twist In-Out", -1f);
                handler.SetHumanPose(ref pose);
                baked.Bake();
                Debug.Log($"[Silverhand] hands check {rows[r].name}: forearm and hand skin stretched {Distortion(baked, her.GetComponentsInChildren<SkinnedMeshRenderer>().First(m => m.sharedMesh.blendShapeCount > 0)) * 100f:F1}% on average");
                var hand = animator.GetBoneTransform(HumanBodyBones.LeftHand).position;
                var wrist = (hand + animator.GetBoneTransform(HumanBodyBones.LeftLowerArm).position) / 2f;
                var centre = Vector3.Lerp(wrist, hand, 0.7f);
                var views = new[] { Vector3.up * 0.4f + her.transform.forward * 0.3f, -her.transform.right * 0.5f };
                for (var v = 0; v < views.Length; v++)
                {
                    camera.transform.position = centre + views[v].normalized * 0.5f;
                    camera.transform.LookAt(centre);
                    camera.Render();
                    camera.Render();
                    RenderTexture.active = target;
                    shot.ReadPixels(new Rect(0, 0, tile, tile), 0, 0);
                    RenderTexture.active = null;
                    sheet.SetPixels(v * tile, (rows.Length - 1 - r) * tile, tile, tile, shot.GetPixels());
                }
            }
            var path = Path.Combine(Path.GetFullPath(Path.Combine("Imports", "Checks")), "hands.png");
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.WriteAllBytes(path, sheet.EncodeToPNG());
            Debug.Log($"[Silverhand] hands check: {string.Join(" | ", rows.Select(x => x.name))} (back of the hand, side) -> {path}");
        }

        /// <summary>How much her left forearm and hand skin is stretched or squashed against her bind pose: the mean
        /// |log| change of the length of each edge whose vertices her left lower arm, its twist joints, hand or fingers
        /// mainly drive, after dividing out her overall scale. 0 = no distortion.</summary>
        static float Distortion(GestureSpike.Baked baked, SkinnedMeshRenderer skin)
        {
            var mesh = skin.sharedMesh;
            var rest = mesh.vertices;
            var bones = baked.MainBones().ToArray();
            var posed = baked.WorldVertices().ToArray();
            var offset = 0;  // this skin's first vertex among all baked parts
            foreach (var part in skin.transform.root.GetComponentsInChildren<SkinnedMeshRenderer>())
            {
                if (part == skin)
                    break;
                offset += part.sharedMesh.vertexCount;
            }
            bool Left(string bone) => bone.EndsWith("_l") && (bone.StartsWith("lowerarm") || bone.StartsWith("hand") ||
                bone.StartsWith("thumb") || bone.StartsWith("index") || bone.StartsWith("middle") || bone.StartsWith("ring") || bone.StartsWith("pinky"));
            var ratios = new List<float>();
            var all = new List<float>();
            var triangles = mesh.triangles;
            for (var t = 0; t < triangles.Length; t += 3)
                for (var e = 0; e < 3; e++)
                {
                    int a = triangles[t + e], b = triangles[t + (e + 1) % 3];
                    var before = (rest[a] - rest[b]).magnitude;
                    if (before < 1e-6f)
                        continue;
                    var ratio = Mathf.Log((posed[offset + a] - posed[offset + b]).magnitude / before);
                    all.Add(ratio);
                    if (Left(bones[offset + a]) && Left(bones[offset + b]))
                        ratios.Add(ratio);
                }
            all.Sort();
            var scale = all[all.Count / 2];  // the typical edge: her scale, not distortion
            return ratios.Count == 0 ? 0f : ratios.Average(r => Mathf.Abs(r - scale));
        }

        /// <summary>
        /// Her lips on her recorded replies (`make quest-mouth`, after scripts/mouth_check.py wrote the tracks): her face
        /// close up at 30 fps, with the jaw that followed only her loudness on the left and the lip-sync track
        /// (server/voice/mouth.py) on the right. Frames go to client-unity/Imports/Checks/mouth/&lt;reply&gt;/, which
        /// scripts/mouth_check.py --video puts together with her voice.
        /// </summary>
        public static void Mouth()
        {
            var dir = Path.GetFullPath(Path.Combine("Imports", "Checks", "mouth"));
            var files = Directory.Exists(dir) ? Directory.GetFiles(dir, "*.json").OrderBy(f => f).ToArray() : Array.Empty<string>();
            if (files.Length == 0)
                throw new InvalidOperationException($"no tracks in {dir}: run `uv run python -m scripts.mouth_check` first");
            ShaderUtil.allowAsyncCompilation = false;
            EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
            var her = UnityEngine.Object.FindFirstObjectByType<HumanoidBody>()?.gameObject
                      ?? throw new InvalidOperationException("no humanoid her in the scene: make quest-scene first");
            her.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            her.transform.localScale = Vector3.one;
            var animator = her.GetComponent<Animator>();
            AssetDatabase.LoadAllAssetsAtPath($"{BodyAnimation.MocapDir}/calm_00.fbx").OfType<AnimationClip>()
                .FirstOrDefault(c => !c.name.StartsWith("__preview__"))?.SampleAnimation(her, 0f);
            var face = her.GetComponentsInChildren<SkinnedMeshRenderer>().First(r => r.sharedMesh.blendShapeCount > 0);
            var light = UnityEngine.Object.FindObjectsByType<Light>(FindObjectsSortMode.None).First(l => l.type == LightType.Directional);
            light.transform.rotation = Quaternion.Euler(0f, 180f, 0f) * light.transform.rotation;  // onto her face
            var eyes = (animator.GetBoneTransform(HumanBodyBones.LeftEye).position + animator.GetBoneTransform(HumanBodyBones.RightEye).position) / 2f;
            var centre = eyes + Vector3.down * 0.06f;
            const int tileWidth = 480, tileHeight = 576;
            var camera = new GameObject("Mouth Camera").AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.42f, 0.4f, 0.38f);
            camera.nearClipPlane = 0.05f;
            camera.fieldOfView = 2f * Mathf.Atan(0.3f / 2f / 0.6f) * Mathf.Rad2Deg;  // 30 cm tall at 60 cm
            camera.transform.position = centre + Vector3.forward * 0.6f;
            camera.transform.LookAt(centre);
            var target = new RenderTexture(tileWidth, tileHeight, 24) { antiAliasing = 4 };
            camera.targetTexture = target;
            var baked = new Mesh();
            var still = new GameObject("Her (baked)");
            still.transform.SetPositionAndRotation(face.transform.position, face.transform.rotation);
            still.AddComponent<MeshFilter>().sharedMesh = baked;
            still.AddComponent<MeshRenderer>().sharedMaterials = face.sharedMaterials;
            face.enabled = false;
            var frame = new Texture2D(tileWidth * 2, tileHeight, TextureFormat.RGB24, false);
            var shot = new Texture2D(tileWidth, tileHeight, TextureFormat.RGB24, false);

            void Render(IEnumerable<(string shape, float weight)> weights, int column)
            {
                for (var i = 0; i < face.sharedMesh.blendShapeCount; i++)
                    face.SetBlendShapeWeight(i, 0f);
                foreach (var (shape, weight) in weights)
                    if (face.sharedMesh.GetBlendShapeIndex(shape) is var index and >= 0)
                        face.SetBlendShapeWeight(index, Mathf.Clamp01(weight) * 100f);
                face.BakeMesh(baked, true);
                baked.RecalculateBounds();
                camera.Render();
                RenderTexture.active = target;
                shot.ReadPixels(new Rect(0, 0, tileWidth, tileHeight), 0, 0);
                RenderTexture.active = null;
                frame.SetPixels(column * tileWidth, 0, tileWidth, tileHeight, shot.GetPixels());
            }

            camera.Render();  // the first render of a material can miss its textures
            foreach (var file in files)
            {
                var data = Newtonsoft.Json.Linq.JObject.Parse(File.ReadAllText(file));
                var fps = (float)data["fps"]!;
                var shapes = data["shapes"]!.Select(t => (string)t).ToArray();
                var bytes = Convert.FromBase64String((string)data["frames"]!);
                var count = bytes.Length / shapes.Length;
                var loud = data["loudness"]!;
                var loudShapes = loud["shapes"]!.Select(t => (string)t).ToArray();
                var loudFrames = loud["frames"]!.Select(f => f.Select(v => (float)v).ToArray()).ToArray();
                var outDir = Path.Combine(dir, Path.GetFileNameWithoutExtension(file));
                if (Directory.Exists(outDir))
                    Directory.Delete(outDir, true);
                Directory.CreateDirectory(outDir);
                for (var i = 0; i < loudFrames.Length; i++)
                {
                    Render(loudShapes.Select((shape, c) => (shape, loudFrames[i][c])), 0);
                    var at = Mathf.Min(i / 30f * fps, count - 1);
                    var a = (int)at;
                    var b = Mathf.Min(a + 1, count - 1);
                    Render(shapes.Select((shape, c) => (shape, Mathf.Lerp(bytes[a * shapes.Length + c], bytes[b * shapes.Length + c], at - a) / 255f)), 1);
                    File.WriteAllBytes(Path.Combine(outDir, $"{i:00000}.png"), frame.EncodeToPNG());
                }
                Debug.Log($"[Silverhand] mouth check {Path.GetFileNameWithoutExtension(file)}: {loudFrames.Length} frames -> {outDir}");
            }
        }

        /// <summary>
        /// A strip of frames of one clip on her, close up (`make quest-strip CLIP=talk_00 FROM=2 STEP=0.1 FRAMES=8
        /// PART=chest`), for what only shows over time: her chest moving with each word, her fingers curling. PART is
        /// chest (front and side) or hands (right and left, each followed). It logs, per frame, how her chest and
        /// upper chest are bent (degrees from the first frame) and how curled each finger is (degrees between each
        /// knuckle bone and the next, summed). SILVERHAND_STRIP_ARMS and SILVERHAND_STRIP_FINGERS (0..1) blend her arms
        /// and then her fingers toward the Mixamo idle, as the QuietArms and Fingers layers do in the headset.
        /// Writes client-unity/Imports/Checks/strip.png.
        /// </summary>
        public static void Strip()
        {
            string Setting(string name, string fallback) => Environment.GetEnvironmentVariable($"SILVERHAND_STRIP_{name}") is { Length: > 0 } v ? v : fallback;
            var clipName = Setting("CLIP", "talk_00");
            var from = float.Parse(Setting("FROM", "2"), System.Globalization.CultureInfo.InvariantCulture);
            var step = float.Parse(Setting("STEP", "0.1"), System.Globalization.CultureInfo.InvariantCulture);
            var frames = int.Parse(Setting("FRAMES", "8"));
            var part = Setting("PART", "chest");
            var clip = AssetDatabase.FindAssets("t:AnimationClip", new[] { BodyAnimation.ClipDir, BodyAnimation.MocapDir })
                .Select(AssetDatabase.GUIDToAssetPath).Distinct().SelectMany(AssetDatabase.LoadAllAssetsAtPath).OfType<AnimationClip>()
                .FirstOrDefault(c => c.name == clipName) ?? throw new InvalidOperationException($"no clip {clipName}");

            ShaderUtil.allowAsyncCompilation = false;
            EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
            var her = UnityEngine.Object.FindFirstObjectByType<HumanoidBody>()?.gameObject
                      ?? throw new InvalidOperationException("no humanoid her in the scene: make quest-scene first");
            her.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            var animator = her.GetComponent<Animator>();
            var baked = new GestureSpike.Baked(her);
            var camera = new GameObject("Strip Camera").AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.42f, 0.4f, 0.38f);
            const int tile = 320;
            var target = new RenderTexture(tile, tile, 24) { antiAliasing = 4 };
            camera.targetTexture = target;
            var sheet = part == "measure" ? null : new Texture2D(tile * frames, tile * 2, TextureFormat.RGB24, false);
            var shot = new Texture2D(tile, tile, TextureFormat.RGB24, false);
            Transform Bone(HumanBodyBones b) => animator.GetBoneTransform(b);
            Vector3 Palm(string side) => (Bone(Enum.Parse<HumanBodyBones>($"{side}Hand")).position
                                          + Bone(Enum.Parse<HumanBodyBones>($"{side}MiddleProximal")).position) / 2f;
            var chest = Bone(HumanBodyBones.Chest);
            var upper = Bone(HumanBodyBones.UpperChest) ?? chest;
            clip.SampleAnimation(her, from);
            var chest0 = chest.localRotation;
            var upper0 = upper.localRotation;
            if (part == "measure")
            {
                MeasureTorso(clip, her, baked, upper, from, step, frames);
                return;
            }
            var armsWeight = float.Parse(Setting("ARMS", "0"), System.Globalization.CultureInfo.InvariantCulture);
            var fingersWeight = float.Parse(Setting("FINGERS", "0"), System.Globalization.CultureInfo.InvariantCulture);
            var handWindow = float.Parse(Setting("WINDOW", "0.32"), System.Globalization.CultureInfo.InvariantCulture);
            var idle = AssetDatabase.LoadAllAssetsAtPath($"{BodyAnimation.ClipDir}/idle_breathing.fbx").OfType<AnimationClip>()
                .First(c => !c.name.StartsWith("__preview__"));
            var handler = new HumanPoseHandler(animator.avatar, her.transform);
            for (var f = 0; f < frames; f++)
            {
                var t = from + f * step;
                clip.SampleAnimation(her, t);
                if (armsWeight > 0f || fingersWeight > 0f)
                    BlendTowardIdle(her, handler, idle, t, armsWeight, fingersWeight);
                baked.Bake();
                var curls = new List<string>();
                foreach (var side in new[] { "Left", "Right" })
                    foreach (var finger in new[] { "Thumb", "Index", "Middle", "Ring", "Little" })
                    {
                        var joints = new[] { "Proximal", "Intermediate", "Distal" }
                            .Select(j => Enum.TryParse<HumanBodyBones>($"{side}{finger}{j}", out var b) ? Bone(b) : null).ToArray();
                        if (joints.Any(j => j == null))
                            continue;
                        var curl = Vector3.Angle(joints[1].position - joints[0].position, joints[2].position - joints[1].position)
                                   + Vector3.Angle(joints[0].position - joints[0].parent.position, joints[1].position - joints[0].position);
                        curls.Add($"{side[0]}{finger[0]}{curl:F0}");
                    }
                Debug.Log($"[Silverhand] strip {clipName} t={t:F2}: chest bent {Quaternion.Angle(chest0, chest.localRotation):F1} deg, " +
                          $"upper chest {Quaternion.Angle(upper0, upper.localRotation):F1} deg; finger curl {string.Join(" ", curls)}");
                var views = part == "hands"
                    ? new[] { (Palm("Right"), her.transform.forward, handWindow), (Palm("Left"), her.transform.forward, handWindow) }
                    : new[] { (upper.position + Vector3.down * 0.05f, her.transform.forward, 0.6f), (upper.position + Vector3.down * 0.05f, her.transform.right, 0.6f) };
                for (var v = 0; v < views.Length; v++)
                {
                    var (centre, from_, window) = views[v];
                    camera.fieldOfView = 2f * Mathf.Atan(window / 2f / 0.9f) * Mathf.Rad2Deg;
                    camera.transform.position = centre + from_ * 0.9f;
                    camera.transform.LookAt(centre);
                    camera.Render();
                    camera.Render();
                    RenderTexture.active = target;
                    shot.ReadPixels(new Rect(0, 0, tile, tile), 0, 0);
                    RenderTexture.active = null;
                    sheet.SetPixels(f * tile, (1 - v) * tile, tile, tile, shot.GetPixels());
                }
            }
            var path = Path.Combine(Path.GetFullPath(Path.Combine("Imports", "Checks")), "strip.png");
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.WriteAllBytes(path, sheet.EncodeToPNG());
            Debug.Log($"[Silverhand] strip: {clipName} from {from:F2} s every {step:F2} s, {part} -> {path}");
        }

        /// <summary>The pose she's in, with her arm muscles (and fingers) blended toward the Mixamo idle's by
        /// <paramref name="arms"/>, then her finger muscles by <paramref name="fingers"/>: the QuietArms and Fingers
        /// layers' masked override, in muscle space as the Animator blends.</summary>
        static void BlendTowardIdle(GameObject her, HumanPoseHandler handler, AnimationClip idle, float t, float arms, float fingers)
        {
            var pose = new HumanPose();
            var rest = new HumanPose();
            handler.GetHumanPose(ref pose);
            idle.SampleAnimation(her, t % idle.length);
            handler.GetHumanPose(ref rest);
            RelaxHands(ref rest);
            for (var m = 0; m < pose.muscles.Length; m++)
            {
                var bone = (HumanBodyBones)HumanTrait.BoneFromMuscle(m);
                var finger = bone is >= HumanBodyBones.LeftThumbProximal and <= HumanBodyBones.RightLittleDistal;
                var arm = bone is >= HumanBodyBones.LeftShoulder and <= HumanBodyBones.RightHand
                    and not (HumanBodyBones.Jaw or HumanBodyBones.LeftEye or HumanBodyBones.RightEye);
                if (arm)
                    pose.muscles[m] = Mathf.Lerp(pose.muscles[m], rest.muscles[m], arms);
                if (finger)
                    pose.muscles[m] = Mathf.Lerp(pose.muscles[m], rest.muscles[m], fingers);
            }
            handler.SetHumanPose(ref pose);
        }

        /// <summary>Both hands in the Fingers layer's relaxed pose (BodyAnimation.RelaxedHands).</summary>
        static void RelaxHands(ref HumanPose pose)
        {
            foreach (var side in new[] { "Left", "Right" })
                foreach (var (muscle, value) in BodyAnimation.Relaxed)
                    pose.muscles[Array.IndexOf(HumanTrait.MuscleName, $"{side} {muscle.Replace('.', ' ')}")] = value;
        }

        /// <summary>How much the front of her torso deforms, frame by frame, measured in her upper chest's own frame
        /// (so leaning and turning don't count): the mean and largest vertex movement from the first frame, over the
        /// skin and shirt between her navel and collarbones that her spine, clavicles or neck mainly drive, plus how
        /// much of that is along her chest's forward axis.</summary>
        static void MeasureTorso(AnimationClip clip, GameObject her, GestureSpike.Baked baked, Transform upper, float from, float step, int frames)
        {
            baked.Bake();
            var front = her.transform.forward;
            var bones = baked.MainBones().ToArray();  // the torso only: not an arm or hand that happens to be in front of it
            var picked = baked.WorldVertices().Select((p, i) => (p, i)).Where(v =>
            {
                var d = v.p - upper.position;
                var torso = bones[v.i].StartsWith("spine") || bones[v.i].StartsWith("clavicle") || bones[v.i].StartsWith("neck");
                return torso && Mathf.Abs(Vector3.Dot(d, her.transform.right)) < 0.18f && d.y is > -0.3f and < 0.06f && Vector3.Dot(d, front) > 0.04f;
            }).Select(v => v.i).ToHashSet();
            Vector3[] Local() => baked.WorldVertices().Where((_, i) => picked.Contains(i)).Select(upper.InverseTransformPoint).ToArray();
            var first = Local();
            var means = new List<float>();
            for (var f = 0; f < frames; f++)
            {
                clip.SampleAnimation(her, from + f * step);
                baked.Bake();
                var now = Local();
                var moved = now.Zip(first, (a, b) => (a - b).magnitude).ToArray();
                var forward = now.Zip(first, (a, b) => upper.InverseTransformDirection(front) is var fw ? Vector3.Dot(a - b, fw) : 0f).ToArray();
                means.Add(moved.Average());
                Debug.Log($"[Silverhand] torso {clip.name} t={from + f * step:F2}: moved mean {moved.Average() * 1000:F1} mm, max {moved.Max() * 1000:F1} mm, " +
                          $"forward mean {forward.Average() * 1000:+0.0;-0.0} mm");
            }
            var swings = means.Zip(means.Skip(1), (a, b) => Mathf.Abs(b - a)).ToArray();
            Debug.Log($"[Silverhand] torso {clip.name}: {picked.Count} vertices; mean deformation {means.Average() * 1000:F1} mm, " +
                      $"frame-to-frame change {swings.Average() * 1000:F2} mm (largest {swings.Max() * 1000:F1} mm)");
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
