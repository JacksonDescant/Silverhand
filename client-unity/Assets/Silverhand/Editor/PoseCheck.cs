using System;
using System.IO;
using System.Linq;
using UnityEditor;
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
    }
}
