using System;
using System.IO;
using System.Linq;
using System.Reflection;
using Meta.XR.MRUtilityKit;
using Silverhand.Body;
using Silverhand.Net;
using Silverhand.World;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace Silverhand.Editor
{
    /// <summary>
    /// Builds the main scene from scratch (`make quest-scene` or the Silverhand menu): the camera rig with
    /// passthrough, MRUK loading the room from Space Setup, the link to the Mac, and her placeholder body.
    /// Then turns on the Meta features the app needs and runs Meta's Project Setup Tool fixes, so nobody has
    /// to click Fix All. Rebuilding replaces Assets/Silverhand/Scenes/Main.unity.
    /// SILVERHAND_SERVER sets the Mac's address baked into the scene (the Makefile passes this Mac's LAN IP).
    /// </summary>
    public static class SceneBuilder
    {
        const string ScenePath = "Assets/Silverhand/Scenes/Main.unity";
        const string MaterialDir = "Assets/Silverhand/Materials";
        const string CameraRig = "Packages/com.meta.xr.sdk.core/Prefabs/OVRCameraRig.prefab";
        const string MrukPrefab = "Packages/com.meta.xr.mrutilitykit/Core/Tools/MRUK.prefab";

        [MenuItem("Silverhand/Create Main Scene")]
        public static void Create()
        {
            MetaFeatures();
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // Camera rig: floor-level tracking, passthrough behind everything, and the permissions asked at launch.
            var rig = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(CameraRig));
            var manager = rig.GetComponent<OVRManager>();
            manager.isInsightPassthroughEnabled = true;
            manager.trackingOriginType = OVRManager.TrackingOrigin.FloorLevel;
            Set(manager, "requestScenePermissionOnStartup", true);
            Set(manager, "requestRecordAudioPermissionOnStartup", true);
            rig.AddComponent<OVRPassthroughLayer>();  // always an underlay: the real room behind her
            var centerEye = rig.GetComponentsInChildren<Camera>().First(c => c.name == "CenterEyeAnchor");
            centerEye.clearFlags = CameraClearFlags.SolidColor;
            centerEye.backgroundColor = new Color(0, 0, 0, 0);

            // The room from Space Setup (a built-in test room in the Editor).
            var mruk = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(MrukPrefab));
            mruk.GetComponent<MRUK>().SceneSettings.DataSource = MRUK.SceneDataSource.DeviceWithPrefabFallback;

            var light = new GameObject("Key Light").AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.1f;
            light.transform.rotation = Quaternion.Euler(50, -30, 0);

            // Her (a placeholder until the MetaHuman passes the perf gate) and her voice.
            var her = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            her.name = "Her (placeholder)";
            UnityEngine.Object.DestroyImmediate(her.GetComponent<Collider>());
            her.transform.localScale = Vector3.one * 0.22f;
            her.GetComponent<MeshRenderer>().sharedMaterial = OrbMaterial();
            var voice = her.AddComponent<AudioSource>();
            voice.playOnAwake = false;
            voice.spatialBlend = 1f;
            voice.rolloffMode = AudioRolloffMode.Logarithmic;
            voice.minDistance = 0.6f;
            voice.maxDistance = 12f;

            var silverhand = new GameObject("Silverhand");
            var connection = silverhand.AddComponent<SilverhandConnection>();
            Set(connection, "voice", voice);
            var server = Environment.GetEnvironmentVariable("SILVERHAND_SERVER");
            if (!string.IsNullOrEmpty(server))
                Set(connection, "serverHost", server);
            var room = silverhand.AddComponent<RoomReporter>();
            Set(room, "connection", connection);
            var pose = silverhand.AddComponent<PoseReporter>();
            Set(pose, "connection", connection);
            Set(pose, "head", centerEye.transform);
            var body = her.AddComponent<PlaceholderBody>();
            Set(body, "connection", connection);
            Set(body, "room", room);
            Set(body, "head", centerEye.transform);

            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            FixAll();
            AssetDatabase.SaveAssets();
            Debug.Log($"[Silverhand] scene built: {ScenePath} (server {server ?? "from the component default"})");
        }

        /// <summary>The Meta features the app declares: passthrough, scene (the room), and spatial anchors.</summary>
        static void MetaFeatures()
        {
            var config = OVRProjectConfig.CachedProjectConfig;
            config.insightPassthroughSupport = OVRProjectConfig.FeatureSupport.Required;
            config.sceneSupport = OVRProjectConfig.FeatureSupport.Required;
            config.anchorSupport = OVRProjectConfig.AnchorSupport.Enabled;
            // She needs no controllers; "controllers only" makes Horizon OS refuse to launch with your hands.
            config.handTrackingSupport = OVRProjectConfig.HandTrackingSupport.ControllersAndHands;
            // Meta's network security config forbids plain http, which would block POST /start to the Mac on the
            // home network. Without it, Unity's "allow http" setting (ProjectSetup) applies.
            config.enableNSCConfig = false;
            OVRProjectConfig.CommitProjectConfig(config);
        }

        /// <summary>Meta's Project Setup Tool "Fix All", run synchronously (its public API only queues it).</summary>
        static void FixAll()
        {
            var fixTasks = typeof(OVRProjectSetup).GetMethod("FixTasks", BindingFlags.NonPublic | BindingFlags.Static);
            var logMessages = typeof(OVRProjectSetup).GetNestedType("LogMessages", BindingFlags.NonPublic);
            if (fixTasks == null || logMessages == null)
            {
                Debug.LogWarning("[Silverhand] couldn't run Meta's fixes; use Meta > Tools > Project Setup Tool > Fix All");
                return;
            }
            var changed = Enum.ToObject(logMessages, 2);
            for (var pass = 0; pass < 2; pass++)  // some fixes enable others
                fixTasks.Invoke(null, new object[] { BuildTargetGroup.Android, null, changed, true, null, false });
            Debug.Log("[Silverhand] Meta Project Setup Tool fixes applied");
        }

        static Material OrbMaterial()
        {
            Directory.CreateDirectory(MaterialDir);
            var path = $"{MaterialDir}/PlaceholderOrb.mat";
            var material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material != null)
                return material;
            material = new Material(Shader.Find("Universal Render Pipeline/Lit"));
            var color = new Color(0.55f, 0.75f, 1f);
            material.SetColor("_BaseColor", color);
            material.EnableKeyword("_EMISSION");
            material.SetColor("_EmissionColor", color * 1.4f);
            AssetDatabase.CreateAsset(material, path);
            return material;
        }

        static void Set(UnityEngine.Object target, string field, object value)
        {
            var so = new SerializedObject(target);
            var property = so.FindProperty(field);
            if (property == null)
            {
                Debug.LogWarning($"[Silverhand] {target.GetType().Name} has no serialized field {field}");
                return;
            }
            switch (value)
            {
                case bool b: property.boolValue = b; break;
                case int i when property.propertyType == SerializedPropertyType.Enum: property.enumValueIndex = i; break;
                case int i: property.intValue = i; break;
                case string s: property.stringValue = s; break;
                case UnityEngine.Object o: property.objectReferenceValue = o; break;
            }
            so.ApplyModifiedPropertiesWithoutUndo();
        }
    }
}
