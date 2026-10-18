using System;
using System.Collections.Generic;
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
using UnityEngine.AI;
using UnityEngine.Rendering;

namespace Silverhand.Editor
{
    /// <summary>
    /// Builds the main scene from scratch (`make quest-scene` or the Silverhand menu): the camera rig with
    /// passthrough, MRUK loading the room from Space Setup and building its NavMesh, the link to the Mac, and her
    /// body: the humanoid (HumanoidBody) once `make quest-animations` has made Body.controller, the orb before.
    /// Then turns on the Meta features the app needs and runs Meta's Project Setup Tool fixes, so nobody has
    /// to click Fix All. Rebuilding replaces Assets/Silverhand/Scenes/Main.unity.
    /// SILVERHAND_SERVER sets the Mac's address baked into the scene (the Makefile passes this Mac's LAN IP).
    /// </summary>
    public static class SceneBuilder
    {
        public const string ScenePath = "Assets/Silverhand/Scenes/Main.unity";
        // Her height to the top of her head (not her bun): an average young woman. Her MetaHuman preset stood
        // ~1.78 m, which read as too tall in the room (2026-10-17).
        const float HerHeight = 1.65f;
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

            // The walkable floor, built at runtime from the room; furniture cuts holes in it.
            var navigation = new GameObject("Navigation").AddComponent<SceneNavigation>();
            navigation.BuildOnSceneLoaded = MRUK.RoomFilter.CurrentRoomOnly;
            navigation.UseSceneData = true;
            navigation.CustomAgent = true;
            navigation.AgentRadius = 0.22f;
            navigation.AgentHeight = 1.7f;
            navigation.NavigableSurfaces = MRUKAnchor.SceneLabels.FLOOR;
            navigation.SceneObstacles = MRUKAnchor.SceneLabels.COUCH | MRUKAnchor.SceneLabels.TABLE |
                MRUKAnchor.SceneLabels.STORAGE | MRUKAnchor.SceneLabels.BED | MRUKAnchor.SceneLabels.SCREEN |
                MRUKAnchor.SceneLabels.LAMP | MRUKAnchor.SceneLabels.PLANT | MRUKAnchor.SceneLabels.OTHER;
            navigation.Layers = ~0;
            navigation.Agents = new List<NavMeshAgent>();

            var light = new GameObject("Key Light").AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.1f;
            light.transform.rotation = Quaternion.Euler(50, -30, 0);

            // Her body and her voice.
            var controller = AssetDatabase.LoadAssetAtPath<RuntimeAnimatorController>(BodyAnimation.ControllerPath);
            // Her MetaHuman once `make quest-her` has imported it; Mixamo's Y Bot before that.
            var metaHuman = HerAvatar.Present && AssetDatabase.LoadAssetAtPath<GameObject>(HerAvatar.Model) != null;
            var model = AssetDatabase.LoadAssetAtPath<GameObject>(metaHuman ? HerAvatar.Model : BodyAnimation.AvatarModel);
            var humanoid = controller != null && model != null;
            var height = HerHeight;
            GameObject her;
            AudioSource voice;
            var scale = 1f;
            if (humanoid)
            {
                her = (GameObject)PrefabUtility.InstantiatePrefab(model);
                her.name = "Her";
                var modelHeight = her.GetComponentsInChildren<SkinnedMeshRenderer>()
                    .Select(r => r.bounds).Aggregate((a, b) => { a.Encapsulate(b); return a; }).size.y;
                // The MetaHuman is measured to the top of her skin (her hair adds a bun); the stand-in as a whole.
                var standing = metaHuman ? HeadTop(her) : modelHeight;
                scale = standing > 0.5f ? HerHeight / standing : 1f;
                height = modelHeight * scale;
                her.transform.localScale = Vector3.one * scale;
                var animator = her.GetComponent<Animator>();
                animator.runtimeAnimatorController = controller;
                animator.applyRootMotion = false;
                animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;
                var agent = her.AddComponent<NavMeshAgent>();
                agent.radius = 0.22f / scale;  // the agent's size scales with her transform
                agent.height = height / scale;
                agent.speed = 0.8f;
                agent.angularSpeed = 0f;  // HumanoidBody turns her
                agent.acceleration = 3f;
                agent.stoppingDistance = 0.05f;
                agent.obstacleAvoidanceType = ObstacleAvoidanceType.LowQualityObstacleAvoidance;
                navigation.Agents = new List<NavMeshAgent> { agent };
                // URP materials of our own for the stand-in: Mixamo's embedded ones may not convert and render pink.
                // Her MetaHuman brings its own (HerAvatar).
                if (!metaHuman)
                    foreach (var renderer in her.GetComponentsInChildren<SkinnedMeshRenderer>())
                        renderer.sharedMaterial = renderer.name.Contains("Joint")
                            ? LitMaterial("StandInJoints", new Color(0.18f, 0.19f, 0.22f), 0.5f)
                            : LitMaterial("StandInSurface", new Color(0.82f, 0.84f, 0.88f), 0.35f);
                var mouth = new GameObject("Voice").transform;
                mouth.SetParent(animator.GetBoneTransform(HumanBodyBones.Head), false);
                mouth.localPosition = metaHuman ? Vector3.zero : new Vector3(0f, 0.06f, 0.08f);
                voice = mouth.gameObject.AddComponent<AudioSource>();
            }
            else
            {
                her = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                her.name = "Her (placeholder)";
                UnityEngine.Object.DestroyImmediate(her.GetComponent<Collider>());
                her.transform.localScale = Vector3.one * 0.22f;
                her.GetComponent<MeshRenderer>().sharedMaterial = OrbMaterial();
                voice = her.AddComponent<AudioSource>();
            }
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
            Set(room, "avatarHeight", height);
            var pose = silverhand.AddComponent<PoseReporter>();
            Set(pose, "connection", connection);
            Set(pose, "head", centerEye.transform);
            if (humanoid)
            {
                her.AddComponent<BoneGestures>();  // before HumanoidBody, which finds it in Awake
                var body = her.AddComponent<HumanoidBody>();
                var walkSpeed = BodyAnimation.WalkClipSpeed() * scale;
                if (walkSpeed > 0.3f)
                    Set(body, "walkClipSpeed", walkSpeed);
                Set(body, "connection", connection);
                Set(body, "room", room);
                Set(body, "navigation", navigation);
                Set(body, "head", centerEye.transform);
                var perf = her.AddComponent<PerfMeter>();
                Set(perf, "connection", connection);
                Set(perf, "head", centerEye.transform);
                var face = her.GetComponentsInChildren<SkinnedMeshRenderer>().FirstOrDefault(r => r.sharedMesh.blendShapeCount > 0);
                if (face != null)
                {
                    var driver = her.AddComponent<FaceDriver>();
                    Set(driver, "connection", connection);
                    Set(driver, "face", face);
                    Set(driver, "body", body);
                    var recordedFaces = AssetDatabase.LoadAssetAtPath<TextAsset>(BodyAnimation.FaceMocap);
                    if (recordedFaces != null)
                        Set(driver, "faceMocap", recordedFaces);
                }
            }
            else
            {
                var body = her.AddComponent<PlaceholderBody>();
                Set(body, "connection", connection);
                Set(body, "room", room);
                Set(body, "head", centerEye.transform);
            }

            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            FixAll();
            AssetDatabase.SaveAssets();
            Debug.Log($"[Silverhand] scene built: {ScenePath} with {(metaHuman ? "her MetaHuman body" : humanoid ? "the Y Bot stand-in" : "the placeholder orb")} " +
                      $"({HerHeight:F2} m to the top of her head, {height:F2} m overall, scale {scale:F3}) " +
                      $"(server {server ?? "from the component default"})");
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
        /// <summary>The height of her skin's highest point (the top of her head), from the model's own mesh at rest.</summary>
        static float HeadTop(GameObject her)
        {
            var renderer = her.GetComponentsInChildren<SkinnedMeshRenderer>().First(r => r.sharedMesh.blendShapeCount > 0);
            var skin = Array.FindIndex(renderer.sharedMaterials, m => m != null && m.name == "Skin_Face");
            var mesh = renderer.sharedMesh;
            if (skin < 0)
                return mesh.bounds.size.y;
            var vertices = mesh.vertices;
            var top = mesh.GetTriangles(skin).Max(i => renderer.transform.TransformPoint(vertices[i]).y);
            return top - her.transform.position.y;
        }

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

        static Material LitMaterial(string name, Color color, float smoothness)
        {
            Directory.CreateDirectory(MaterialDir);
            var path = $"{MaterialDir}/{name}.mat";
            var material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {
                material = new Material(Shader.Find("Universal Render Pipeline/Lit"));
                AssetDatabase.CreateAsset(material, path);
            }
            material.SetColor("_BaseColor", color);
            material.SetFloat("_Smoothness", smoothness);
            EditorUtility.SetDirty(material);
            return material;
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
                case float f: property.floatValue = f; break;
                case string s: property.stringValue = s; break;
                case UnityEngine.Object o: property.objectReferenceValue = o; break;
            }
            so.ApplyModifiedPropertiesWithoutUndo();
        }
    }
}
