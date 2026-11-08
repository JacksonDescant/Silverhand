using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.SceneManagement;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.XR.Management;
using UnityEngine.XR.OpenXR;

namespace Silverhand.Editor
{
    /// <summary>
    /// Project settings for the Quest 3S build, applied from the terminal (`make quest-setup`) or the
    /// Silverhand menu. Meta's Project Setup Tool (Meta > Tools > Project Setup Tool > Fix All) covers the rest.
    /// Safe to run again: it only sets values.
    /// </summary>
    public static class ProjectSetup
    {
        const string SettingsDir = "Assets/Silverhand/Settings";
        const string XRDir = "Assets/XR";

        [MenuItem("Silverhand/Use Android SDK from Environment")]
        public static void ConfigureAndroidSdk()
        {
            var root = Environment.GetEnvironmentVariable("ANDROID_SDK_ROOT");
            if (string.IsNullOrEmpty(root) || !File.Exists(Path.Combine(root, "platform-tools", "adb")))
                throw new InvalidOperationException("Set ANDROID_SDK_ROOT to an SDK containing platform-tools/adb before launching Unity.");
            EditorPrefs.SetString("AndroidSdkRoot", Path.GetFullPath(root));
            EditorPrefs.SetBool("SdkUseEmbedded", false);
            Debug.Log("[Silverhand] external Android SDK selected for this Mac. Quest builds also require Android Build Support, SDK platforms, build tools, NDK and JDK.");
        }

        [MenuItem("Silverhand/Configure Project for Quest")]
        public static void Configure()
        {
            Step("Android player settings", Android);
            Step("URP for Quest", RenderPipeline);
            Step("OpenXR for Android", () => XR(BuildTargetGroup.Android));
            AssetDatabase.SaveAssets();
            Debug.Log("[Silverhand] project configured for Quest");
        }

        [MenuItem("Silverhand/Configure Project for Meta XR Simulator")]
        public static void ConfigureSimulator()
        {
            if (!EditorUserBuildSettings.SwitchActiveBuildTarget(BuildTargetGroup.Standalone, BuildTarget.StandaloneOSX))
                throw new InvalidOperationException("Could not switch to macOS. Install the macOS Editor support first.");
            // The simulator uses desktop OpenXR; Android settings alone never initialize XR in Mac Play Mode.
            XR(BuildTargetGroup.Standalone);
            PlayerSettings.insecureHttpOption = InsecureHttpOption.AlwaysAllowed;
            PlayerSettings.runInBackground = true;
            AssetDatabase.SaveAssets();
            Debug.Log("[Silverhand] macOS OpenXR configured. Select Meta XR Simulator as the Play Mode runtime, " +
                      "load a synthetic room, open Main.unity and press Play (docs/simulator-setup.md).");
        }

        [MenuItem("Silverhand/Open Main Scene")]
        public static void OpenSimulatorScene()
        {
            if (EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
        }

        static void Step(string name, Action action)
        {
            try
            {
                action();
                Debug.Log($"[Silverhand] {name}: done");
            }
            catch (Exception e)
            {
                Debug.LogError($"[Silverhand] {name}: failed, set it by hand (docs/unity-setup.md): {e}");
            }
        }

        static void Android()
        {
            EditorUserBuildSettings.SwitchActiveBuildTarget(BuildTargetGroup.Android, BuildTarget.Android);
            EditorUserBuildSettings.androidBuildSubtarget = MobileTextureSubtarget.ASTC;
            PlayerSettings.companyName = "Silverhand";
            PlayerSettings.productName = "Silverhand";
            PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Android, "com.silverhand.companion");
            PlayerSettings.SetScriptingBackend(NamedBuildTarget.Android, ScriptingImplementation.IL2CPP);
            PlayerSettings.Android.targetArchitectures = AndroidArchitecture.ARM64;
            PlayerSettings.Android.minSdkVersion = AndroidSdkVersions.AndroidApiLevel32;
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.Android, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.Android, new[] { GraphicsDeviceType.Vulkan });
            PlayerSettings.colorSpace = ColorSpace.Linear;
            PlayerSettings.Android.forceInternetPermission = true;
            // The Mac's session endpoint (POST /start) is plain http on the home network.
            PlayerSettings.insecureHttpOption = InsecureHttpOption.AlwaysAllowed;
        }

        static void RenderPipeline()
        {
            Directory.CreateDirectory(SettingsDir);
            var pipelinePath = $"{SettingsDir}/QuestURP.asset";
            var pipeline = AssetDatabase.LoadAssetAtPath<UniversalRenderPipelineAsset>(pipelinePath);
            if (pipeline == null)
            {
                var renderer = ScriptableObject.CreateInstance<UniversalRendererData>();
                AssetDatabase.CreateAsset(renderer, $"{SettingsDir}/QuestRenderer.asset");
                pipeline = UniversalRenderPipelineAsset.Create(renderer);
                AssetDatabase.CreateAsset(pipeline, pipelinePath);
            }
            // Quest: MSAA instead of post-processing, no HDR, no camera textures. Grounding shadows come later.
            pipeline.msaaSampleCount = 4;
            pipeline.supportsHDR = false;
            pipeline.renderScale = 1f;
            pipeline.supportsCameraDepthTexture = false;
            pipeline.supportsCameraOpaqueTexture = false;
            EditorUtility.SetDirty(pipeline);

            GraphicsSettings.defaultRenderPipeline = pipeline;
            var current = QualitySettings.GetQualityLevel();
            for (var i = 0; i < QualitySettings.names.Length; i++)
            {
                QualitySettings.SetQualityLevel(i, false);
                QualitySettings.renderPipeline = pipeline;
            }
            QualitySettings.SetQualityLevel(current, false);
        }

        static void XR(BuildTargetGroup target)
        {
            if (!EditorBuildSettings.TryGetConfigObject(XRGeneralSettings.k_SettingsKey,
                    out XRGeneralSettingsPerBuildTarget perTarget) || perTarget == null)
            {
                Directory.CreateDirectory(XRDir);
                perTarget = ScriptableObject.CreateInstance<XRGeneralSettingsPerBuildTarget>();
                AssetDatabase.CreateAsset(perTarget, $"{XRDir}/XRGeneralSettingsPerBuildTarget.asset");
                EditorBuildSettings.AddConfigObject(XRGeneralSettings.k_SettingsKey, perTarget, true);
            }
            if (!perTarget.HasSettingsForBuildTarget(target))
                perTarget.CreateDefaultSettingsForBuildTarget(target);
            if (!perTarget.HasManagerSettingsForBuildTarget(target))
                perTarget.CreateDefaultManagerSettingsForBuildTarget(target);
            var settings = perTarget.SettingsForBuildTarget(target);
            settings.InitManagerOnStart = true;
            if (!XRPackageMetadataStore.AssignLoader(settings.Manager, "UnityEngine.XR.OpenXR.OpenXRLoader", target))
                throw new InvalidOperationException($"Could not assign OpenXR loader for {target}");
            EditorUtility.SetDirty(settings);

            UnityEditor.XR.OpenXR.Features.FeatureHelpers.RefreshFeatures(target);
            var openxr = OpenXRSettings.GetSettingsForBuildTargetGroup(target);
            openxr.renderMode = OpenXRSettings.RenderMode.SinglePassInstanced;  // Multiview on Quest
            // Unity's Meta Quest Support, Meta's own Meta XR feature, and Touch controllers.
            string[] wanted = { "MetaQuestFeature", "MetaXRFeature", "OculusTouchControllerProfile" };
            foreach (var feature in openxr.GetFeatures())
            {
                var type = feature.GetType().Name;
                if (wanted.Contains(type))
                    feature.enabled = true;
                Debug.Log($"[Silverhand] OpenXR feature {type} ({feature.name}): {(feature.enabled ? "on" : "off")}");
            }
            EditorUtility.SetDirty(openxr);
        }
    }
}
