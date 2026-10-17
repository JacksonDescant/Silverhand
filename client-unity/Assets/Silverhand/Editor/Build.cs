using System;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

namespace Silverhand.Editor
{
    /// <summary>
    /// Builds the Quest APK from the terminal (`make quest-build`) or the Silverhand menu.
    /// SILVERHAND_DEV=1 makes a development build (profiler, script debugging, more logging).
    /// </summary>
    public static class Build
    {
        public const string ApkPath = "Builds/silverhand.apk";

        [MenuItem("Silverhand/Build Quest APK")]
        public static void Quest()
        {
            var scenes = EditorBuildSettings.scenes.Where(s => s.enabled).Select(s => s.path).ToArray();
            if (scenes.Length == 0)
            {
                Fail("no scenes in Build Settings; run Silverhand > Create Main Scene first");
                return;
            }
            var dev = Environment.GetEnvironmentVariable("SILVERHAND_DEV") == "1";
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = scenes,
                locationPathName = ApkPath,
                target = BuildTarget.Android,
                options = dev ? BuildOptions.Development : BuildOptions.None,
            });
            var summary = report.summary;
            if (summary.result != BuildResult.Succeeded)
            {
                Fail($"build {summary.result}: {summary.totalErrors} errors");
                return;
            }
            Debug.Log($"[Silverhand] built {ApkPath} ({summary.totalSize / 1048576f:F1} MB) in {summary.totalTime.TotalSeconds:F0} s");
        }

        static void Fail(string message)
        {
            Debug.LogError($"[Silverhand] {message}");
            if (Application.isBatchMode)
                EditorApplication.Exit(1);
        }
    }
}
