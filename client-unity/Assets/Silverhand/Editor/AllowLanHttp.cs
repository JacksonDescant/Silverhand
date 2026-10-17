using System.IO;
using System.Xml;
using UnityEditor.Android;

namespace Silverhand.Editor
{
    /// <summary>
    /// Lets the app talk plain http to the Mac on the home network (POST /start). Android blocks cleartext by
    /// default, and Unity's "allow http" setting doesn't add the manifest flag on its own, so it's added to the
    /// generated Gradle project's manifests here.
    /// </summary>
    public class AllowLanHttp : IPostGenerateGradleAndroidProject
    {
        const string AndroidNs = "http://schemas.android.com/apk/res/android";

        public int callbackOrder => 1000;  // after Meta's manifest processing

        public void OnPostGenerateGradleAndroidProject(string unityLibraryPath)
        {
            foreach (var module in new[] { unityLibraryPath, Path.Combine(unityLibraryPath, "..", "launcher") })
            {
                var manifest = Path.Combine(module, "src", "main", "AndroidManifest.xml");
                if (!File.Exists(manifest))
                    continue;
                var doc = new XmlDocument();
                doc.Load(manifest);
                if (doc.SelectSingleNode("/manifest/application") is XmlElement application)
                {
                    application.SetAttribute("usesCleartextTraffic", AndroidNs, "true");
                    doc.Save(manifest);
                }
            }
        }
    }
}
