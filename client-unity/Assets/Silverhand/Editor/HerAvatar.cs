using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace Silverhand.Editor
{
    /// <summary>
    /// Imports her MetaHuman avatar (`make quest-her`): Her.fbx from scripts/blender/build_avatar.py and the textures
    /// from scripts/avatar/prepare_textures.py (docs/avatar-pipeline.md). Sets the FBX up as a Humanoid with her face
    /// shapes, builds one URP Lit material per part (hair, brows and lashes alpha-clipped and two-sided), and maps
    /// them onto the model. SceneBuilder uses her instead of the Y Bot stand-in once this has run.
    /// </summary>
    public static class HerAvatar
    {
        public const string Dir = "Assets/Silverhand/Avatar/Her";
        public const string Model = Dir + "/Her.fbx";
        const string Textures = Dir + "/Textures";
        const string Materials = Dir + "/Materials";

        struct Part
        {
            public string BaseMap, Normal, MetallicSmoothness;
            public Color Color;
            public float Smoothness;
            public float Cutoff;  // > 0: alpha-clipped and two-sided
        }

        static readonly Dictionary<string, Part> Parts = new()
        {
            ["Skin_Face"] = new Part { BaseMap = "Her_Face_BaseColor", Normal = "Her_Face_Normal", MetallicSmoothness = "Her_Face_MetallicSmoothness", Color = Color.white, Smoothness = 1f },
            ["Skin_Body"] = new Part { BaseMap = "Her_Body_BaseColor", Normal = "Her_Body_Normal", Color = Color.white, Smoothness = 0.38f },
            ["Eye_L"] = new Part { BaseMap = "Her_Eyes_BaseColor", Normal = "Her_Eyes_Normal", Color = Color.white, Smoothness = 0.92f },
            ["Eye_R"] = new Part { BaseMap = "Her_Eyes_BaseColor", Normal = "Her_Eyes_Normal", Color = Color.white, Smoothness = 0.92f },
            ["Teeth"] = new Part { BaseMap = "Her_Teeth_BaseColor", Normal = "Her_Teeth_Normal", Color = Color.white, Smoothness = 0.6f },
            ["Eyelashes"] = new Part { BaseMap = "Her_Eyelashes_BaseColor", Color = Color.white, Smoothness = 0.2f, Cutoff = 0.3f },
            ["Hair"] = new Part { BaseMap = "Her_Hair_BaseColor", Color = Color.white, Smoothness = 0.45f, Cutoff = 0.4f },
            ["Brows"] = new Part { BaseMap = "Her_Brows_BaseColor", Color = Color.white, Smoothness = 0.25f, Cutoff = 0.3f },
            ["Shirt"] = new Part { Color = new Color(0.92f, 0.92f, 0.9f), Smoothness = 0.2f },
            ["Shorts"] = new Part { Color = new Color(0.86f, 0.86f, 0.84f), Smoothness = 0.2f },
        };

        public static bool Present => File.Exists(Model);

        [MenuItem("Silverhand/Import Her Avatar")]
        public static void Import()
        {
            if (!Present)
                throw new FileNotFoundException($"{Model} is missing: run scripts/blender/build_avatar.py");
            AssetDatabase.Refresh();
            ConfigureTextures();
            var materials = BuildMaterials();

            var importer = (ModelImporter)AssetImporter.GetAtPath(Model);
            importer.animationType = ModelImporterAnimationType.Human;
            importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
            importer.importAnimation = false;
            importer.importBlendShapes = true;
            importer.importBlendShapeNormals = ModelImporterNormals.Calculate;
            importer.materialImportMode = ModelImporterMaterialImportMode.ImportStandard;
            foreach (var (name, material) in materials)
                importer.AddRemap(new AssetImporter.SourceAssetIdentifier(typeof(Material), name), material);
            importer.SaveAndReimport();

            var avatar = AssetDatabase.LoadAllAssetsAtPath(Model).OfType<Avatar>().FirstOrDefault();
            var description = importer.humanDescription;
            var map = description.human.ToDictionary(h => h.humanName, h => h.boneName);
            string Bone(string human) => map.TryGetValue(human, out var b) ? b : "(none)";
            Debug.Log($"[Silverhand] Her: humanoid {(avatar != null && avatar.isHuman && avatar.isValid ? "valid" : "INVALID")}, " +
                      $"{map.Count} bones mapped; hips {Bone("Hips")}, head {Bone("Head")}, eyes {Bone("LeftEye")}/{Bone("RightEye")}, " +
                      $"jaw {Bone("Jaw")}");
            var mesh = AssetDatabase.LoadAllAssetsAtPath(Model).OfType<Mesh>().FirstOrDefault();
            if (mesh != null)
                Debug.Log($"[Silverhand] Her mesh: {mesh.vertexCount} vertices, {mesh.triangles.Length / 3} triangles, " +
                          $"{mesh.blendShapeCount} face shapes, {mesh.subMeshCount} parts, bounds {mesh.bounds.size}");
        }

        static void ConfigureTextures()
        {
            foreach (var guid in AssetDatabase.FindAssets("t:Texture2D", new[] { Textures }))
            {
                var path = AssetDatabase.GUIDToAssetPath(guid);
                var importer = (TextureImporter)AssetImporter.GetAtPath(path);
                var name = Path.GetFileNameWithoutExtension(path);
                importer.textureType = name.EndsWith("_Normal") ? TextureImporterType.NormalMap : TextureImporterType.Default;
                importer.sRGBTexture = name.EndsWith("_BaseColor");
                importer.alphaSource = name.EndsWith("_BaseColor") && (name.Contains("Hair") || name.Contains("Brows") || name.Contains("Eyelashes"))
                    || name.EndsWith("_MetallicSmoothness") ? TextureImporterAlphaSource.FromInput : TextureImporterAlphaSource.None;
                importer.alphaIsTransparency = false;
                importer.mipmapEnabled = true;
                // Alpha-clipped strands (hair, brows, lashes): smaller mips average thin strands into near-transparency
                // and the clip then erases them; preserving coverage keeps the same share of texels above the cutoff.
                var cutoff = Parts.Values.FirstOrDefault(p => p.BaseMap == name).Cutoff;
                importer.mipMapsPreserveCoverage = cutoff > 0f;
                importer.alphaTestReferenceValue = cutoff > 0f ? cutoff : 0.5f;
                importer.maxTextureSize = 2048;
                importer.SetPlatformTextureSettings(new TextureImporterPlatformSettings
                {
                    name = "Android", overridden = true, maxTextureSize = 2048,
                    format = TextureImporterFormat.ASTC_6x6, compressionQuality = 50,
                });
                importer.SaveAndReimport();
            }
        }

        static Dictionary<string, Material> BuildMaterials()
        {
            Directory.CreateDirectory(Materials);
            var lit = Shader.Find("Universal Render Pipeline/Lit");
            var result = new Dictionary<string, Material>();
            foreach (var (name, part) in Parts)
            {
                var path = $"{Materials}/{name}.mat";
                var m = AssetDatabase.LoadAssetAtPath<Material>(path);
                if (m == null)
                {
                    m = new Material(lit);
                    AssetDatabase.CreateAsset(m, path);
                }
                m.shader = lit;
                m.SetColor("_BaseColor", part.Color);
                m.SetTexture("_BaseMap", Load(part.BaseMap));
                m.SetFloat("_Metallic", 0f);
                m.SetFloat("_Smoothness", part.Smoothness);
                Keyword(m, "_NORMALMAP", part.Normal != null);
                m.SetTexture("_BumpMap", Load(part.Normal));
                m.SetFloat("_BumpScale", 1f);
                Keyword(m, "_METALLICSPECGLOSSMAP", part.MetallicSmoothness != null);
                m.SetTexture("_MetallicGlossMap", Load(part.MetallicSmoothness));
                m.SetFloat("_SmoothnessTextureChannel", 0f);  // smoothness from the metallic map's alpha
                var clipped = part.Cutoff > 0f;
                m.SetFloat("_AlphaClip", clipped ? 1f : 0f);
                m.SetFloat("_Cutoff", part.Cutoff);
                Keyword(m, "_ALPHATEST_ON", clipped);
                m.SetFloat("_Cull", clipped ? (float)CullMode.Off : (float)CullMode.Back);
                m.renderQueue = clipped ? (int)RenderQueue.AlphaTest : (int)RenderQueue.Geometry;
                m.SetOverrideTag("RenderType", clipped ? "TransparentCutout" : "Opaque");
                EditorUtility.SetDirty(m);
                result[name] = m;
            }
            AssetDatabase.SaveAssets();
            return result;
        }

        static Texture2D Load(string name) =>
            name == null ? null : AssetDatabase.LoadAssetAtPath<Texture2D>($"{Textures}/{name}.png");

        static void Keyword(Material m, string keyword, bool on)
        {
            if (on) m.EnableKeyword(keyword);
            else m.DisableKeyword(keyword);
        }
    }
}
