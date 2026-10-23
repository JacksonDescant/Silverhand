using System;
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
    /// shapes, builds one material per part (URP Lit; hair and brows on Shaders/HairCards.shader, lashes
    /// alpha-clipped and two-sided), and maps them onto the model. SceneBuilder uses her instead of the Y Bot stand-in once this has run.
    /// </summary>
    public static class HerAvatar
    {
        public const string Dir = "Assets/Silverhand/Avatar/Her";
        public const string Model = Dir + "/Her.fbx";
        const string Textures = Dir + "/Textures";
        const string Materials = Dir + "/Materials";

        struct Part
        {
            public string BaseMap, Normal, MetallicSmoothness, Occlusion;
            public Color Color;
            public float Smoothness;
            public float Cutoff;  // > 0: alpha-clipped and two-sided
            public Strands Strands;  // non-null: hair cards (Silverhand/Hair Cards)
        }

        class Strands
        {
            public Color Root, Tip;
            public float RootShade = 0.45f, Highlight = 1f;
        }

        static readonly Dictionary<string, Part> Parts = new()
        {
            ["Skin_Face"] = new Part { BaseMap = "Her_Face_BaseColor", Normal = "Her_Face_Normal", MetallicSmoothness = "Her_Face_MetallicSmoothness", Color = Color.white, Smoothness = 1f },
            ["Skin_Body"] = new Part { BaseMap = "Her_Body_BaseColor", Normal = "Her_Body_Normal", Color = Color.white, Smoothness = 0.38f },
            ["Eye_L"] = new Part { BaseMap = "Her_Eyes_BaseColor", Normal = "Her_Eyes_Normal", Color = Color.white, Smoothness = 0.92f },
            ["Eye_R"] = new Part { BaseMap = "Her_Eyes_BaseColor", Normal = "Her_Eyes_Normal", Color = Color.white, Smoothness = 0.92f },
            ["Teeth"] = new Part { BaseMap = "Her_Teeth_BaseColor", Normal = "Her_Teeth_Normal", Color = Color.white, Smoothness = 0.6f },
            ["Eyelashes"] = new Part { BaseMap = "Her_Eyelashes_BaseColor", Color = Color.white, Smoothness = 0.2f, Cutoff = 0.3f },
            ["Hair"] = new Part
            {
                BaseMap = "Her_Hair_Cards", Cutoff = 0.4f,
                Strands = new Strands { Root = new Color(0.05f, 0.036f, 0.028f), Tip = new Color(0.12f, 0.085f, 0.066f) },  // dark brown
            },
            ["Brows"] = new Part
            {
                BaseMap = "Her_Brows_Cards", Cutoff = 0.3f,  // brows lie on her skin: little shading, little sheen
                Strands = new Strands { Root = new Color(0.13f, 0.095f, 0.075f), Tip = new Color(0.19f, 0.14f, 0.11f), RootShade = 0.8f, Highlight = 0.3f },
            },
            // Cotton jersey: matte. Their colours, folds, seams and grain are in the maps (scripts/blender/bake_clothes.py,
            // then prepare_textures.py).
            ["Shirt"] = new Part { BaseMap = "Her_Shirt_BaseColor", Normal = "Her_Shirt_Normal", Occlusion = "Her_Shirt_Occlusion", Color = Color.white, Smoothness = 0.15f },
            ["Shorts"] = new Part { BaseMap = "Her_Shorts_BaseColor", Normal = "Her_Shorts_Normal", Occlusion = "Her_Shorts_Occlusion", Color = Color.white, Smoothness = 0.15f },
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
            // Blender's normals, for her face and its shapes. Unity's own calculation welds points that share a
            // position, and her eyelids, nostrils and lips fold back onto themselves there: averaged with the
            // fold, those normals came out wrong, and every shape carried the error as blue blotches round her
            // eyes, nose and lips (LOD0 face, 2026-10-17).
            importer.importNormals = ModelImporterNormals.Import;
            importer.importBlendShapeNormals = ModelImporterNormals.Import;
            importer.importTangents = ModelImporterTangents.CalculateMikk;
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
                importer.alphaSource = name.EndsWith("_BaseColor") && name.Contains("Eyelashes") || name.EndsWith("_Cards")
                    || name.EndsWith("_MetallicSmoothness") ? TextureImporterAlphaSource.FromInput : TextureImporterAlphaSource.None;
                importer.alphaIsTransparency = false;
                importer.mipmapEnabled = true;
                // Alpha-clipped strands (hair, brows, lashes): smaller mips average thin strands into near-transparency
                // and the clip then erases them; preserving coverage keeps the same share of texels above the cutoff.
                var cutoff = Parts.Values.FirstOrDefault(p => p.BaseMap == name).Cutoff;
                importer.mipMapsPreserveCoverage = cutoff > 0f;
                importer.alphaTestReferenceValue = cutoff > 0f ? cutoff : 0.5f;
                importer.maxTextureSize = 2048;
                // Her face and body maps at ASTC 4x4 (8 bits a texel, near the source): the headset had memory and GPU
                // to spare, and her skin is what you look at. Her hair's per-strand data too, or 6x6 blocks smear it
                // across strands, and her clothes' normals, whose seams are a few texels wide. The rest at 6x6.
                var clothes = name.StartsWith("Her_Shirt_") || name.StartsWith("Her_Shorts_");
                var skin = name.StartsWith("Her_Face_") || name.StartsWith("Her_Body_") || name.EndsWith("_Cards")
                    || clothes && name.EndsWith("_Normal");
                importer.SetPlatformTextureSettings(new TextureImporterPlatformSettings
                {
                    name = "Android", overridden = true, maxTextureSize = 2048,
                    format = skin ? TextureImporterFormat.ASTC_4x4 : TextureImporterFormat.ASTC_6x6, compressionQuality = 50,
                });
                importer.SaveAndReimport();
            }
        }

        static Dictionary<string, Material> BuildMaterials()
        {
            Directory.CreateDirectory(Materials);
            var lit = Shader.Find("Universal Render Pipeline/Lit");
            var hair = Shader.Find("Silverhand/Hair Cards") ?? throw new InvalidOperationException("Shaders/HairCards.shader didn't compile");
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
                if (part.Strands is { } strands)
                {
                    m.shader = hair;
                    m.shaderKeywords = Array.Empty<string>();
                    m.SetTexture("_BaseMap", Load(part.BaseMap));
                    m.SetFloat("_Cutoff", part.Cutoff);
                    m.SetColor("_RootColor", strands.Root);
                    m.SetColor("_TipColor", strands.Tip);
                    m.SetFloat("_RootShade", strands.RootShade);
                    m.SetColor("_SpecColor1", new Color(0.24f, 0.23f, 0.22f) * strands.Highlight);
                    m.SetColor("_SpecColor2", new Color(0.18f, 0.12f, 0.085f) * strands.Highlight);
                    m.renderQueue = (int)RenderQueue.AlphaTest;
                    EditorUtility.SetDirty(m);
                    result[name] = m;
                    continue;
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
                Keyword(m, "_OCCLUSIONMAP", part.Occlusion != null);
                m.SetTexture("_OcclusionMap", Load(part.Occlusion));
                m.SetFloat("_OcclusionStrength", 1f);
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
