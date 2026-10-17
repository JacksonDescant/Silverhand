using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

namespace Silverhand.Editor
{
    /// <summary>
    /// Her body's animation setup (`make quest-animations`):
    /// 1. copies the Mixamo downloads (docs/animations.md) from client-unity/Imports/Mixamo (or SILVERHAND_ANIMATIONS)
    ///    into Assets: YBot.fbx becomes the stand-in body, every other .fbx a clip. The drop folder sits outside
    ///    Assets so Unity doesn't import the raw files with default settings first;
    /// 2. imports them as Humanoid, with the clips retargeted from Y Bot's avatar and moved in place (the NavMesh
    ///    agent moves her, not the animation);
    /// 3. builds Body.controller: locomotion, sitting, leaning, turns and idle fidgets on the base layer, talking
    ///    and gestures on upper-body layers. A missing clip just leaves its state out.
    /// HumanoidBody (runtime) drives the parameters named here.
    /// </summary>
    public static class BodyAnimation
    {
        public const string AvatarDir = "Assets/Silverhand/Avatar/YBot";
        public const string AvatarModel = AvatarDir + "/YBot.fbx";
        public const string ClipDir = "Assets/Silverhand/Animations/Mixamo";
        public const string ControllerPath = "Assets/Silverhand/Animations/Body.controller";
        const string MaskPath = "Assets/Silverhand/Animations/UpperBody.mask";

        static readonly HashSet<string> Looping = new()
        {
            "idle_breathing", "walk", "sitting_idle", "lean_wall", "talking_1", "talking_2",
        };

        static Dictionary<string, string> Gestures => Silverhand.Body.HumanoidBody.GestureClips;

        // Mixamo names its Unity downloads "YBot@Clip Name.fbx". Its names (lowercase, no spaces or underscores)
        // -> the clip names this file and docs/animations.md use. Our own names pass through as they are.
        static readonly Dictionary<string, string> MixamoNames = new()
        {
            ["breathingidle"] = "idle_breathing", ["weightshift"] = "idle_weight_shift",
            ["lookingaround"] = "idle_look_around", ["walking"] = "walk",
            ["startwalking"] = "walk_start", ["femalestartwalking"] = "walk_start",
            ["stopwalking"] = "walk_stop", ["femalestopwalking"] = "walk_stop",
            ["leftturn"] = "turn_left", ["leftturn90"] = "turn_left", ["rightturn"] = "turn_right", ["rightturn90"] = "turn_right",
            ["standtosit"] = "stand_to_sit", ["sitting"] = "sitting_idle", ["sittingidle"] = "sitting_idle",
            ["sittostand"] = "sit_to_stand", ["leaning"] = "lean_wall",
            ["headnodyes"] = "nod", ["thoughtfulheadnod"] = "nod", ["shakingheadno"] = "shake_head",
            ["shrugging"] = "shrug", ["waving"] = "wave", ["pointing"] = "point", ["pointingforward"] = "point",
            ["laughing"] = "laugh", ["talking"] = "talking_1",
            ["sittingtalking"] = "talking_2",  // her upper body when she talks seated (HumanoidBody.Talk)
        };

        static string ClipName(string fileName)
        {
            var stem = Path.GetFileNameWithoutExtension(fileName);
            var at = stem.IndexOf('@');
            if (at >= 0)
                stem = stem[(at + 1)..];
            var key = new string(stem.ToLowerInvariant().Where(char.IsLetterOrDigit).ToArray());
            return MixamoNames.TryGetValue(key, out var clip) ? clip : stem.ToLowerInvariant().Replace(' ', '_');
        }

        [MenuItem("Silverhand/Import Mixamo Animations")]
        public static void ImportAndBuild()
        {
            Import();
            Build();
        }

        public static void Import()
        {
            var source = Environment.GetEnvironmentVariable("SILVERHAND_ANIMATIONS");
            if (string.IsNullOrEmpty(source))
                source = Path.GetFullPath(Path.Combine("Imports", "Mixamo"));  // relative to client-unity/
            if (!Directory.Exists(source))
                throw new DirectoryNotFoundException($"no Mixamo downloads at {source} (docs/animations.md)");

            Directory.CreateDirectory(AvatarDir);
            Directory.CreateDirectory(ClipDir);
            foreach (var file in Directory.GetFiles(source, "*.fbx"))
            {
                var name = Path.GetFileName(file);
                var target = name.Equals("YBot.fbx", StringComparison.OrdinalIgnoreCase) ? AvatarModel : $"{ClipDir}/{ClipName(name)}.fbx";
                File.Copy(file, target, true);
            }
            AssetDatabase.Refresh();

            var model = (ModelImporter)AssetImporter.GetAtPath(AvatarModel)
                        ?? throw new FileNotFoundException("YBot.fbx is missing from the downloads (docs/animations.md)");
            model.animationType = ModelImporterAnimationType.Human;
            model.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
            model.importAnimation = false;
            model.SaveAndReimport();
            var avatar = AssetDatabase.LoadAllAssetsAtPath(AvatarModel).OfType<Avatar>().First();

            foreach (var path in AssetDatabase.FindAssets("t:Model", new[] { ClipDir }).Select(AssetDatabase.GUIDToAssetPath))
            {
                var importer = (ModelImporter)AssetImporter.GetAtPath(path);
                var name = Path.GetFileNameWithoutExtension(path);
                importer.animationType = ModelImporterAnimationType.Human;
                importer.avatarSetup = ModelImporterAvatarSetup.CopyFromOther;
                importer.sourceAvatar = avatar;
                importer.importAnimation = true;
                var take = importer.defaultClipAnimations.FirstOrDefault();
                if (take == null)
                {
                    Debug.LogWarning($"[Silverhand] {path} has no animation");
                    continue;
                }
                take.name = name;
                take.loopTime = Looping.Contains(name);
                var sitting = name is "stand_to_sit" or "sitting_idle" or "sit_to_stand";
                // The clip's own travel and turning are extracted as root motion, and the Animator discards root
                // motion (applyRootMotion off), so only the NavMesh agent and HumanoidBody move and turn her.
                // Baking it into the pose instead made the walk drift ahead in a straight line and snap back at
                // every loop (first humanoid session). Sitting keeps its baked motion: it sat right.
                take.lockRootRotation = sitting;
                take.lockRootPositionXZ = sitting;
                take.lockRootHeightY = true;
                take.keepOriginalOrientation = true;
                take.keepOriginalPositionY = sitting;
                take.heightFromFeet = !sitting;
                take.keepOriginalPositionXZ = false;
                importer.clipAnimations = new[] { take };
                importer.SaveAndReimport();
            }
            Debug.Log($"[Silverhand] imported Y Bot and {AssetDatabase.FindAssets("t:Model", new[] { ClipDir }).Length} clips");
        }

        public static void Build()
        {
            var clips = AssetDatabase.FindAssets("t:AnimationClip", new[] { ClipDir })
                .Select(AssetDatabase.GUIDToAssetPath).Distinct()
                .SelectMany(AssetDatabase.LoadAllAssetsAtPath).OfType<AnimationClip>()
                .Where(c => !c.name.StartsWith("__preview__"))
                .GroupBy(c => c.name).ToDictionary(g => g.Key, g => g.First());
            if (!clips.ContainsKey("idle_breathing") || !clips.ContainsKey("walk"))
                throw new InvalidOperationException("Body.controller needs at least idle_breathing and walk (docs/animations.md)");

            AssetDatabase.DeleteAsset(ControllerPath);
            var controller = AnimatorController.CreateAnimatorControllerAtPath(ControllerPath);
            foreach (var (name, type) in new[]
                     {
                         ("Speed", AnimatorControllerParameterType.Float), ("WalkRate", AnimatorControllerParameterType.Float),
                         ("Sitting", AnimatorControllerParameterType.Bool), ("Leaning", AnimatorControllerParameterType.Bool),
                         ("TalkVariant", AnimatorControllerParameterType.Float), ("FidgetIndex", AnimatorControllerParameterType.Int),
                         ("Fidget", AnimatorControllerParameterType.Trigger), ("TurnLeft", AnimatorControllerParameterType.Trigger),
                         ("TurnRight", AnimatorControllerParameterType.Trigger),
                     })
                controller.AddParameter(name, type);
            foreach (var trigger in Gestures.Values.Distinct())
                controller.AddParameter(GestureTrigger(trigger), AnimatorControllerParameterType.Trigger);
            controller.parameters = controller.parameters.Select(p =>
            {
                if (p.name == "WalkRate") p.defaultFloat = 1f;
                return p;
            }).ToArray();

            BaseLayer(controller, clips);
            var mask = UpperBodyMask();
            TalkingLayer(controller, clips, mask);
            GestureLayer(controller, clips, mask);
            AssetDatabase.SaveAssets();
            Debug.Log($"[Silverhand] built {ControllerPath} from {clips.Count} clips: {string.Join(", ", clips.Keys.OrderBy(k => k))}; " +
                      $"walk clip speed {WalkClipSpeed():F2} m/s");
        }

        public static string GestureTrigger(string clip) => "G_" + clip;

        /// <summary>How fast the walk clip travels (m/s, from its extracted root motion), so HumanoidBody can play it
        /// at the speed she's actually moving and her feet don't slide. 0 if the clip was downloaded in place.</summary>
        public static float WalkClipSpeed()
        {
            var walk = AssetDatabase.LoadAllAssetsAtPath($"{ClipDir}/walk.fbx").OfType<AnimationClip>()
                .FirstOrDefault(c => !c.name.StartsWith("__preview__"));
            return walk != null ? new Vector3(walk.averageSpeed.x, 0f, walk.averageSpeed.z).magnitude : 0f;
        }

        static void BaseLayer(AnimatorController controller, Dictionary<string, AnimationClip> clips)
        {
            var layers = controller.layers;  // a copy: edit, then assign back
            layers[0].iKPass = true;  // HumanoidBody aims her head and eyes in OnAnimatorIK
            controller.layers = layers;
            var sm = controller.layers[0].stateMachine;

            var locomotion = controller.CreateBlendTreeInController("Locomotion", out var tree, 0);
            tree.blendParameter = "Speed";
            tree.useAutomaticThresholds = false;
            tree.AddChild(clips["idle_breathing"], 0f);
            tree.AddChild(clips["walk"], 1f);
            locomotion.speedParameter = "WalkRate";
            locomotion.speedParameterActive = true;
            sm.defaultState = locomotion;

            Returning(sm, locomotion, clips, "idle_weight_shift", "Fidget", ("FidgetIndex", 0));
            Returning(sm, locomotion, clips, "idle_look_around", "Fidget", ("FidgetIndex", 1));
            Returning(sm, locomotion, clips, "turn_left", "TurnLeft");
            Returning(sm, locomotion, clips, "turn_right", "TurnRight");

            if (clips.TryGetValue("stand_to_sit", out var sitDown) && clips.TryGetValue("sitting_idle", out var seated))
            {
                var down = sm.AddState("SitDown");
                down.motion = sitDown;
                var sitting = sm.AddState("Sitting");
                sitting.motion = seated;
                Transition(locomotion, down, 0.15f).AddCondition(AnimatorConditionMode.If, 0, "Sitting");
                var settle = Transition(down, sitting, 0.2f);
                settle.hasExitTime = true;
                settle.exitTime = 0.9f;
                var upTarget = locomotion;
                if (clips.TryGetValue("sit_to_stand", out var standUp))
                {
                    var up = sm.AddState("StandUp");
                    up.motion = standUp;
                    var done = Transition(up, locomotion, 0.2f);
                    done.hasExitTime = true;
                    done.exitTime = 0.9f;
                    upTarget = up;
                }
                Transition(sitting, upTarget, 0.2f).AddCondition(AnimatorConditionMode.IfNot, 0, "Sitting");
            }
            if (clips.TryGetValue("lean_wall", out var lean))
            {
                var leaning = sm.AddState("Leaning");
                leaning.motion = lean;
                Transition(locomotion, leaning, 0.4f).AddCondition(AnimatorConditionMode.If, 0, "Leaning");
                Transition(leaning, locomotion, 0.4f).AddCondition(AnimatorConditionMode.IfNot, 0, "Leaning");
            }
        }

        static void Returning(AnimatorStateMachine sm, AnimatorState home, Dictionary<string, AnimationClip> clips,
            string clip, string trigger, (string name, int value)? index = null)
        {
            if (!clips.TryGetValue(clip, out var motion))
                return;
            var state = sm.AddState(clip);
            state.motion = motion;
            var go = Transition(home, state, 0.25f);
            go.AddCondition(AnimatorConditionMode.If, 0, trigger);
            if (index is { } i)
                go.AddCondition(AnimatorConditionMode.Equals, i.value, i.name);
            var back = Transition(state, home, 0.3f);
            back.hasExitTime = true;
            back.exitTime = 0.85f;
        }

        static void TalkingLayer(AnimatorController controller, Dictionary<string, AnimationClip> clips, AvatarMask mask)
        {
            if (!clips.ContainsKey("talking_1"))
                return;
            var index = AddMaskedLayer(controller, "Talking", mask, 0f);  // HumanoidBody sets its weight from her voice
            var talk = controller.CreateBlendTreeInController("Talk", out var tree, index);
            tree.blendParameter = "TalkVariant";
            tree.useAutomaticThresholds = false;
            tree.AddChild(clips["talking_1"], 0f);
            tree.AddChild(clips.GetValueOrDefault("talking_2", clips["talking_1"]), 1f);
            controller.layers[index].stateMachine.defaultState = talk;
        }

        static void GestureLayer(AnimatorController controller, Dictionary<string, AnimationClip> clips, AvatarMask mask)
        {
            var index = AddMaskedLayer(controller, "Gestures", mask, 1f);  // before reading layers: it adds one
            var sm = controller.layers[index].stateMachine;
            var empty = sm.AddState("Empty");
            sm.defaultState = empty;
            foreach (var clip in Gestures.Values.Distinct())
            {
                if (!clips.TryGetValue(clip, out var motion))
                    continue;
                var state = sm.AddState(clip);
                state.motion = motion;
                var go = sm.AddAnyStateTransition(state);
                go.duration = 0.2f;
                go.canTransitionToSelf = false;
                go.AddCondition(AnimatorConditionMode.If, 0, GestureTrigger(clip));
                var back = Transition(state, empty, 0.35f);
                back.hasExitTime = true;
                back.exitTime = 0.85f;
            }
        }

        static int AddMaskedLayer(AnimatorController controller, string name, AvatarMask mask, float weight)
        {
            controller.AddLayer(name);
            var layers = controller.layers;  // a copy: edit, then assign back
            var layer = layers[^1];
            layer.avatarMask = mask;
            layer.defaultWeight = weight;
            layer.blendingMode = AnimatorLayerBlendingMode.Override;
            controller.layers = layers;
            return layers.Length - 1;
        }

        static AnimatorStateTransition Transition(AnimatorState from, AnimatorState to, float duration)
        {
            var t = from.AddTransition(to);
            t.duration = duration;
            t.hasExitTime = false;
            return t;
        }

        static AvatarMask UpperBodyMask()
        {
            var mask = AssetDatabase.LoadAssetAtPath<AvatarMask>(MaskPath);
            if (mask == null)
            {
                mask = new AvatarMask();
                AssetDatabase.CreateAsset(mask, MaskPath);
            }
            foreach (AvatarMaskBodyPart part in Enum.GetValues(typeof(AvatarMaskBodyPart)))
            {
                if (part == AvatarMaskBodyPart.LastBodyPart)
                    continue;
                var upper = part is AvatarMaskBodyPart.Body or AvatarMaskBodyPart.Head or AvatarMaskBodyPart.LeftArm
                    or AvatarMaskBodyPart.RightArm or AvatarMaskBodyPart.LeftFingers or AvatarMaskBodyPart.RightFingers
                    or AvatarMaskBodyPart.LeftHandIK or AvatarMaskBodyPart.RightHandIK;
                mask.SetHumanoidBodyPartActive(part, upper);
            }
            EditorUtility.SetDirty(mask);
            return mask;
        }
    }
}
