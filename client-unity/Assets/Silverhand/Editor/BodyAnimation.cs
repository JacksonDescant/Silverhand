using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Silverhand.Protocol;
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
    /// 3. imports her conversation mocap, if it's been cut (BEAT: scripts/avatar/beat_segments.py, then
    ///    scripts/blender/beat_clips.py), as in-place Humanoid clips;
    /// 4. builds Body.controller: locomotion, sitting, leaning, turns and idle fidgets on the base layer; the
    ///    mocap on a full-body Stance layer while she stands (HumanoidBody crossfades its clips), with a QuietArms
    ///    layer that settles her arms (nearly all the way while she's quiet and between gestures); a Fingers layer that
    ///    keeps her hands relaxed (RelaxedHands); talking on an upper-body layer; her arm-clip gestures
    ///    (protocol/motions.yaml) on a right-arm Gestures layer, each run by its phases and aimed by IK from
    ///    HumanoidBody. A missing clip just leaves its state out.
    /// HumanoidBody (runtime) drives the parameters, layers and state names used here.
    /// </summary>
    public static class BodyAnimation
    {
        public const string AvatarDir = "Assets/Silverhand/Avatar/YBot";
        public const string AvatarModel = AvatarDir + "/YBot.fbx";
        public const string ClipDir = "Assets/Silverhand/Animations/Mixamo";
        public const string MocapDir = "Assets/Silverhand/Animations/BEAT";
        public const string FaceMocap = MocapDir + "/face.json";
        public const string ControllerPath = "Assets/Silverhand/Animations/Body.controller";
        const string MaskPath = "Assets/Silverhand/Animations/UpperBody.mask";
        const string ArmsMaskPath = "Assets/Silverhand/Animations/Arms.mask";
        const string RightArmMaskPath = "Assets/Silverhand/Animations/RightArm.mask";
        const string FingersMaskPath = "Assets/Silverhand/Animations/Fingers.mask";

        static readonly HashSet<string> Looping = new()
        {
            "idle_breathing", "walk", "sitting_idle", "lean_wall", "talking_1", "talking_2",
        };

        static IEnumerable<MotionSpec> ClipGestures => Motions.All.Values.Where(m => m.Source == MotionSource.Clip);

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
            ImportMocap();
        }

        /// <summary>Her BEAT conversation clips (talk_NN, calm_NN): real people's body language in conversation, for
        /// standing still. Skipped if they haven't been cut (docs/animations.md).</summary>
        static void ImportMocap()
        {
            var source = Path.GetFullPath(Path.Combine("Imports", "Mocap", "BEAT", "FBX"));
            var files = Directory.Exists(source) ? Directory.GetFiles(source, "*.fbx") : Array.Empty<string>();
            if (files.Length == 0)
            {
                Debug.Log($"[Silverhand] no conversation mocap at {source}: she stands with the Mixamo idle (docs/animations.md)");
                return;
            }
            Directory.CreateDirectory(MocapDir);
            var names = files.Select(Path.GetFileName).ToHashSet();
            foreach (var stale in Directory.GetFiles(MocapDir, "*.fbx").Where(f => !names.Contains(Path.GetFileName(f))))
                AssetDatabase.DeleteAsset(stale);
            foreach (var file in files)
                File.Copy(file, $"{MocapDir}/{Path.GetFileName(file)}", true);
            var face = Path.Combine(source, "..", "face.json");  // her face in each clip (FaceDriver)
            if (File.Exists(face))
                File.Copy(face, FaceMocap, true);
            AssetDatabase.Refresh();

            Avatar avatar = null;  // the first clip's skeleton; they all share it
            foreach (var path in names.OrderBy(n => n).Select(n => $"{MocapDir}/{n}"))
            {
                var importer = (ModelImporter)AssetImporter.GetAtPath(path);
                importer.animationType = ModelImporterAnimationType.Human;
                importer.avatarSetup = avatar == null ? ModelImporterAvatarSetup.CreateFromThisModel : ModelImporterAvatarSetup.CopyFromOther;
                importer.sourceAvatar = avatar;
                importer.importAnimation = true;
                var take = importer.defaultClipAnimations.First();
                take.name = Path.GetFileNameWithoutExtension(path);
                take.loopTime = false;  // HumanoidBody crossfades to another clip before one ends
                // In place: her sway and steps stay in the pose (Bake Into Pose), around where beat_segments.py
                // centred and faced each clip, so one clip crossfades into the next without moving her.
                take.lockRootRotation = true;
                take.keepOriginalOrientation = true;
                take.lockRootPositionXZ = true;
                take.keepOriginalPositionXZ = true;
                take.lockRootHeightY = true;
                take.heightFromFeet = true;
                take.keepOriginalPositionY = false;
                importer.clipAnimations = new[] { take };
                importer.SaveAndReimport();
                if (avatar != null)
                    continue;
                var auto = importer.humanDescription.human.Length;
                importer.humanDescription = MocapBones(importer.humanDescription);
                importer.SaveAndReimport();
                Debug.Log($"[Silverhand] mocap bones: {auto} auto-mapped, {importer.humanDescription.human.Length} by name");
                avatar = AssetDatabase.LoadAllAssetsAtPath(path).OfType<Avatar>().First();
                var map = importer.humanDescription.human.ToDictionary(h => h.humanName, h => h.boneName);
                Debug.Log($"[Silverhand] mocap skeleton: humanoid {(avatar.isHuman && avatar.isValid ? "valid" : "INVALID")}, {map.Count} bones; " +
                          string.Join(", ", new[] { "Chest", "UpperChest", "Neck", "LeftToes", "Left Thumb Proximal", "Left Index Proximal", "Left Index Distal" }
                              .Select(b => $"{b}={map.GetValueOrDefault(b, "(none)")}")));
            }
            Debug.Log($"[Silverhand] imported {names.Count} mocap clips");
        }

        /// <summary>The BEAT skeleton's humanoid bones by name. Unity's automatic mapping swaps her thumbs and index
        /// fingers, and leaves the top spine joint out (its bend would land in her neck). Unity calls the pinky the
        /// little finger (until 2026-10-22 they were mapped as "Pinky", which Unity ignores, so her little fingers
        /// never moved with the mocap).</summary>
        static HumanDescription MocapBones(HumanDescription description)
        {
            var bones = new Dictionary<string, string>
            {
                ["Hips"] = "Hips", ["Spine"] = "Spine", ["Chest"] = "Spine2", ["UpperChest"] = "Spine3", ["Neck"] = "Neck", ["Head"] = "Head",
            };
            foreach (var side in new[] { "Left", "Right" })
            {
                bones[$"{side}UpperLeg"] = $"{side}UpLeg";
                bones[$"{side}LowerLeg"] = $"{side}Leg";
                bones[$"{side}Foot"] = $"{side}Foot";
                bones[$"{side}Toes"] = $"{side}ToeBase";
                bones[$"{side}Shoulder"] = $"{side}Shoulder";
                bones[$"{side}UpperArm"] = $"{side}Arm";
                bones[$"{side}LowerArm"] = $"{side}ForeArm";
                bones[$"{side}Hand"] = $"{side}Hand";
                foreach (var (finger, beat) in new[] { ("Thumb", "Thumb"), ("Index", "Index"), ("Middle", "Middle"), ("Ring", "Ring"), ("Little", "Pinky") })
                    foreach (var (part, n) in new[] { ("Proximal", 1), ("Intermediate", 2), ("Distal", 3) })
                        bones[$"{side} {finger} {part}"] = $"{side}Hand{beat}{n}";
            }
            description.human = bones.Select(b => new HumanBone { humanName = b.Key, boneName = b.Value, limit = new HumanLimit { useDefaultValues = true } }).ToArray();
            return description;
        }

        /// <summary>The SMPL-X skeleton's humanoid bones by name (SAMP's mocap and the generated-gesture experiment's
        /// clips, scripts/blender/smplx_clips.py). Its jaw and eyes are left out: her face and gaze are her own.</summary>
        public static HumanDescription SmplxBones(HumanDescription description)
        {
            var bones = new Dictionary<string, string>
            {
                ["Hips"] = "pelvis", ["Spine"] = "spine1", ["Chest"] = "spine2", ["UpperChest"] = "spine3", ["Neck"] = "neck", ["Head"] = "head",
            };
            foreach (var side in new[] { "Left", "Right" })
            {
                var s = side.ToLowerInvariant();
                bones[$"{side}UpperLeg"] = $"{s}_hip";
                bones[$"{side}LowerLeg"] = $"{s}_knee";
                bones[$"{side}Foot"] = $"{s}_ankle";
                bones[$"{side}Toes"] = $"{s}_foot";
                bones[$"{side}Shoulder"] = $"{s}_collar";
                bones[$"{side}UpperArm"] = $"{s}_shoulder";
                bones[$"{side}LowerArm"] = $"{s}_elbow";
                bones[$"{side}Hand"] = $"{s}_wrist";
                foreach (var (finger, smplx) in new[] { ("Thumb", "thumb"), ("Index", "index"), ("Middle", "middle"), ("Ring", "ring"), ("Little", "pinky") })
                    foreach (var (part, n) in new[] { ("Proximal", 1), ("Intermediate", 2), ("Distal", 3) })
                        bones[$"{side} {finger} {part}"] = $"{s}_{smplx}{n}";
            }
            var valid = HumanTrait.BoneName.ToHashSet();
            var unknown = bones.Keys.Where(b => !valid.Contains(b)).ToList();
            if (unknown.Count > 0)
                throw new InvalidOperationException($"not Unity humanoid bones: {string.Join(", ", unknown)}");
            description.human = bones.Select(b => new HumanBone { humanName = b.Key, boneName = b.Value, limit = new HumanLimit { useDefaultValues = true } }).ToArray();
            return description;
        }

        static Dictionary<string, AnimationClip> Clips(string dir) =>
            !AssetDatabase.IsValidFolder(dir) ? new() : AssetDatabase.FindAssets("t:AnimationClip", new[] { dir })
                .Select(AssetDatabase.GUIDToAssetPath).Distinct()
                .SelectMany(AssetDatabase.LoadAllAssetsAtPath).OfType<AnimationClip>()
                .Where(c => !c.name.StartsWith("__preview__"))
                .GroupBy(c => c.name).ToDictionary(g => g.Key, g => g.First());

        public static void Build()
        {
            var clips = Clips(ClipDir);
            var mocap = Clips(MocapDir);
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
                         ("GestureSpeed", AnimatorControllerParameterType.Float),
                     })
                controller.AddParameter(name, type);
            controller.parameters = controller.parameters.Select(p =>
            {
                if (p.name is "WalkRate" or "GestureSpeed") p.defaultFloat = 1f;
                return p;
            }).ToArray();

            BaseLayer(controller, clips);
            StanceLayers(controller, clips, mocap);
            FingersLayer(controller, clips);
            var mask = UpperBodyMask();
            TalkingLayer(controller, clips, mask);
            // Wave and point are right-arm clips: her torso, head and other arm keep the mocap and her gaze. The hand's IK
            // is in the mask so a point can aim it.
            GestureLayer(controller, clips, Mask(RightArmMaskPath, part => part is AvatarMaskBodyPart.RightArm
                or AvatarMaskBodyPart.RightFingers or AvatarMaskBodyPart.RightHandIK));
            AssetDatabase.SaveAssets();
            Debug.Log($"[Silverhand] built {ControllerPath} from {clips.Count} clips: {string.Join(", ", clips.Keys.OrderBy(k => k))}; " +
                      $"{mocap.Count} mocap clips ({mocap.Keys.Count(k => k.StartsWith("talk_"))} talking, " +
                      $"{mocap.Keys.Count(k => k.StartsWith("calm_"))} calm); walk clip speed {WalkClipSpeed():F2} m/s");
            if (HerAvatar.Present)
                foreach (var clip in new[] { "idle_breathing", "calm_00", "talk_00" })
                    if (clips.TryGetValue(clip, out var c) || mocap.TryGetValue(clip, out c))
                        CheckOnHer(c);
        }

        /// <summary>Poses her with the clip's first frame and logs which way she faces and where her feet and head
        /// are, so a clip that would turn her round, sink her or float her shows up in the build log.</summary>
        static void CheckOnHer(AnimationClip clip)
        {
            var her = (GameObject)UnityEngine.Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(HerAvatar.Model));
            try
            {
                var animator = her.GetComponent<Animator>() ?? her.AddComponent<Animator>();
                animator.avatar = AssetDatabase.LoadAllAssetsAtPath(HerAvatar.Model).OfType<Avatar>().First();
                clip.SampleAnimation(her, 0f);
                var hips = animator.GetBoneTransform(HumanBodyBones.Hips);
                var chest = animator.GetBoneTransform(HumanBodyBones.Chest) ?? animator.GetBoneTransform(HumanBodyBones.Spine);
                var left = animator.GetBoneTransform(HumanBodyBones.LeftUpperArm).position;
                var right = animator.GetBoneTransform(HumanBodyBones.RightUpperArm).position;
                var facing = Vector3.Cross(Vector3.up, left - right).normalized;  // shoulders' normal, toward her front
                var feet = Mathf.Min(animator.GetBoneTransform(HumanBodyBones.LeftFoot).position.y, animator.GetBoneTransform(HumanBodyBones.RightFoot).position.y);
                Debug.Log($"[Silverhand] {clip.name} on her: faces ({facing.x:F2}, {facing.z:F2}), hips at ({hips.position.x:F2}, {hips.position.y:F2}, {hips.position.z:F2}), " +
                          $"chest {chest.position.y:F2} m, head {animator.GetBoneTransform(HumanBodyBones.Head).position.y:F2} m, ankles {feet:F2} m");
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(her);
            }
        }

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

        static void StanceLayers(AnimatorController controller, Dictionary<string, AnimationClip> clips, Dictionary<string, AnimationClip> mocap)
        {
            if (!mocap.ContainsKey("calm_00"))
                return;
            var index = AddMaskedLayer(controller, "Stance", null, 0f);  // HumanoidBody fades it in while she stands
            var layers = controller.layers;
            layers[index].iKPass = true;  // her gaze, on top of the mocap
            controller.layers = layers;
            var sm = controller.layers[index].stateMachine;
            foreach (var (name, clip) in mocap.OrderBy(kv => kv.Key))
            {
                var state = sm.AddState(name);
                state.motion = clip;
                state.iKOnFeet = true;  // feet where the mocap put them, not where retargeting drifts them
                if (name == "calm_00")
                    sm.defaultState = state;
            }

            // The speaker in the mocap holds her hands up in front of her nearly all the time, even in its calmest
            // stretches (`make quest-arms`): her arms settle toward the resting pose, nearly all the way while she's
            // quiet and between the gestures of what she says (HumanoidBody). Her fingers are the Fingers layer's.
            var arms = AddMaskedLayer(controller, "QuietArms", Mask(ArmsMaskPath, part => part is AvatarMaskBodyPart.LeftArm
                or AvatarMaskBodyPart.RightArm), 0f);
            var armsMachine = controller.layers[arms].stateMachine;
            var rest = armsMachine.AddState("Rest");
            rest.motion = clips["idle_breathing"];
            armsMachine.defaultState = rest;
        }

        /// <summary>Her fingers in a relaxed pose (RelaxedHands) over everything below it: the conversation mocap's
        /// finger capture splays and hyper-extends them. HumanoidBody sets how much (relaxedFingers); the Gestures layer
        /// above still shapes her right hand for a wave or a point.</summary>
        static void FingersLayer(AnimatorController controller, Dictionary<string, AnimationClip> clips)
        {
            var index = AddMaskedLayer(controller, "Fingers", Mask(FingersMaskPath, part => part is AvatarMaskBodyPart.LeftFingers
                or AvatarMaskBodyPart.RightFingers), 0.75f);
            var sm = controller.layers[index].stateMachine;
            var rest = sm.AddState("Relaxed");
            rest.motion = RelaxedHands();
            sm.defaultState = rest;
        }

        // A relaxed hand, as humanoid finger muscles (negative curls): fingers gently curled, a little more from index
        // to little finger, the thumb resting along the index finger. It was the Mixamo idle's hands, which retarget
        // onto her with the thumb's first joint at -1.8 and -2.6, far past its range: her thumbs folded flat into her
        // palms (2026-10-22).
        internal static readonly Dictionary<string, float> Relaxed = new()
        {
            ["Thumb.1 Stretched"] = -1.4f, ["Thumb.Spread"] = 0.3f, ["Thumb.2 Stretched"] = 0.3f, ["Thumb.3 Stretched"] = 0.4f,
            ["Index.1 Stretched"] = 0.1f, ["Index.Spread"] = -0.2f, ["Index.2 Stretched"] = 0f, ["Index.3 Stretched"] = 0.1f,
            ["Middle.1 Stretched"] = 0f, ["Middle.Spread"] = -0.2f, ["Middle.2 Stretched"] = -0.1f, ["Middle.3 Stretched"] = 0.05f,
            ["Ring.1 Stretched"] = -0.1f, ["Ring.Spread"] = -0.2f, ["Ring.2 Stretched"] = -0.15f, ["Ring.3 Stretched"] = 0f,
            ["Little.1 Stretched"] = -0.15f, ["Little.Spread"] = 0f, ["Little.2 Stretched"] = -0.2f, ["Little.3 Stretched"] = 0f,
        };

        public const string RelaxedHandsPath = "Assets/Silverhand/Animations/RelaxedHands.anim";

        /// <summary>Her relaxed hands as a one-pose humanoid clip (both hands alike), made fresh on every build.</summary>
        public static AnimationClip RelaxedHands()
        {
            var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(RelaxedHandsPath);
            if (clip == null)
            {
                clip = new AnimationClip();
                AssetDatabase.CreateAsset(clip, RelaxedHandsPath);
            }
            clip.ClearCurves();
            foreach (var side in new[] { "LeftHand", "RightHand" })
                foreach (var (muscle, value) in Relaxed)
                    AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve("", typeof(Animator), $"{side}.{muscle}"),
                        AnimationCurve.Constant(0f, 1f, value));
            var settings = AnimationUtility.GetAnimationClipSettings(clip);
            settings.loopTime = true;
            AnimationUtility.SetAnimationClipSettings(clip, settings);
            EditorUtility.SetDirty(clip);
            return clip;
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

        /// <summary>One state per arm-clip gesture, named after it. HumanoidBody crossfades into a state at its clip_start
        /// and drives GestureSpeed through its phases; the state goes back to Empty at clip_end.</summary>
        static void GestureLayer(AnimatorController controller, Dictionary<string, AnimationClip> clips, AvatarMask mask)
        {
            var index = AddMaskedLayer(controller, "Gestures", mask, 1f);  // before reading layers: it adds one
            var layers = controller.layers;
            layers[index].iKPass = true;  // HumanoidBody aims a point's hand
            controller.layers = layers;
            var sm = controller.layers[index].stateMachine;
            var empty = sm.AddState("Empty");
            sm.defaultState = empty;
            foreach (var gesture in ClipGestures)
            {
                if (!clips.TryGetValue(gesture.Clip, out var motion))
                    continue;
                var state = sm.AddState(gesture.Name);
                state.motion = motion;
                state.mirror = gesture.Mirror;  // Mixamo's point is a left arm; this layer is her right
                state.speedParameter = "GestureSpeed";
                state.speedParameterActive = true;
                var back = Transition(state, empty, 0.4f);
                back.hasExitTime = true;
                back.exitTime = gesture.ClipEnd;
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

        static AvatarMask UpperBodyMask() => Mask(MaskPath, part => part is AvatarMaskBodyPart.Body or AvatarMaskBodyPart.Head
            or AvatarMaskBodyPart.LeftArm or AvatarMaskBodyPart.RightArm or AvatarMaskBodyPart.LeftFingers
            or AvatarMaskBodyPart.RightFingers or AvatarMaskBodyPart.LeftHandIK or AvatarMaskBodyPart.RightHandIK);

        static AvatarMask Mask(string path, Func<AvatarMaskBodyPart, bool> active)
        {
            var mask = AssetDatabase.LoadAssetAtPath<AvatarMask>(path);
            if (mask == null)
            {
                mask = new AvatarMask();
                AssetDatabase.CreateAsset(mask, path);
            }
            foreach (AvatarMaskBodyPart part in Enum.GetValues(typeof(AvatarMaskBodyPart)))
                if (part != AvatarMaskBodyPart.LastBodyPart)
                    mask.SetHumanoidBodyPartActive(part, active(part));
            EditorUtility.SetDirty(mask);
            return mask;
        }
    }
}
