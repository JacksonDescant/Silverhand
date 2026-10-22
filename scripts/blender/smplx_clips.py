"""Turn SMPL-X motion (.npz: poses as 55 axis-angles a frame, trans) into armature-only FBX clips for Unity.

    blender -b --factory-startup -P scripts/blender/smplx_clips.py -- OUT_DIR MOTION.npz [...]

The skeleton is the SMPL-X armature in a SAMP clip (client-unity/Imports/Mocap/BEAT/SAMP/fbx/armchair.fbx, from the
SMPL-X Blender add-on): every bone's rest frame is the armature's, which is SMPL's (Y up, facing +Z, T-pose, flat
hands), so each joint's axis-angle goes straight onto its bone. The root moves by `trans`, relative to the first
frame. Used by the generated-gesture experiment (scripts/gesture_spike.py: StreamTalk's output); Unity makes the clips
Humanoid with Editor/BodyAnimation.cs's SmplxBones map, which retargets them onto her.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "client-unity" / "Imports" / "Mocap" / "BEAT" / "SAMP" / "fbx" / "armchair.fbx"
# smplx's joint order (the first 55 of smplx.joint_names.JOINT_NAMES), as SAMP's armature names them
JOINTS = (
    "pelvis left_hip right_hip spine1 left_knee right_knee spine2 left_ankle right_ankle spine3 left_foot right_foot "
    "neck left_collar right_collar head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist "
    "jaw left_eye_smplhf right_eye_smplhf"
).split() + [f"{side}_{finger}{n}" for side in ("left", "right") for finger in ("index", "middle", "pinky", "ring", "thumb")
             for n in (1, 2, 3)]


def log(message: str) -> None:
    print(f"[smplx_clips] {message}", flush=True)


def convert(motion: Path, fbx: Path) -> None:
    data = np.load(motion, allow_pickle=True)
    poses = data["poses"].reshape(len(data["poses"]), -1, 3)
    trans = data["trans"] - data["trans"][0]
    fps = int(data["mocap_frame_rate"]) if "mocap_frame_rate" in data.files else 30
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(TEMPLATE))
    for obj in [o for o in bpy.data.objects if o.type != "ARMATURE"]:
        bpy.data.objects.remove(obj)
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    armature.animation_data_clear()
    armature.name = "SMPLX"
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = fps, 1
    scene.frame_start, scene.frame_end = 0, len(poses) - 1
    bones = armature.pose.bones
    for bone in bones:
        bone.rotation_mode = "QUATERNION"
    for frame, pose in enumerate(poses):
        for name, aa in zip(JOINTS, pose):
            angle = float(np.linalg.norm(aa))
            bones[name].rotation_quaternion = Quaternion(Vector(aa / angle), angle) if angle > 1e-8 else Quaternion()
            bones[name].keyframe_insert("rotation_quaternion", frame=frame)
        bones["pelvis"].location = Vector(trans[frame])
        bones["pelvis"].keyframe_insert("location", frame=frame)
    bpy.ops.object.select_all(action="DESELECT")
    armature.select_set(True)
    bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=True, object_types={"ARMATURE"},
                             apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL", axis_forward="-Z", axis_up="Y",
                             add_leaf_bones=False, use_armature_deform_only=False, bake_anim=True,
                             bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
                             bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True,
                             bake_anim_step=1.0, bake_anim_simplify_factor=0.0)
    log(f"{fbx.name}: {len(poses)} frames at {fps} fps")


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) < 2:
        sys.exit("usage: blender -b --factory-startup -P scripts/blender/smplx_clips.py -- OUT_DIR MOTION.npz [...]")
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    for motion in map(Path, args[1:]):
        convert(motion, out / f"{motion.stem}.fbx")


main()
