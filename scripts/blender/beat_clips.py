"""Turn her BEAT mocap clips into FBX animations for Unity (docs/animations.md).

    blender -b --factory-startup -P scripts/blender/beat_clips.py
    (after `uv run python -m scripts.avatar.beat_segments`, which writes the clips as BVH)

Reads client-unity/Imports/Mocap/BEAT/Clips/*.bvh (centimetres, 30 fps) and writes one armature-only FBX per clip
to client-unity/Imports/Mocap/BEAT/FBX/, in metres. Unity's importer (Editor/BodyAnimation.cs) makes them Humanoid
clips, which retarget onto her MetaHuman skeleton or the Y Bot stand-in.
"""

import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
BEAT = ROOT / "client-unity" / "Imports" / "Mocap" / "BEAT"


def log(message: str) -> None:
    print(f"[beat_clips] {message}", flush=True)


def convert(bvh: Path, fbx: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_anim.bvh(filepath=str(bvh), global_scale=0.01, frame_start=0, use_fps_scale=False,
                            update_scene_fps=True, update_scene_duration=True, rotate_mode="NATIVE",
                            axis_forward="-Z", axis_up="Y")
    armature = bpy.context.selected_objects[0]
    armature.name = "BEAT"
    start, end = (int(f) for f in armature.animation_data.action.frame_range)
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = start, end
    bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=True, object_types={"ARMATURE"},
                             apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL", axis_forward="-Z", axis_up="Y",
                             add_leaf_bones=False, use_armature_deform_only=False, bake_anim=True,
                             bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
                             bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True,
                             bake_anim_step=1.0, bake_anim_simplify_factor=0.0)
    log(f"{fbx.name}: {end - start + 1} frames at {bpy.context.scene.render.fps} fps")


def main() -> None:
    clips = sorted((BEAT / "Clips").glob("*.bvh"))
    if not clips:
        sys.exit("no clips: run `uv run python -m scripts.avatar.beat_segments` first")
    out = BEAT / "FBX"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.fbx"):
        old.unlink()
    for bvh in clips:
        convert(bvh, out / f"{bvh.stem}.fbx")
    log(f"wrote {len(clips)} clips to {out.relative_to(ROOT)}")


main()
