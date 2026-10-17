"""Print what an FBX holds: meshes (vertices, triangles, materials, shape keys), armatures (bones) and textures.

    blender -b --factory-startup -P scripts/blender/inspect_fbx.py -- path/to/file.fbx

Used to check MetaHuman exports before the avatar pipeline (docs/avatar-pipeline.md) touches them.
"""

import sys
from collections import Counter

import bpy

path = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=path, use_custom_props=False)

print(f"\n== {path}")
for obj in sorted(bpy.data.objects, key=lambda o: (o.type, o.name)):
    if obj.type == "MESH":
        mesh = obj.data
        tris = sum(len(p.vertices) - 2 for p in mesh.polygons)
        keys = len(mesh.shape_keys.key_blocks) - 1 if mesh.shape_keys else 0
        mats = [m.name for m in mesh.materials if m]
        groups = len(obj.vertex_groups)
        print(f"MESH {obj.name:40s} verts {len(mesh.vertices):7d}  tris {tris:7d}  shape keys {keys:4d}  "
              f"weights {groups:4d} bones  materials {mats}")
    elif obj.type == "ARMATURE":
        bones = obj.data.bones
        prefixes = Counter(b.name.split("_")[0] for b in bones)
        print(f"ARMATURE {obj.name:36s} bones {len(bones):5d}  {dict(prefixes.most_common(6))}")
    elif obj.type != "EMPTY":
        print(f"{obj.type} {obj.name}")
images = sorted({img.filepath or img.name for img in bpy.data.images})
print(f"textures referenced: {images if images else 'none'}")
