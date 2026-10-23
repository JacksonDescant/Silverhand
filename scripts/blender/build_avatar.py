"""Assemble her Quest avatar from the MetaHuman export (docs/avatar-pipeline.md) and export one FBX for Unity.

    blender -b --factory-startup -P scripts/blender/build_avatar.py
    (after `uv run python -m scripts.avatar.bake_face`, which writes Baked/face_shapes.npz)

Inputs, in client-unity/Imports/MetaHuman/: Meshes/SilverhandAvatar.fbx (face, body and clothes at LOD0-3),
Grooms/ (hair and eyebrow cards) and Baked/face_shapes.npz (her expressions, from the DNA rig).

What it does:
1. keeps the Quest LOD of each part: the face at FBX LOD0 (= rig LOD1, the most detailed in the export), body and
   clothes at LOD1 (mostly under her clothes, or the clothes themselves);
2. writes the baked expressions onto the face as shape keys. The face's sections are matched to the rig's meshes
   by geometry (the FBX's material labels are shifted by one slot), and DNA space maps to Blender as
   blender = R @ dna * 0.01 + origin;
3. folds every joint that isn't part of a standard humanoid (face joints, twist and corrective joints) into its
   nearest kept ancestor, keeping her eyes for gaze: ~1,200 joints become 58, at most 4 per vertex;
4. puts body, clothes and face on one skeleton, and attaches the hair and eyebrow cards to her head (LOD0 cards, the
   densest: LOD3's were so sparse her scalp showed, and LOD1's still read as clumps). Each card vertex gets a "Strand" colour for the hair shader: R = how far
   along its strand (0 at the root, 1 at the tip), G = a random value per card. Where the hair roots sit, her scalp
   is masked (Baked/scalp_mask.png) so prepare_textures.py can darken the skin under the hair;
5. drops the eye shell and tear-line meshes (transparent layers that cost too much on a Quest), names materials
   by part, joins everything into one skinned mesh and exports client-unity/Assets/Silverhand/Avatar/Her/Her.fbx.
Renders front and side views (neutral, jaw open, smile, blink) into Baked/ for checking.
"""

import sys
from collections import defaultdict
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, kdtree
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "client-unity" / "Imports" / "MetaHuman"
OUT_DIR = ROOT / "client-unity" / "Assets" / "Silverhand" / "Avatar" / "Her"
CHECK_DIR = SRC / "Baked"
FACE_LOD = "LOD0"  # the headset had GPU to spare at LOD1 (docs/avatar-fidelity.md)
BODY_LOD = "LOD1"  # body and clothes
UV_NAME = "DiffuseUV"  # the face's and body's texture coordinates; everything joined into her uses this channel
# LOD0 cards. Their one UV channel is named "LightMapUV", but it holds the atlas mapping (its UV area matches LOD1's
# atlas channel, ~49, where a real lightmap's is under 1); attach_cards takes the first channel whatever its name.
HAIR = ["Hair_S_Updo_CardsMesh_Group0_LOD0", "Hair_S_Updo_CardsMesh_Group1_LOD0"]
BROWS = ["Eyebrows_M_SlightArch_CardsMesh_Group0_LOD0"]
STRAND = "Strand"  # the cards' colour attribute (see 4. above)
SCALP_MASK_SIZE = 512
# DNA (cm; x left, y up, z forward) -> Blender world (m): blender = R @ dna * 0.01 + origin
R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])

FINGERS = [f"{f}_0{i}_{s}" for f in ("thumb", "index", "middle", "ring", "pinky") for i in (1, 2, 3) for s in "lr"]
KEEP = {"pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head",
        *[f"{b}_{s}" for b in ("clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "ball") for s in "lr"],
        *FINGERS, "FACIAL_L_Eye", "FACIAL_R_Eye"}
# Face sections, in the FBX's order, by the rig mesh each one matches; None = dropped
FACE_PARTS = {"head": "Skin_Face", "teeth": "Teeth", "eyeLeft": "Eye_L", "eyeRight": "Eye_R", "eyeshell": None,
              "eyelashes": "Eyelashes", "eyeEdge": None}


def log(*args):
    print("[build_avatar]", *args, flush=True)


def obj(name):
    return bpy.data.objects[name]


def remove(o):
    bpy.data.objects.remove(o, do_unlink=True)


def kd(points):
    tree = kdtree.KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(Vector(p), i)
    tree.balance()
    return tree


# 1. Import and keep the Quest LODs

def import_fbx(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(path), use_custom_props=False)
    return [o for o in bpy.data.objects if o not in before]


def flatten(objects):
    """Detach and bake every transform into the data: afterwards each object sits at identity, in world metres, so
    meshes and skeletons can be re-attached without any parent-space bookkeeping."""
    for o in objects:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def actor_offset():
    """Unreal wrote the actor's position in its level both on the root node and into the mesh vertices, so after
    import the meshes sit twice as far from the origin as their skeletons. Returns that position, in metres."""
    root = next(o for o in bpy.data.objects if o.type == "EMPTY" and o.parent is None)
    return np.array(root.matrix_world.translation)


def align_skeleton(mesh, armature, offset):
    """Move `armature` by `offset` and check its bones now sit inside `mesh`: for the bones with the most vertices,
    the gap between the bone and the centre of its vertices should be centimetres, not metres."""
    armature.matrix_world = Matrix.Translation(Vector(offset.tolist())) @ armature.matrix_world
    flatten([armature])
    co = np.array([v.co for v in mesh.data.vertices])
    counts = defaultdict(list)
    for v in mesh.data.vertices:
        for g in v.groups:
            if g.weight > 0.5:
                counts[mesh.vertex_groups[g.group].name].append(v.index)
    gaps = []
    for name, verts in sorted(counts.items(), key=lambda kv: -len(kv[1]))[:8]:
        bone = armature.data.bones.get(name)
        if bone:
            gaps.append(np.linalg.norm(co[verts].mean(0) - np.array(bone.head_local)))
    log(f"{armature.name} -> {mesh.name}: bones within {max(gaps):.2f} m of their vertices")
    if max(gaps) > 0.5:
        raise SystemExit(f"{armature.name} doesn't line up with {mesh.name}")


def keep_quest_lods():
    for o in list(bpy.data.objects):
        if o.type == "MESH" and "_LOD" in o.name and not o.name.endswith(FACE_LOD if o.name.startswith("Face_") else BODY_LOD):
            remove(o)
    for o in list(bpy.data.objects):
        if o.type == "EMPTY" or (o.type == "MESH" and o.name.startswith("UCX_")):
            for child in o.children:
                mw = child.matrix_world.copy()
                child.parent = None
                child.matrix_world = mw
            remove(o)


# 2. Face shapes from the rig

def face_origin(face, neutral):
    """Where DNA's origin (her feet) is in Blender: the offset that lands the rig's head mesh on the FBX's skin.

    Fitted against the largest section (the skin) only: the eye shell and tear line sit 1-3 mm off the skin, and
    snapping to them biased the fit by 2.3 mm, enough to mismatch the small sections."""
    sections = defaultdict(set)
    for p in face.data.polygons:
        sections[p.material_index].update(p.vertices)
    skin = max(sections.values(), key=len)
    co = np.array([face.matrix_world @ face.data.vertices[v].co for v in sorted(skin)])
    head = (next(v for k, v in neutral.items() if k.startswith("head_lod")) @ R.T) * 0.01
    tree = kd(co)
    origin = co.mean(0) - head.mean(0)
    for _ in range(3):
        origin = origin + np.mean([np.array(tree.find(Vector(p + origin))[0]) - (p + origin) for p in head], axis=0)
    return origin


def add_face_shapes(face, shapes, origin):
    sections = defaultdict(set)
    for p in face.data.polygons:
        sections[p.material_index].update(p.vertices)
    inv = face.matrix_world.inverted()
    world = np.array([face.matrix_world @ v.co for v in face.data.vertices])
    mesh_names = [k.split("/")[0] for k in shapes if k.endswith("/neutral")]
    shape_names = sorted({k.split("/")[1] for k in shapes} - {"neutral"})
    section_of = {}
    face.shape_key_add(name="Basis", from_mix=False)
    keys = {name: face.shape_key_add(name=name, from_mix=False) for name in shape_names}
    rot = Matrix(R.tolist()).to_4x4()
    local_scale = inv.to_3x3()
    # Which section is which rig mesh: every rig vertex should land on a vertex of its section, and every section
    # vertex on a vertex of its rig mesh. Both ways: one way only, a small mesh lying on the skin (the cartilage at
    # rig LOD1) passed for the skin. Best matches are taken first, one each.
    section_trees = {k: kd(world[sorted(v)]) for k, v in sections.items()}
    points = {name: (shapes[f"{name}/neutral"] @ R.T) * 0.01 + origin for name in mesh_names}
    rig_trees = {name: kd(pts) for name, pts in points.items()}

    def score(name, k):
        to_section = np.median([section_trees[k].find(Vector(p))[2] for p in points[name][::3]])
        to_rig = np.median([rig_trees[name].find(Vector(world[v]))[2] for v in sorted(sections[k])[::3]])
        return to_section + to_rig

    scores = sorted((score(name, k), name, k) for name in mesh_names for k in sections)
    taken_parts, taken_sections = {}, set()
    for score, name, k in scores:
        if name not in taken_parts and k not in taken_sections:
            taken_parts[name], _ = k, taken_sections.add(k)
    for name in mesh_names:
        part = name.split("_lod")[0]
        pts = points[name]
        tree = kd(pts)
        best = taken_parts[name]
        section_of[part] = best
        far = 0.0
        for v in sections[best]:
            _, i, dist = tree.find(Vector(world[v]))
            far = max(far, dist)
            for shape in shape_names:
                d = shapes[f"{name}/{shape}"][i] * 0.01
                keys[shape].data[v].co = face.data.vertices[v].co + local_scale @ (rot.to_3x3() @ Vector(d.tolist()))
        log(f"face section {best} = {part}: {len(sections[best])} vertices, farthest match {far * 1000:.3f} mm")
    return section_of


# 3. One humanoid skeleton

def fold_weights(mesh, armature):
    """Move each vertex group that isn't a kept bone onto its nearest kept ancestor, then keep 4 per vertex."""
    bones = armature.data.bones
    target = {}
    for group in mesh.vertex_groups:
        bone = bones.get(group.name)
        while bone is not None and bone.name not in KEEP:
            bone = bone.parent
        target[group.index] = bone.name if bone else "head"
    for name in set(target.values()):
        if name not in mesh.vertex_groups:
            mesh.vertex_groups.new(name=name)
    totals = [defaultdict(float) for _ in mesh.data.vertices]
    for v in mesh.data.vertices:
        for g in v.groups:
            totals[v.index][target[g.group]] += g.weight
    for group in list(mesh.vertex_groups):
        mesh.vertex_groups.remove(group)
    groups = {}
    for v, weights in enumerate(totals):
        top = sorted(weights.items(), key=lambda kv: -kv[1])[:4]
        total = sum(w for _, w in top) or 1.0
        for name, w in top:
            if name not in groups:
                groups[name] = mesh.vertex_groups.new(name=name)
            groups[name].add([v], w / total, "REPLACE")


def prune_bones(armature, extra_from=None):
    """Delete every bone not in KEEP; copy the eye bones in from the face skeleton (extra_from)."""
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    edit = armature.data.edit_bones
    eyes = {}
    if extra_from is not None:
        to_local = armature.matrix_world.inverted() @ extra_from.matrix_world
        for name in ("FACIAL_L_Eye", "FACIAL_R_Eye"):
            b = extra_from.data.bones[name]
            eyes[name] = (to_local @ b.head_local, to_local @ b.tail_local, b.matrix_local)
    for bone in list(edit):
        if bone.name not in KEEP:
            edit.remove(bone)
    for name, (head, tail, _) in eyes.items():
        bone = edit.new(name)
        bone.head, bone.tail = head, tail
        bone.parent = edit["head"]
    bpy.ops.object.mode_set(mode="OBJECT")
    return len(armature.data.bones)


def rebind(mesh, armature):
    """Skin `mesh` to `armature`; both must be flattened (identity transforms)."""
    mesh.parent = armature
    mesh.matrix_parent_inverse = Matrix.Identity(4)
    for m in mesh.modifiers:
        if m.type == "ARMATURE":
            m.object = armature
    if not any(m.type == "ARMATURE" for m in mesh.modifiers):
        mesh.modifiers.new("Armature", "ARMATURE").object = armature


# 4. Hair and brows

def attach_cards(paths, armature, origin, material, scalp):
    parts = []
    for path in paths:
        for o in import_fbx(path):
            if o.type != "MESH" or o.name.startswith("UCX_"):
                remove(o)
                continue
            # groom space is her character space (feet at the origin), so it goes where the rig's origin is
            o.matrix_world = Matrix.Translation(Vector(origin.tolist())) @ o.matrix_world
            flatten([o])
            # Joining merges UV channels by name: the cards keep theirs in "UVmap_0", the face in "DiffuseUV".
            # Unmatched, the cards' coordinates landed as zeros in the channel Unity reads, every texel sampled
            # the atlas's transparent corner, and her hair was clipped away entirely (first MetaHuman session).
            uv = o.data.uv_layers
            primary = uv[0]
            for extra in list(uv)[1:]:
                uv.remove(extra)
            primary.name = UV_NAME
            o.data.materials.clear()
            o.data.materials.append(material)
            group = o.vertex_groups.new(name="head")
            group.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
            strands(o, scalp)
            rebind(o, armature)
            parts.append(o)
    return parts


def components(mesh):
    """A label per vertex, the same for every vertex of one card (its connected piece)."""
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    a, b = edges.reshape(-1, 2).T
    label = np.arange(len(mesh.vertices))
    while True:
        low = np.minimum(label[a], label[b])
        before = label.copy()
        np.minimum.at(label, a, low)
        np.minimum.at(label, b, low)
        label = label[label]  # jump to the label's own label
        if np.array_equal(label, before):
            return label


def strands(o, scalp):
    """The "Strand" colour of each card vertex: R = position along the strand, 0 at the root and 1 at the tip;
    G = a random value per card. A card's strands run along its V coordinate (the atlas draws them upright). The
    root is the end nearer her scalp; when both ends touch her skin (bangs resting on her forehead, strands down
    her cheek), it's the higher end."""
    mesh = o.data
    n = len(mesh.vertices)
    co = np.empty(n * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    loop_vertex = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_vertex)
    uv = np.empty(len(mesh.loops) * 2)
    mesh.uv_layers[UV_NAME].data.foreach_get("uv", uv)
    v = np.bincount(loop_vertex, uv.reshape(-1, 2)[:, 1], minlength=n) / np.maximum(np.bincount(loop_vertex, minlength=n), 1)
    distance = np.array([scalp.find_nearest(Vector(p))[3] for p in co])
    label = components(mesh)
    t = np.full(n, 0.5)
    seed = np.zeros(n)
    rng = np.random.default_rng(len(HAIR) * 7919 + n)
    rooted = 0
    cards = np.unique(label)
    for card in cards:
        verts = np.flatnonzero(label == card)
        lo, hi = v[verts].min(), v[verts].max()
        seed[verts] = rng.random()
        if hi - lo < 1e-5:
            continue
        span = (v[verts] - lo) / (hi - lo)
        low, high = span < 0.1, span > 0.9
        low_end, high_end = distance[verts][low].mean(), distance[verts][high].mean()
        if max(low_end, high_end) < 0.015:
            root_is_low = co[verts][low, 2].mean() > co[verts][high, 2].mean()
        else:
            root_is_low = low_end <= high_end
        t[verts] = span if root_is_low else 1 - span
        rooted += min(low_end, high_end) < 0.02
    colours = np.zeros((n, 4))
    colours[:, 0], colours[:, 1], colours[:, 3] = t, seed, 1
    attribute = mesh.color_attributes.new(STRAND, "FLOAT_COLOR", "POINT")
    attribute.data.foreach_set("color", colours.ravel())
    log(f"{o.name}: {len(cards)} cards, {rooted / len(cards):.0%} with a root end within 2 cm of her scalp")
    o["strand_t"] = t.tolist()  # for the scalp mask
    o["scalp_distance"] = distance.tolist()


def scalp_mask(face, hair):
    """Where her hair grows, in the face texture's UV space: skin within 6 mm of a hair card's root, fading out by
    16 mm. Only the roots count: bangs and loose strands lie within a centimetre of her forehead and cheeks too.
    Written to Baked/scalp_mask.png for prepare_textures.py."""
    points = []
    for o in hair:
        co = np.array([o.matrix_world @ vert.co for vert in o.data.vertices])
        near = (np.array(o["strand_t"]) < 0.1) & (np.array(o["scalp_distance"]) < 0.01)
        points.extend(co[near])
    tree = kd(points)
    mesh = face.data
    skin = [m.name for m in mesh.materials].index("Skin_Face")
    weight = np.array([max(0.0, min(1.0, 1 - (tree.find(face.matrix_world @ vert.co)[2] - 0.006) / 0.010))
                       for vert in mesh.vertices])
    mesh.calc_loop_triangles()
    uv = mesh.uv_layers[UV_NAME].data
    size = SCALP_MASK_SIZE
    image = np.zeros((size, size))
    for tri in mesh.loop_triangles:
        if tri.material_index != skin:
            continue
        p = np.array([uv[li].uv for li in tri.loops]) * size
        w = weight[list(tri.vertices)]
        if w.max() == 0:
            continue
        x0, y0 = np.floor(p.min(0)).astype(int).clip(0, size - 1)
        x1, y1 = np.ceil(p.max(0)).astype(int).clip(0, size - 1)
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-9:
            continue
        l0 = ((p[1, 1] - p[2, 1]) * (xs - p[2, 0]) + (p[2, 0] - p[1, 0]) * (ys - p[2, 1])) / d
        l1 = ((p[2, 1] - p[0, 1]) * (xs - p[2, 0]) + (p[0, 0] - p[2, 0]) * (ys - p[2, 1])) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= -0.01) & (l1 >= -0.01) & (l2 >= -0.01)
        value = l0 * w[0] + l1 * w[1] + l2 * w[2]
        region = image[y0:y1 + 1, x0:x1 + 1]
        region[inside] = np.maximum(region[inside], value[inside])
    for _ in range(2):  # soften: a 7-pixel box blur, twice
        for axis in (0, 1):
            image = sum(np.roll(image, k, axis=axis) for k in range(-3, 4)) / 7
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECK_DIR / "scalp_mask.png"
    out = bpy.data.images.new("scalp_mask", size, size, alpha=False, float_buffer=False)
    rgba = np.repeat(image.clip(0, 1)[..., None], 4, axis=2)  # Blender's pixel rows run bottom-up, like UV's v
    rgba[..., 3] = 1
    out.pixels.foreach_set(rgba.ravel().astype(np.float32))
    out.filepath_raw = str(path)
    out.file_format = "PNG"
    out.save()
    log(f"scalp mask: {np.mean(image > 0.5):.1%} of the face texture under her hair -> {path.relative_to(ROOT)}")


def material(name):
    return bpy.data.materials.get(name) or bpy.data.materials.new(name)


def drop_sections(mesh, drop):
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in drop], context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(mesh.data)
    bm.free()


def name_materials(mesh, names_by_index):
    mats = mesh.data.materials
    for i, name in names_by_index.items():
        if name:
            mats[i] = material(name)


def garment_material(name):
    return "Shirt" if "Shirt" in name else "Shorts" if "hort" in name else "Skin_Body" if "Body" in name else name


# 5. Check renders and export

def render_checks(mesh, head):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.render.resolution_x, scene.render.resolution_y = 640, 640
    cam = bpy.data.objects.new("CheckCamera", bpy.data.cameras.new("CheckCamera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.lens = 85
    target = head + Vector((0, 0, 0.0))
    views = {"front": Vector((0, -0.9, 0)), "side": Vector((0.9, 0, 0))}
    keys = mesh.data.shape_keys.key_blocks
    for shape in ("Basis", "jawOpen", "mouthSmileLeft", "eyeBlinkLeft"):
        for k in keys:
            k.value = 1.0 if k.name == shape else 0.0
        for view, offset in views.items():
            if view == "side" and shape != "Basis":
                continue
            cam.location = target + offset
            cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = str(CHECK_DIR / f"check_{view}_{shape}.png")
            bpy.ops.render.render(write_still=True)
    for k in keys:
        k.value = 0.0
    # full body
    cam.data.lens = 35
    cam.location = Vector((0, -3.2, 0.95))
    cam.rotation_euler = (Vector((0, 0, 0.9)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(CHECK_DIR / "check_body.png")
    bpy.ops.render.render(write_still=True)
    remove(cam)


def export(armature, mesh):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    armature.select_set(True)
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = armature
    path = OUT_DIR / "Her.fbx"
    bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={"ARMATURE", "MESH"},
                             apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL", axis_forward="-Z", axis_up="Y",
                             use_mesh_modifiers=False, add_leaf_bones=False, use_armature_deform_only=True,
                             bake_anim=False, mesh_smooth_type="FACE", path_mode="STRIP", use_tspace=True,
                             colors_type="LINEAR", prioritize_active_color=True)
    log(f"exported {path.relative_to(ROOT)}")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shapes = dict(np.load(SRC / "Baked" / "face_shapes.npz"))
    neutral = {k.split("/")[0]: v for k, v in shapes.items() if k.endswith("/neutral")}
    import_fbx(SRC / "Meshes" / "SilverhandAvatar.fbx")
    offset = actor_offset()
    keep_quest_lods()
    flatten([o for o in bpy.data.objects if o.type in ("MESH", "ARMATURE")])
    body, clothes, face = obj(f"Body_{BODY_LOD}"), obj(f"SkeletalMesh_{BODY_LOD}"), obj(f"Face_{FACE_LOD}")
    skeleton, clothes_skeleton, face_skeleton = obj("root"), obj("Root"), obj("root.001")
    for mesh, armature in ((body, skeleton), (clothes, clothes_skeleton), (face, face_skeleton)):
        align_skeleton(mesh, armature, offset)

    origin = face_origin(face, neutral)
    log(f"her origin in Blender: {np.round(origin, 4)}")
    section_of = add_face_shapes(face, shapes, origin)

    fold_weights(face, face_skeleton)
    fold_weights(body, skeleton)
    fold_weights(clothes, clothes_skeleton)
    log(f"skeleton: {len(skeleton.data.bones)} bones -> {prune_bones(skeleton, extra_from=face_skeleton)}")
    for mesh in (body, clothes, face):
        rebind(mesh, skeleton)
    remove(clothes_skeleton)
    remove(face_skeleton)

    part_of = {i: part for part, i in section_of.items()}
    drop_sections(face, {i for i, part in part_of.items() if FACE_PARTS.get(part) is None})
    name_materials(face, {i: FACE_PARTS.get(part) for i, part in part_of.items()})
    for mesh in (body, clothes):
        name_materials(mesh, {i: garment_material(m.name) for i, m in enumerate(mesh.data.materials) if m})

    scalp = BVHTree.FromObject(face, bpy.context.evaluated_depsgraph_get())
    hair = attach_cards([SRC / "Grooms" / "Hair" / f"{n}.fbx" for n in HAIR], skeleton, origin, material("Hair"), scalp)
    brows = attach_cards([SRC / "Grooms" / "Eyebrows" / f"{n}.fbx" for n in BROWS], skeleton, origin, material("Brows"), scalp)
    scalp_mask(face, hair)

    # One skinned mesh, standing at the world origin.
    bpy.ops.object.select_all(action="DESELECT")
    for o in (face, body, clothes, *hair, *brows):
        o.select_set(True)
    for o in (face, body, clothes):  # one UV channel each, all named alike, so the join lines them up
        for extra in list(o.data.uv_layers)[1:]:
            o.data.uv_layers.remove(extra)
        o.data.uv_layers[0].name = UV_NAME
    bpy.context.view_layer.objects.active = face
    bpy.ops.object.join()
    uv = np.zeros(len(face.data.loops) * 2)
    face.data.uv_layers[UV_NAME].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    for name in ("Hair", "Brows"):
        index = [m.name for m in face.data.materials].index(name)
        loops = [li for p in face.data.polygons if p.material_index == index for li in p.loop_indices]
        spread = np.ptp(uv[loops], axis=0)
        log(f"{name} UVs span {spread.round(2)}")
        if spread.max() < 0.1:
            raise SystemExit(f"{name} lost its UVs in the join")
    her = face
    her.name = her.data.name = "Her"
    skeleton.name = "Skeleton"
    # Her feet at the world origin.
    shift = Matrix.Translation(-Vector(origin.tolist()))
    for o in (skeleton, her):
        o.matrix_world = shift @ o.matrix_world
    flatten([skeleton, her])
    rebind(her, skeleton)
    # merge material slots that now share a material, so each part draws once
    bpy.context.view_layer.objects.active = her
    bpy.ops.object.material_slot_remove_unused()
    her.data.color_attributes.active_color = her.data.color_attributes[STRAND]  # the one the FBX carries

    tris = sum(len(p.vertices) - 2 for p in her.data.polygons)
    zs = [v.co.z for v in her.data.vertices]
    log(f"Her: {len(her.data.vertices)} vertices, {tris} triangles, {len(her.data.shape_keys.key_blocks) - 1} shapes, "
        f"{len(skeleton.data.bones)} bones, materials {[m.name for m in her.data.materials]}, height {max(zs) - min(zs):.3f} m")
    head = skeleton.matrix_world @ skeleton.data.bones["head"].head_local + Vector((0, 0, 0.08))
    if "--no-render" not in sys.argv:
        render_checks(her, head)
    export(skeleton, her)


main()
