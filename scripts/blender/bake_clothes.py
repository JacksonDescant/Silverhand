"""Folds, shading and hems for her shirt and shorts, baked from the MetaHuman export (docs/avatar-fidelity.md).

    blender -b --factory-startup -P scripts/blender/bake_clothes.py
    (then `uv run python -m scripts.avatar.prepare_textures` makes her clothes' textures from these)

Epic's export has no textures for the outfit, and even its most detailed shirt is smooth, so she wore flat white
geometry. This drapes the detailed garments (SkeletalMesh_LOD0, panels sewn together) on her body with Blender's cloth
simulation (waistband, collar and shoulders pinned, the rest held softly to its fit, and the fabric a few percent larger
than that, so the surplus buckles into the soft folds a real T-shirt has), then bakes onto the garments she wears
(SkeletalMesh_LOD1, in their own UV space, one image each for the shirt and the shorts):
- <garment>_folds.npy: the drape as a tangent-space normal map, 0..1 per channel (OpenGL convention, as Unity wants);
- <garment>_ao.npy: ambient occlusion, from the garments themselves and her arms and legs (the export has no torso
  under the clothes): under the shirt's hem, inside the sleeves and bands, between her legs;
- <garment>_edges.npy: per texel, the distance along the fabric to the nearest seam in metres (1 where there's no
  fabric), 1 where the fabric is doubled (hems and bands, whose inner layer is hidden and baked meaninglessly), and 1
  on fabric.
All are float16 arrays, top row first (Blender's Python has no image library; prepare_textures.py makes the PNGs).
Writes them to client-unity/Imports/MetaHuman/Baked/clothes/, with clothes.json: each garment's texels per metre.
"""

import heapq
import json
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "client-unity" / "Imports" / "MetaHuman" / "Meshes" / "SilverhandAvatar.fbx"
OUT = ROOT / "client-unity" / "Imports" / "MetaHuman" / "Baked" / "clothes"
SIZE = 2048
FRAMES = 45  # of cloth simulation: long enough to settle at 24 fps
GROWTH = 0.025  # the fabric this much larger than its fit, so it buckles
HOLD = (0.95, 0.55)  # pin weight towards the fitted shape at the top of each garment and at its hem
WELD = 0.0001  # metres
DOUBLED = 0.006  # a hem's two layers are closer than this (metres)


def log(message: str) -> None:
    print(f"[bake_clothes] {message}", flush=True)


def obj(name):
    return bpy.data.objects[name]


def garment_of(material_name: str) -> str:
    return "shorts" if "short" in material_name.lower() else "shirt"


def weld(o) -> None:
    """Sews the garment's panels together: Epic's export has them as separate pieces (24), whose seam vertices
    coincide exactly. Merging any further also merges the two layers of the folded hems, which then crumple."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=WELD)
    bm.to_mesh(o.data)
    bm.free()


def pin_group(o) -> None:
    """How firmly the fabric keeps its fitted shape: held at the shirt's shoulders and neckline and the shorts'
    waistband, and softly (a spring to where it was fitted) everywhere else, looser towards the hems. Hung from the
    top bands alone, the fitted garments fall off her like sacks; held softly, the surplus only buckles into folds."""
    group = o.vertex_groups.new(name="pin")
    co = np.array([o.matrix_world @ v.co for v in o.data.vertices])
    garments = {}
    for p in o.data.polygons:
        g = garment_of(o.data.materials[p.material_index].name)
        for v in p.vertices:
            garments[v] = g
    for g, band in (("shirt", 0.07), ("shorts", 0.035)):
        verts = [i for i, gg in garments.items() if gg == g]
        top, bottom = co[verts, 2].max(), co[verts, 2].min()
        for i in verts:
            down = (top - co[i, 2]) / (top - bottom)
            held = 1 - (top - co[i, 2]) / band
            # Blender raises these to the 4th power: 0.95 → 0.81 of full pin stiffness at the top, 0.55 → 0.09 at
            # the hem
            group.add([i], float(np.clip(max(held, HOLD[0] + (HOLD[1] - HOLD[0]) * down), 0, 1)), "REPLACE")


def drape(garment, body):
    """Simulates the garment's cloth on the body (its arms and legs: nothing under the clothes) and returns the settled
    mesh as a new object."""
    collision = body.modifiers.new("Collision", "COLLISION")
    body.collision.thickness_outer = 0.004
    body.collision.damping = 0.5
    weld(garment)
    pin_group(garment)
    cloth = garment.modifiers.new("Cloth", "CLOTH")
    s = cloth.settings
    s.quality = 8
    s.mass = 0.15
    s.tension_stiffness = s.compression_stiffness = 15
    s.shear_stiffness = 5
    s.bending_stiffness = 6  # long, soft folds; cotton's 0.5 crumples the surplus like paper
    s.air_damping = 1
    s.shrink_min = -GROWTH
    s.vertex_group_mass = "pin"
    s.pin_stiffness = 2
    cloth.collision_settings.use_self_collision = False
    cloth.collision_settings.distance_min = 0.003
    cloth.point_cache.frame_start, cloth.point_cache.frame_end = 1, FRAMES
    scene = bpy.context.scene
    for frame in range(1, FRAMES + 1):
        scene.frame_set(frame)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    settled = bpy.data.meshes.new_from_object(garment.evaluated_get(depsgraph))
    draped = bpy.data.objects.new("Draped", settled)
    scene.collection.objects.link(draped)
    garment.modifiers.remove(cloth)
    body.modifiers.remove(collision)
    moved = np.linalg.norm(np.array([v.co for v in settled.vertices]) - np.array([v.co for v in garment.data.vertices]),
                           axis=1) * 1000
    log(f"draped {garment.name}: moved {np.median(moved):.1f} mm (median), {np.percentile(moved, 99):.1f} mm (99th "
        f"percentile)")
    return draped


def bake_targets(low):
    """One image per garment, set as the bake target in every material of that garment."""
    images = {}
    for slot in low.material_slots:
        g = garment_of(slot.material.name)
        if g not in images:
            images[g] = bpy.data.images.new(g, SIZE, SIZE, alpha=False, float_buffer=True)
        material = slot.material
        material.use_nodes = True
        nodes = material.node_tree.nodes
        node = nodes.get("BakeTarget") or nodes.new("ShaderNodeTexImage")
        node.name = "BakeTarget"
        node.image = images[g]
        nodes.active = node
    return images


def save(image, path: Path, channels: int = 3) -> None:
    pixels = np.empty(SIZE * SIZE * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(SIZE, SIZE, 4)[::-1, :, :channels]  # top row first
    np.save(path, pixels.astype(np.float16))


def seam_vertices(low) -> set[int]:
    """Where two of the garment's panels are sewn together: the export has a copy of each such vertex per panel."""
    tree = KDTree(len(low.data.vertices))
    for v in low.data.vertices:
        tree.insert(v.co, v.index)
    tree.balance()
    return {v.index for v in low.data.vertices if len(tree.find_range(v.co, WELD)) > 1}


def distances(bm, sources) -> np.ndarray:
    """Every vertex's distance along the fabric (Dijkstra over the mesh edges) to the nearest of the sources."""
    dist = np.full(len(bm.verts), np.inf)
    heap = [(0.0, i) for i in sources]
    dist[list(sources)] = 0.0
    heapq.heapify(heap)
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for e in bm.verts[i].link_edges:
            j = e.other_vert(bm.verts[i]).index
            nd = d + e.calc_length()
            if nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
    return dist


def doubled_faces(low) -> np.ndarray:
    """Per face, whether the fabric is doubled there: an opposite-facing layer just behind it. Those are the hems and
    bands (sleeves, the shirt's hem and neck, the shorts' legs and waist): separate panels folded double and sewn
    to the edge of the garment's main panels, under which they tuck."""
    me = low.data
    co = [v.co for v in me.vertices]
    doubled = np.zeros(len(me.polygons), dtype=bool)
    for g in ("shirt", "shorts"):
        faces = [p for p in me.polygons if garment_of(me.materials[p.material_index].name) == g]
        tree = BVHTree.FromPolygons(co, [list(p.vertices) for p in faces])
        for p in faces:
            hit, normal, _, _ = tree.ray_cast(p.center - p.normal * 1e-4, -p.normal, DOUBLED)
            doubled[p.index] = hit is not None and normal.dot(p.normal) < -0.5
    return doubled


def edge_maps(low) -> dict[str, np.ndarray]:
    """Per garment, three channels per texel: its distance along the fabric to the nearest seam (where two panels,
    or a hem and its panel, are sewn together), in metres; whether the fabric is doubled there (a hem or band); and
    whether it's fabric at all."""
    seams = seam_vertices(low)
    doubled = doubled_faces(low)
    bm = bmesh.new()
    bm.from_mesh(low.data)
    bm.verts.ensure_lookup_table()
    seam = distances(bm, seams)
    bm.free()
    log(f"{len(seams)} vertices on seams, {doubled.mean() * 100:.0f}% of the faces doubled (hems and bands)")
    uv = low.data.uv_layers[0].data
    maps = {}
    low.data.calc_loop_triangles()
    for tri in low.data.loop_triangles:
        g = garment_of(low.data.materials[tri.material_index].name)
        image = maps.setdefault(g, np.stack([np.full((SIZE, SIZE), np.inf, dtype=np.float32)]
                                            + [np.zeros((SIZE, SIZE), dtype=np.float32)] * 2, -1))
        p = np.array([uv[l].uv for l in tri.loops]) * SIZE
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, SIZE - 1), min(y1, SIZE - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = p
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-12:
            continue
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / det
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / det
        w = np.stack([w0, w1, 1 - w0 - w1], -1)
        inside = (w >= -0.01).all(-1)
        rows, cols = SIZE - 1 - ys[inside].astype(int), xs[inside].astype(int)  # top row first
        image[rows, cols, 0] = np.minimum(image[rows, cols, 0], w[inside] @ seam[list(tri.vertices)])
        image[rows, cols, 1] = np.maximum(image[rows, cols, 1], float(doubled[tri.polygon_index]))
        image[rows, cols, 2] = 1.0
    return maps


def texels_per_metre(low) -> dict[str, float]:
    """How many texels of the garment's image cover a metre of its fabric (for the knit's scale)."""
    uv = low.data.uv_layers[0].data
    area3, area2 = {}, {}
    for p in low.data.polygons:
        g = garment_of(low.data.materials[p.material_index].name)
        loops = [uv[l].uv for l in p.loop_indices]
        a = 0.0
        for k in range(1, len(loops) - 1):
            e1, e2 = loops[k] - loops[0], loops[k + 1] - loops[0]
            a += abs(e1.x * e2.y - e1.y * e2.x) / 2
        area2[g] = area2.get(g, 0) + a
        area3[g] = area3.get(g, 0) + p.area
    return {g: float(np.sqrt(area2[g] / area3[g]) * SIZE) for g in area3}


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(SRC), use_custom_props=False)
    keep = {"SkeletalMesh_LOD0", "SkeletalMesh_LOD1", "Body_LOD1"}
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.name not in keep:
            bpy.data.objects.remove(o)
    for o in bpy.data.objects:  # world space, no rigs: the export's meshes sit where they're worn
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
        for m in list(o.modifiers):
            o.modifiers.remove(m)
    bpy.ops.object.select_all(action="SELECT")
    bpy.context.view_layer.objects.active = obj("Body_LOD1")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    high, low, body = obj("SkeletalMesh_LOD0"), obj("SkeletalMesh_LOD1"), obj("Body_LOD1")
    OUT.mkdir(parents=True, exist_ok=True)

    draped = drape(high, body)
    bpy.data.objects.remove(high)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.cycles.device = "CPU"
    bake = scene.render.bake
    images = bake_targets(low)

    bpy.ops.object.select_all(action="DESELECT")
    draped.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bake.use_selected_to_active = True
    bake.cage_extrusion = 0.02
    bake.max_ray_distance = 0.06
    bake.normal_space = "TANGENT"
    bake.normal_r, bake.normal_g, bake.normal_b = "POS_X", "POS_Y", "POS_Z"  # OpenGL: green up, as Unity wants
    bake.margin = 8
    bpy.ops.object.bake(type="NORMAL")
    for g, image in images.items():
        save(image, OUT / f"{g}_folds.npy")
        log(f"{g}: folds baked")

    images = bake_targets(low)
    draped.hide_render = True
    bake.use_selected_to_active = False
    scene.world = scene.world or bpy.data.worlds.new("World")
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.data.worlds[scene.world.name].light_settings.distance = 0.15
    bpy.ops.object.bake(type="AO")
    for g, image in images.items():
        save(image, OUT / f"{g}_ao.npy", channels=1)
        log(f"{g}: occlusion baked")

    for g, maps in edge_maps(low).items():
        np.save(OUT / f"{g}_edges.npy", np.minimum(maps, 1.0).astype(np.float16))
        log(f"{g}: seams and hems ({maps[..., 2].mean() * 100:.0f}% of texels on fabric)")
    (OUT / "clothes.json").write_text(json.dumps({"texels_per_metre": texels_per_metre(low), "size": SIZE}))
    log(f"wrote {OUT.relative_to(ROOT)}")


main()
