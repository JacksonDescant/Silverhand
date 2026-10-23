"""Bake her MetaHuman face expressions into vertex offsets the Quest can play as blendshapes.

    uv run python -m scripts.avatar.bake_face            # -> client-unity/Imports/MetaHuman/Baked/face_shapes.npz
    uv run python -m scripts.avatar.bake_face --check    # only verify the skeleton maths (eye joints in the eyeballs)

At the Quest's level of detail, a MetaHuman face moves only through joints that Epic's RigLogic drives from ~260
expression controls; Unity has no RigLogic. So for each shape below, this sets the controls with Epic's own
RigLogic (OpenRigLogic, built by scripts/avatar/build_openriglogic.sh), poses the face skeleton, skins the DNA's
meshes at that LOD with linear blend skinning, and stores how every vertex moved. scripts/blender/build_avatar.py
writes the offsets onto her face mesh as shape keys. Shape names follow Apple's ARKit set where one exists, so
ARKit-style face curves can drive them later.

Everything here is in DNA space: centimetres, x left, y up, z forward; rotations are XYZ Euler degrees.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from server.config import REPO_ROOT

VENDOR = REPO_ROOT / "models" / "vendor" / "OpenRigLogic" / "build" / "python"
sys.path[:0] = [str(VENDOR / "dna"), str(VENDOR / "riglogic")]
import dna  # noqa: E402
import riglogic  # noqa: E402

HEAD_DNA = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "DCC" / "head.dna"
OUT = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "Baked" / "face_shapes.npz"
LOD = 1  # = the FBX's Face_LOD0, its most detailed face (rig LOD3 = Face_LOD1 looked coarse in the headset)
MINUS = {"mouthClose": "jawOpen"}  # shapes stored relative to another shape

C = "CTRL_expressions."
# Shape name -> {raw control: value}. Left/right are hers (DNA x = her left).
SHAPES: dict[str, dict[str, float]] = {
    "jawOpen": {"jawOpen": 1},
    # ARKit's mouthClose: lips meeting while the jaw is open. At this LOD "lips together" acts only with the jaw
    # open, so it's baked as (jaw open + lips together) minus jaw open (MINUS below).
    "mouthClose": {"jawOpen": 1, "mouthLipsTogetherUL": 1, "mouthLipsTogetherUR": 1, "mouthLipsTogetherDL": 1,
                   "mouthLipsTogetherDR": 1},
    "mouthPress": {"mouthLipsPressL": 1, "mouthLipsPressR": 1},
    "mouthFunnel": {"mouthFunnelUL": 1, "mouthFunnelUR": 1, "mouthFunnelDL": 1, "mouthFunnelDR": 1},
    "mouthPucker": {"mouthLipsPurseUL": 1, "mouthLipsPurseUR": 1, "mouthLipsPurseDL": 1, "mouthLipsPurseDR": 1},
    "mouthRollLower": {"mouthLowerLipRollInL": 1, "mouthLowerLipRollInR": 1},
    "mouthRollUpper": {"mouthUpperLipRollInL": 1, "mouthUpperLipRollInR": 1},
    "browInnerUp": {"browRaiseInL": 1, "browRaiseInR": 1},
    # Speech shapes ARKit doesn't have, for her lips (server/voice/mouth.py): the lower lip under the upper teeth (f, v),
    # lips pushed forward (sh, ch, r, w), lips tightened (p, b, m), corners drawn in (o, oo), the tongue (t, d, n, l, th).
    "mouthLowerLipBite": {"mouthLowerLipBiteL": 1, "mouthLowerLipBiteR": 1},
    "mouthLipsTowards": {"mouthLipsTowardsUL": 1, "mouthLipsTowardsUR": 1, "mouthLipsTowardsDL": 1, "mouthLipsTowardsDR": 1},
    "mouthLipsTighten": {"mouthLipsTightenUL": 1, "mouthLipsTightenUR": 1, "mouthLipsTightenDL": 1, "mouthLipsTightenDR": 1},
    "mouthCornerNarrow": {"mouthCornerNarrowL": 1, "mouthCornerNarrowR": 1},
    "tongueTipUp": {"tongueTipUp": 1},
    "tongueOut": {"tongueOut": 1},
}
for side, s in (("Left", "L"), ("Right", "R")):
    SHAPES |= {
        f"mouthSmile{side}": {f"mouthCornerPull{s}": 1},
        f"mouthFrown{side}": {f"mouthCornerDepress{s}": 1},
        f"mouthStretch{side}": {f"mouthStretch{s}": 1},
        f"mouthDimple{side}": {f"mouthDimple{s}": 1},
        f"mouthUpperUp{side}": {f"mouthUpperLipRaise{s}": 1},
        f"mouthLowerDown{side}": {f"mouthLowerLipDepress{s}": 1},
        f"cheekSquint{side}": {f"eyeCheekRaise{s}": 1},
        f"noseSneer{side}": {f"noseWrinkle{s}": 1},
        f"browDown{side}": {f"browDown{s}": 1},
        f"browOuterUp{side}": {f"browRaiseOuter{s}": 1},
        f"eyeBlink{side}": {f"eyeBlink{s}": 1},
        f"eyeWide{side}": {f"eyeWiden{s}": 1},
        f"eyeSquint{side}": {f"eyeSquintInner{s}": 1},
    }


def load(path: Path = HEAD_DNA):
    stream = dna.FileStream(str(path), dna.FileStream.AccessMode_Read, dna.FileStream.OpenMode_Binary)
    reader = dna.BinaryStreamReader(stream, dna.DataLayer_All)
    reader.read()
    if not dna.Status.isOk():
        raise RuntimeError(f"couldn't read {path}: {dna.Status.get().message}")
    return reader


def euler_xyz(degrees: np.ndarray) -> np.ndarray:
    """(n, 3) XYZ Euler degrees -> (n, 3, 3) rotation matrices: X applied first, then Y, then Z."""
    x, y, z = np.radians(degrees).T
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    one, zero = np.ones_like(x), np.zeros_like(x)
    rx = np.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).reshape(-1, 3, 3)
    ry = np.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(-1, 3, 3)
    rz = np.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).reshape(-1, 3, 3)
    return rz @ ry @ rx


@dataclass
class Skeleton:
    names: list[str]
    parents: np.ndarray
    translation: np.ndarray  # (n, 3) local, cm
    rotation: np.ndarray  # (n, 3) local XYZ Euler, degrees

    @classmethod
    def of(cls, reader) -> "Skeleton":
        n = reader.getJointCount()
        return cls(
            names=[reader.getJointName(i) for i in range(n)],
            parents=np.array([reader.getJointParentIndex(i) for i in range(n)]),
            translation=np.array([reader.getNeutralJointTranslation(i) for i in range(n)], dtype=np.float64),
            rotation=np.array([reader.getNeutralJointRotation(i) for i in range(n)], dtype=np.float64),
        )

    def world(self, d_translation=None, d_rotation=None, d_scale=None) -> np.ndarray:
        """(n, 4, 4) world matrices, optionally with RigLogic's per-joint deltas applied locally."""
        t = self.translation + (d_translation if d_translation is not None else 0)
        rot = euler_xyz(self.rotation)
        if d_rotation is not None:
            rot = rot @ euler_xyz(d_rotation)  # the delta turns the joint within its own neutral frame
        scale = 1 + (d_scale if d_scale is not None else 0)
        local = np.zeros((len(t), 4, 4))
        local[:, :3, :3] = rot * scale[:, None, :] if np.ndim(scale) else rot
        local[:, :3, 3] = t
        local[:, 3, 3] = 1
        world = np.zeros_like(local)
        for i in range(len(t)):  # DNA lists parents before their children
            p = self.parents[i]
            world[i] = local[i] if p == i or p < 0 else world[p] @ local[i]
        return world


@dataclass
class Mesh:
    name: str
    positions: np.ndarray  # (v, 3) cm
    joints: list[np.ndarray]  # per vertex: joint indices
    weights: list[np.ndarray]  # per vertex: weights

    @classmethod
    def of(cls, reader, index: int) -> "Mesh":
        positions = np.stack([reader.getVertexPositionXs(index), reader.getVertexPositionYs(index),
                              reader.getVertexPositionZs(index)], -1).astype(np.float64)
        joints = [np.array(reader.getSkinWeightsJointIndices(index, v)) for v in range(len(positions))]
        weights = [np.array(reader.getSkinWeightsValues(index, v), dtype=np.float64) for v in range(len(positions))]
        return cls(reader.getMeshName(index), positions, joints, weights)

    def skin(self, neutral_world: np.ndarray, posed_world: np.ndarray) -> np.ndarray:
        skinning = posed_world @ np.linalg.inv(neutral_world)  # (n, 4, 4)
        homogeneous = np.c_[self.positions, np.ones(len(self.positions))]
        out = np.zeros_like(self.positions)
        for v, (js, ws) in enumerate(zip(self.joints, self.weights)):
            if len(js):
                out[v] = np.einsum("j,jab,b->a", ws, skinning[js], homogeneous[v])[:3]
            else:
                out[v] = self.positions[v]
        return out


def check(reader, skeleton: Skeleton, meshes: list[Mesh]) -> None:
    """The neutral eye joints should sit at the centre of the eyeball meshes; if the rotation order or the matrix
    composition were wrong, they'd land centimetres away."""
    world = skeleton.world()
    for side in ("L", "R"):
        joint = skeleton.names.index(f"FACIAL_{side}_Eye")
        eye = next(m for m in meshes if m.name.startswith("eyeLeft" if side == "L" else "eyeRight"))
        centre = (eye.positions.min(0) + eye.positions.max(0)) / 2
        gap = np.linalg.norm(world[joint, :3, 3] - centre)
        print(f"FACIAL_{side}_Eye at {np.round(world[joint, :3, 3], 2)}; eyeball centre {np.round(centre, 2)}; gap {gap:.2f} cm")


def bake(reader, skeleton: Skeleton, meshes: list[Mesh]) -> dict[str, np.ndarray]:
    rl = riglogic.RigLogic(reader)
    instance = riglogic.RigInstance(rl)
    instance.setLOD(LOD)
    controls = {reader.getRawControlName(i): i for i in range(reader.getRawControlCount())}
    neutral = skeleton.world()
    out = {f"{m.name}/neutral": m.positions.astype(np.float32) for m in meshes}
    for shape, values in SHAPES.items():
        for i in range(instance.getRawControlCount()):
            instance.setRawControl(i, 0.0)
        for control, value in values.items():
            instance.setRawControl(controls[C + control], value)
        rl.calculate(instance)
        deltas = np.array(instance.getJointOutputs(), dtype=np.float64).reshape(len(skeleton.names), 9)
        posed = skeleton.world(deltas[:, :3], deltas[:, 3:6], deltas[:, 6:9])
        moved = []
        for mesh in meshes:
            offset = mesh.skin(neutral, posed) - mesh.positions
            out[f"{mesh.name}/{shape}"] = offset.astype(np.float32)
            moved.append(np.linalg.norm(offset, axis=1).max())
        print(f"{shape:18s} max offset {max(moved):.2f} cm")
    for shape, base in MINUS.items():
        for mesh in meshes:
            out[f"{mesh.name}/{shape}"] = out[f"{mesh.name}/{shape}"] - out[f"{mesh.name}/{base}"]
        moved = max(np.linalg.norm(out[f"{m.name}/{shape}"], axis=1).max() for m in meshes)
        print(f"{shape:18s} minus {base}: max offset {moved:.2f} cm")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only verify the skeleton maths")
    args = parser.parse_args()
    reader = load()
    skeleton = Skeleton.of(reader)
    meshes = [Mesh.of(reader, i) for i in reader.getMeshIndicesForLOD(LOD)]
    print(f"LOD{LOD}: {', '.join(f'{m.name} ({len(m.positions)})' for m in meshes)}")
    check(reader, skeleton, meshes)
    if args.check:
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **bake(reader, skeleton, meshes))
    print(f"wrote {OUT.relative_to(REPO_ROOT)}: {len(SHAPES)} shapes x {len(meshes)} meshes")


if __name__ == "__main__":
    main()
