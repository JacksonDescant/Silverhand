"""Her textures for Unity, from the MetaHuman export (docs/avatar-pipeline.md).

    uv run python -m scripts.avatar.prepare_textures   # -> client-unity/Assets/Silverhand/Avatar/Her/Textures/

- Normal maps: Unreal's are DirectX-style (green = down); Unity wants OpenGL-style, so green is flipped.
- Smoothness: URP Lit reads it from the alpha of a metallic map. The face's packed SRMF map has roughness in
  green, so alpha = 1 - roughness (metallic 0). The body's SRMF map is empty; its material uses a constant.
- Hair and eyebrow cards: Unreal colours them in the material, and so does the hair shader (Silverhand/Hair Cards),
  so their texture carries the cards atlas's per-strand data instead of colour: R = each strand's depth in the groom
  (the atlas's green), G = across each strand, dark on one side and light on the other (its blue), A = coverage
  (its red).
- Her scalp: wherever her hair grows, the face's base colour is darkened toward her hair colour, so skin seen
  between the cards reads as hair, not pink scalp. The mask is the cards' roots (Baked/scalp_mask.png, from
  build_avatar.py) plus the crown from the groom's own root positions (RootUVSeedCoverage: RG = where each
  strand's root sits in the head's UV space).
- Her shirt and shorts: Epic's export has no textures for them. Their maps are composed from what
  scripts/blender/bake_clothes.py bakes (the drape's folds, occlusion, seams and hems) plus the fabric's own grain;
  see clothes() below.
"""

import json

import numpy as np
from PIL import Image, ImageFilter

from server.config import REPO_ROOT

MAPS = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "DCC" / "Maps"
GROOMS = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "Grooms" / "Textures"
OUT = REPO_ROOT / "client-unity" / "Assets" / "Silverhand" / "Avatar" / "Her" / "Textures"
BAKED = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "Baked"
CLOTHES = BAKED / "clothes"  # from scripts/blender/bake_clothes.py
FOLD_BLUR = 3.5  # mm
CLOTH = {  # sRGB colour (as she wore before), how much marl, how strongly the drape's folds show
    "shirt": {"rgb": (235, 235, 230), "marl": 0.012, "folds": 0.7},
    "shorts": {"rgb": (219, 219, 214), "marl": 0.04, "folds": 0.8},
}
HAIR_RGB = (38, 27, 21)  # the dark brown of her thumbnail
SCALP_DARKEN = 0.85
CROWN_ROWS = 0.2  # MetaHuman's head UV puts the crown in its top fifth; lower down, the root texture's stray
                  # values (from texels at island borders) land on her face


def rgb(name: str) -> Image.Image:
    return Image.open(MAPS / f"{name}.png").convert("RGB")


def normal(name: str) -> Image.Image:
    a = np.asarray(Image.open(MAPS / f"{name}.png").convert("RGB")).copy()
    a[..., 1] = 255 - a[..., 1]
    return Image.fromarray(a)


def smoothness_from_srmf(name: str) -> Image.Image:
    srmf = np.asarray(Image.open(MAPS / f"{name}.png").convert("RGBA"))
    out = np.zeros_like(srmf)
    out[..., 3] = 255 - srmf[..., 1]
    return Image.fromarray(out, "RGBA")


def scalp(size: int) -> np.ndarray:
    """0..1 per texel of the face texture: how much of her hair grows there."""
    roots = np.asarray(Image.open(BAKED / "scalp_mask.png").convert("L").resize((size, size), Image.BILINEAR)) / 255
    groom = np.asarray(Image.open(GROOMS / "Hair_S_Updo_RootUVSeedCoverage.png")).astype(int)
    covered = groom[..., 3] > 128
    hits = np.zeros((256, 256))
    np.add.at(hits, (groom[..., 1][covered], groom[..., 0][covered]), 1)  # row = root v (top down), column = root u
    crown = Image.fromarray(((hits >= 4) * 255).astype(np.uint8))
    crown = crown.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))  # close the 8-bit gaps
    crown = np.asarray(crown.resize((size, size), Image.BILINEAR).filter(ImageFilter.GaussianBlur(size / 128))) / 255
    rows = np.arange(size)[:, None] / size
    crown *= np.clip((CROWN_ROWS - rows) / 0.05, 0, 1)  # faded out over the last 5% of rows, not cut
    return np.maximum(roots, crown)


def face_with_scalp(name: str) -> Image.Image:
    base = np.asarray(Image.open(MAPS / f"{name}.png").convert("RGB")).astype(float)
    mask = scalp(base.shape[0])[..., None] * SCALP_DARKEN
    tint = 0.25 * base + 0.75 * np.array(HAIR_RGB, dtype=float)
    return Image.fromarray((base * (1 - mask) + tint * mask).round().astype(np.uint8))


def cards(atlas: str) -> Image.Image:
    """The cards atlas's per-strand data for the hair shader: R = depth, G = across the strand, A = coverage."""
    a = np.asarray(Image.open(GROOMS / f"{atlas}.png").convert("RGBA"))
    out = np.zeros_like(a)
    out[..., 0], out[..., 1], out[..., 3] = a[..., 1], a[..., 2], a[..., 0]
    return Image.fromarray(out, "RGBA")


def blur(a: np.ndarray, rows: float, cols: float) -> np.ndarray:
    """Gaussian blur with separate widths down and across (in texels), through the FFT; the edges are mirrored so
    nothing wraps round from the other side of the texture."""
    pad = int(3 * max(rows, cols)) + 1
    padded = np.pad(a, pad, mode="reflect")
    fy = np.fft.fftfreq(padded.shape[0])[:, None]
    fx = np.fft.rfftfreq(padded.shape[1])[None, :]
    gain = np.exp(-2 * np.pi ** 2 * ((fy * rows) ** 2 + (fx * cols) ** 2))
    return np.fft.irfft2(np.fft.rfft2(padded) * gain, s=padded.shape)[pad:-pad, pad:-pad]


def grain(size: int, rows: float, cols: float, seed: int) -> np.ndarray:
    """Noise with features about rows x cols texels, mean 0 and standard deviation 1."""
    n = blur(np.random.default_rng(seed).standard_normal((size, size)), rows, cols)
    return (n - n.mean()) / n.std()


def bleed(a: np.ndarray, known: np.ndarray, steps: int) -> np.ndarray:
    """Spreads the known texels' values outward by `steps` texels, so differences and mipmaps don't see the gap."""
    a, known = a.copy(), known.copy()
    for _ in range(steps):
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
            moved, came = np.roll(a, shift, axis), np.roll(known, shift, axis)
            fill = came & ~known
            a[fill] = moved[fill]
            known |= fill
    return a


def clothes(garment: str) -> dict[str, Image.Image]:
    """Her shirt's or shorts' base colour, normal and occlusion maps, from scripts/blender/bake_clothes.py.

    Normals: the folds of the drape (softened over the stiff hem bands, and dropped where the bake tilts implausibly
    far: rays that hit the other layer of a hem), with the fabric's own relief on top: a groove along each seam and
    the slight ridge of the seam allowance beside it, the doubled hem bands a little raised, and a fine grain
    (cotton jersey's wales, too fine to draw one by one at this resolution, as streaks along the fabric). Colour:
    the fabric's colour with that grain as marl, a touch darker in the seams, and partly shaded by the occlusion,
    which the occlusion map also carries in full (URP applies it to ambient light only)."""
    look = CLOTH[garment]
    folds = np.load(CLOTHES / f"{garment}_folds.npy").astype(np.float64)
    baked = folds.max(-1) > 0  # the bake leaves texels it didn't reach black
    folds = folds * 2 - 1
    seam, doubled, fabric = np.moveaxis(np.load(CLOTHES / f"{garment}_edges.npy").astype(np.float64), -1, 0)
    size = folds.shape[0]
    per_mm = json.loads((CLOTHES / "clothes.json").read_text())["texels_per_metre"][garment] / 1000
    on = fabric > 0.5
    ao = np.load(CLOTHES / f"{garment}_ao.npy").astype(np.float64)[..., 0]
    ao = bleed(np.where(on, ao, 1.0), on, 16)  # unshaded off the fabric, or mipmaps darken its edges

    band = blur(doubled, 5 * per_mm, 5 * per_mm)
    tilt = np.degrees(np.arccos(np.clip(folds[..., 2] / np.maximum(np.linalg.norm(folds, axis=-1), 1e-6), -1, 1)))
    trust = np.clip((45 - tilt) / 15, 0, 1) * (1 - 0.7 * np.clip(band, 0, 1)) * look["folds"]
    folds = np.where(baked[..., None], folds, [0, 0, 1])
    folds = trust[..., None] * folds + (1 - trust[..., None]) * np.array([0.0, 0.0, 1.0])
    folds /= np.linalg.norm(folds, axis=-1, keepdims=True)
    # Only the drape's longer folds: its crinkle at the size of the simulated mesh's triangles reads as crumpled paper
    for axis in (0, 1):
        folds[..., axis] = blur(folds[..., axis], FOLD_BLUR * per_mm, FOLD_BLUR * per_mm)
    folds /= np.linalg.norm(folds, axis=-1, keepdims=True)

    streaks = grain(size, 1.0 * per_mm, 0.35 * per_mm, seed=len(garment))
    seam_mm = np.where(on, seam, 1.0) * 1000
    height = (-0.5 * np.exp(-(seam_mm / 1.2) ** 2)  # mm: the seam's groove
              + 0.3 * np.exp(-((seam_mm - 4) / 2.5) ** 2)  # the seam allowance underneath
              + 0.15 * np.clip(band, 0, 1)  # a hem's second layer
              + 0.012 * streaks)
    height = bleed(height, on, 8)
    dy, dx = np.gradient(height * per_mm)  # slope (mm per mm); rows run down the texture, v up it
    detail = np.dstack([-dx, dy, np.ones_like(dx)])
    normal = np.dstack([folds[..., :2] + detail[..., :2], folds[..., 2] * detail[..., 2]])  # whiteout blend
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)

    marl = 1 + look["marl"] * grain(size, 1.5 * per_mm, 0.4 * per_mm, seed=7 + len(garment))
    shade = (1 - 0.35 * (1 - ao)) * (1 - 0.08 * np.exp(-(seam_mm / 1.5) ** 2)) * marl
    colour = np.array(look["rgb"], dtype=np.float64) / 255
    linear = colour ** 2.2 * np.clip(shade, 0, 1.2)[..., None]
    base = np.clip(linear, 0, 1) ** (1 / 2.2)
    occlusion = Image.fromarray((np.clip(ao, 0, 1) * 255).round().astype(np.uint8)).resize((size // 2, size // 2),
                                                                                           Image.BILINEAR)
    name = garment.capitalize()
    return {
        f"Her_{name}_BaseColor": Image.fromarray((base * 255).round().astype(np.uint8)),
        f"Her_{name}_Normal": Image.fromarray(((normal * 0.5 + 0.5) * 255).round().astype(np.uint8)),
        f"Her_{name}_Occlusion": occlusion,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    textures = {
        "Her_Face_BaseColor": face_with_scalp("Head_Basecolor"),
        "Her_Face_Normal": normal("Head_Normal"),
        "Her_Face_MetallicSmoothness": smoothness_from_srmf("Head_SRMF"),
        "Her_Body_BaseColor": rgb("Body_Basecolor"),
        "Her_Body_Normal": normal("Body_Normal"),
        "Her_Eyes_BaseColor": rgb("Eyes_Color"),
        "Her_Eyes_Normal": normal("Eyes_Normal"),
        "Her_Teeth_BaseColor": rgb("Teeth_Color"),
        "Her_Teeth_Normal": normal("Teeth_Normal"),
        "Her_Eyelashes_BaseColor": Image.open(MAPS / "Eyelashes_Color.png").convert("RGBA"),
        "Her_Hair_Cards": cards("Hair_S_Updo_CardsAtlas_Attribute"),
        "Her_Brows_Cards": cards("Eyebrows_M_SlightArch_CardsAtlas_Attribute"),
        **clothes("shirt"),
        **clothes("shorts"),
    }
    for name, image in textures.items():
        image.save(OUT / f"{name}.png", optimize=True)
        print(f"{name}.png {image.size[0]}x{image.size[1]} {image.mode}")


if __name__ == "__main__":
    main()
