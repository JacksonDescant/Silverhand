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
"""

import numpy as np
from PIL import Image, ImageFilter

from server.config import REPO_ROOT

MAPS = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "DCC" / "Maps"
GROOMS = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "Grooms" / "Textures"
OUT = REPO_ROOT / "client-unity" / "Assets" / "Silverhand" / "Avatar" / "Her" / "Textures"
BAKED = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "Baked"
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
    }
    for name, image in textures.items():
        image.save(OUT / f"{name}.png", optimize=True)
        print(f"{name}.png {image.size[0]}x{image.size[1]} {image.mode}")


if __name__ == "__main__":
    main()
