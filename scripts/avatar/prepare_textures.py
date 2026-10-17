"""Her textures for Unity, from the MetaHuman export (docs/avatar-pipeline.md).

    uv run python -m scripts.avatar.prepare_textures   # -> client-unity/Assets/Silverhand/Avatar/Her/Textures/

- Normal maps: Unreal's are DirectX-style (green = down); Unity wants OpenGL-style, so green is flipped.
- Smoothness: URP Lit reads it from the alpha of a metallic map. The face's packed SRMF map has roughness in
  green, so alpha = 1 - roughness (metallic 0). The body's SRMF map is empty; its material uses a constant.
- Hair and eyebrow cards: Unreal colours them in the material, so the base map is her hair colour with the
  strand coverage (the cards atlas's red channel) as alpha, for alpha clipping.
"""

import numpy as np
from PIL import Image

from server.config import REPO_ROOT

MAPS = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "DCC" / "Maps"
GROOMS = REPO_ROOT / "client-unity" / "Imports" / "MetaHuman" / "Grooms" / "Textures"
OUT = REPO_ROOT / "client-unity" / "Assets" / "Silverhand" / "Avatar" / "Her" / "Textures"
HAIR_RGB = (38, 27, 21)  # the dark brown of her thumbnail
BROW_RGB = (44, 32, 25)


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


def cards(atlas: str, colour: tuple[int, int, int]) -> Image.Image:
    coverage = np.asarray(Image.open(GROOMS / f"{atlas}.png").convert("RGBA"))[..., 0]
    out = np.empty((*coverage.shape, 4), dtype=np.uint8)
    out[..., :3] = colour
    out[..., 3] = coverage
    return Image.fromarray(out, "RGBA")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    textures = {
        "Her_Face_BaseColor": rgb("Head_Basecolor"),
        "Her_Face_Normal": normal("Head_Normal"),
        "Her_Face_MetallicSmoothness": smoothness_from_srmf("Head_SRMF"),
        "Her_Body_BaseColor": rgb("Body_Basecolor"),
        "Her_Body_Normal": normal("Body_Normal"),
        "Her_Eyes_BaseColor": rgb("Eyes_Color"),
        "Her_Eyes_Normal": normal("Eyes_Normal"),
        "Her_Teeth_BaseColor": rgb("Teeth_Color"),
        "Her_Teeth_Normal": normal("Teeth_Normal"),
        "Her_Eyelashes_BaseColor": Image.open(MAPS / "Eyelashes_Color.png").convert("RGBA"),
        "Her_Hair_BaseColor": cards("Hair_S_Updo_CardsAtlas_Attribute", HAIR_RGB),
        "Her_Brows_BaseColor": cards("Eyebrows_M_SlightArch_CardsAtlas_Attribute", BROW_RGB),
    }
    for name, image in textures.items():
        image.save(OUT / f"{name}.png", optimize=True)
        print(f"{name}.png {image.size[0]}x{image.size[1]} {image.mode}")


if __name__ == "__main__":
    main()
