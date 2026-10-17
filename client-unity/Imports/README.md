# Imports

Drop folders for raw assets, outside `Assets/` so Unity doesn't import them with default settings. Everything here
except this file is git-ignored; the import scripts copy what they need into `Assets/`, and those copies are
committed.

- `Mixamo/`: her animations and the Y Bot stand-in (`docs/animations.md`), imported by `make quest-animations`.
- `Mocap/BEAT/`: two BEAT conversation recordings (BVH, TextGrid, WAV) for her standing body (`docs/animations.md`);
  `make quest-animations` cuts them into `Clips/` (BVH), converts those to `FBX/` and imports them.
- `Checks/`: renders for checking by eye (`make quest-poses` writes `poses.png`).
- `MetaHuman/`: her MetaHuman export from Unreal (`docs/avatar-pipeline.md`), baked and optimized by Claude's scripts:
  - `DCC/`: the DCC Export: `head.dna` (head meshes LOD0-7, 820 face joints, the expression rig), `body.dna`
    (LOD0-3), `Maps/` (2K skin, eyes, teeth, eyelashes) and `Masks/` (wrinkle masks).
  - `Meshes/SilverhandAvatar.fbx`: face, body and clothes (shirt and shorts) as skinned meshes, LOD0-3.
  - `Grooms/Hair/`: the bun's hair cards, two groups at LOD0-4, and the low "helmet" meshes at LOD5-7.
  - `Grooms/Eyebrows/`: eyebrow cards, LOD0-4.
  - `Grooms/Textures/`: the hair and eyebrow card atlases (`*_CardsAtlas_Attribute.png`: R = strand coverage, G/B = strand direction).
  - `_unused/`: Unreal's `.T3D` text dumps of the grooms (they name where the shared textures live).
