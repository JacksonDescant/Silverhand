# Avatar pipeline: MetaHuman → Unity → Quest 3S

How her body gets from MetaHuman Creator onto the headset. Decision and research: `docs/decisions.md` row 22.

## What to expect

- The MetaHuman licence (the Unreal Engine EULA since June 2025) allows using her in Unity. It's free for this project.
- MetaHuman Creator runs inside Unreal Engine 5.8 on the Mac (since 5.7). Autorigging and texture synthesis run on
  Epic's servers, so the Mac needs internet while you make her.
- **There's no official Unity path**, and no public report of a MetaHuman running on a standalone Quest. The hard part
  is the face. At the detail levels a Quest can draw (LOD2–3), MetaHuman expressions come only from joints driven by
  Epic's RigLogic, which Unity doesn't have. The 669 blendshapes exist only on LOD0.
- So she'll be about LOD2–3 detail with baked facial shapes (ARKit names), not the cinematic Unreal look. (She ended up
  with 40: 34 ARKit-named plus 6 speech shapes for lip-sync, `scripts/avatar/bake_face.py`.)
  Grounding, eyes, skin shading and motion matter more for realism than polygons.
- Everything runs on the Mac. The Windows PC is only a fallback, for a one-off step if a Mac-disabled feature or a
  cloud timeout blocks authoring.

## 1. Make her in Unreal (you)

Prerequisite: section C of `docs/unity-setup.md` (UE 5.8 with MetaHuman Core Data).

1. Epic Games Launcher → launch UE 5.8 → Games → **Blank** project, Blueprint, no starter content. Name it
   `SilverhandAvatar` and save it **outside** this repo (it's large).
2. Edit → Plugins → search "MetaHuman" → enable **MetaHuman Creator** (accept the beta notice) → restart the editor.
3. Content Browser → right-click → MetaHuman → **MetaHuman Character**. Name it `Her` and double-click it.
4. Start from a **preset**: a woman who could be in her early twenties. This is a placeholder to prove the pipeline;
   you'll redesign her later. Pick a body type and simple, close-fitting clothing (loose clothing costs more on Quest).
5. Hair: pick a short or tied-back style. Long loose hair is the most expensive thing to draw on a Quest.
6. Run autorig/texture generation when Creator asks (needs internet; a timeout is a known Epic-server issue — retry,
   or tell Claude).
7. **Assemble** with the **UE Optimized** option (2K textures, hair cards), and separately with **DCC Export**.
   Note where each lands in the Content Browser and on disk.

Menu names come from Epic's 5.6–5.7 docs; if 5.8 differs, describe what you see and Claude will adjust these steps.

## 2. Export (you, with Claude's exact list once you're there)

From the Content Browser, right-click each skeletal mesh → Asset Actions → Export → FBX, **with LODs included**:
- face/head, body, eyes, teeth, eyebrow / eyelash / hair **card** meshes;
- the textures (base colour, normal, roughness/specular, cavity) of the UE Optimized build;
- the DCC Export folder (head/body `.dna`, textures, JSON).

Put everything in `client-unity/Imports/MetaHuman/` in the repo (git-ignored, like the Mixamo downloads) and tell
Claude. The Unreal project itself stays outside the repo.

## 3. Bake her face (Claude, scripted)

Goal: ARKit-52 blendshapes (plus a few visemes) on the LOD3 head, so lip-sync and emotions work in Unity. Two routes;
keep the first that gives clean shapes:
- **A (Unreal):** play one ARKit pose per frame through her face rig (MetaHuman's ARKit mapping pose asset) and
  export that animation as FBX. `scripts/blender/frames_to_shapekeys.py` turns each frame into a shape key.
- **B (Blender):** Poly Hammer's **Character DNA** add-on (base edition free and GPLv3 since July 2026, runs on Apple
  Silicon, open beta) evaluates the DNA rig per pose; store each as a shape key.

## 4. Optimize for the Quest (Claude, Blender headless)

`scripts/blender/build_avatar.py`, run with `blender -b -P`:
- face joints stripped to jaw, eyes and head; body skeleton reduced to Unity's Humanoid set plus twist bones;
- merged into at most 3 skinned meshes (body+head, hair, eyes), one 2K texture atlas;
- budget: ≤50k triangles, ≤~120 bones, 4 bone influences;
- one FBX into `client-unity/Assets/Silverhand/Avatar/` (Git LFS).

Her clothes come untextured, so `scripts/blender/bake_clothes.py` (also `blender -b -P`, run by `make quest-her`
when the export or the script changes) drapes the detailed shirt and shorts on her and bakes folds, occlusion,
seams and hems onto the ones she wears; `prepare_textures.py` turns them into her clothes' maps
(docs/avatar-fidelity.md, step 4).

## 5. Unity

- Humanoid rig; Mixamo clips retargeted onto it.
- `AvatarDefinition` asset: ARKit name → blendshape index, head and eye bones. All body and face code reads this, so a
  different avatar drops in without code changes.
- Shaders (URP, each with Meta's Depth API occlusion include): pre-integrated skin adapted from Unity's free
  [URP Defender demo](https://github.com/UnityTechnologies/URP-Defender-Character-Demo), double-sided alpha-cutout
  hair cards, a simple parallax eye shader.

## 6. Performance gate (you wear it, Claude reads the numbers)

Her in view, passthrough on, depth occlusion on, idle animation, face shapes animating. The OVR Metrics Tool must
show **≥72 fps, stable**. If not, cut in this order: hair LOD, body LOD, textures to 1K, simpler skin shader. If she
still misses it or looks uncanny, you choose the fallback: MetaPerson Creator, then Microsoft Rocketbox.

Until the gate passes, body and locomotion work uses a placeholder (Mixamo's Y Bot; the clip list is in
`docs/animations.md`).

## Reference: MetaHuman LODs (Epic, 2026)

| Part | LOD0 vertices | LOD3 vertices | Joints |
|---|---|---|---|
| Head | 24k | 2.5k | 713 → 283 |
| Body | 30.5k | 1.5k | not published |

Hair: strands exist only at LOD0–1; cards cover LOD0–4 (30k vertices down to 1.5k); simple mesh hair covers LOD5–7.
Epic's mobile target is LOD3 with 2K textures.

Sources (checked 2026-10-16):
- [MetaHuman 5.7 release notes (macOS)](https://dev.epicgames.com/documentation/metahuman/metahuman-5-7-release-notes)
- [MetaHuman 5.8 release notes](https://dev.epicgames.com/documentation/metahuman/metahuman-5-8-release-notes-in-unreal-engine)
- [MetaHuman export tool](https://dev.epicgames.com/documentation/metahuman/metahuman-creator-export-tool-in-unreal-engine)
- [MetaHuman LOD specifications](https://dev.epicgames.com/documentation/metahuman/platform-support-and-lod-specifications-for-metahumans)
- [Licence change, CG Channel](https://www.cgchannel.com/2025/06/you-can-now-sell-metahumans-or-use-them-in-unity-or-godot/)
- [Character DNA goes free](https://digitalproduction.com/2026/07/22/character-dna-goes-free/)
- [OpenRigLogic](https://github.com/EpicGames/openriglogic)
- [Meta Quest performance targets](https://developers.meta.com/horizon/resources/device-optimization-comparison/)
