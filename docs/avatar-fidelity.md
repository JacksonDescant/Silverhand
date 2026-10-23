# Her fidelity on the Quest

In the headset she looked far worse than her MetaHuman in Unreal. On 2026-10-17 the user chose to win back realism
on the headset itself, rather than give her a hologram look or render her on the Mac. Rendering on the Mac would
share its GPU with Gemma and her voice, and reply timing comes first. This doc records where she starts and what
each change buys, measured the same way every time.

## How it's measured

- **`make quest-faces`** renders her face in the built scene, with its own lighting, at the Quest's pixel density
  (`SILVERHAND_PPD`, 20 px/degree for now): 2 m, 1 m, 1 m from three-quarters, and 0.5 m. Rows are neutral (lit
  from behind the viewer, then from behind her), warm, talking and blinking. Every tile shows the same 30 × 36 cm
  window, so a coarse tile is coarse in the headset too. Output: `client-unity/Imports/Checks/faces.png`.
- **`make quest-perf SECS=100 LABEL=…`** starts, then waits for the headset to be put on. Look at her and talk,
  then look away for the last quarter. It reads `PerfMeter`'s line from the app every 2 s: frame rate, the app's
  GPU time per frame (Meta's perf metrics), and GPU load. It splits them by whether her chest was in your view,
  and appends each run to `data/metrics/quest-perf.jsonl`. The budget at 72 Hz is 13.9 ms a frame. The CPU-time
  metric isn't available on this runtime.
- **`make quest-poses`** renders her body in chosen frames of chosen clips (`docs/animations.md`).

## Baseline (2026-10-17)

**What she is:**
- 31,683 triangles, 57 bones and 34 face shapes, in 10 parts on one skinned mesh.
- The face is at the rig's LOD3; textures are 2K ASTC 6×6.
- Unity's standard URP Lit material on everything; hair, brows and lashes are alpha-clipped cards.
- One directional light, plus the default skybox's ambient.
- 4× MSAA at render scale 1.0, 72 Hz.

**Frame cost** (one run in her room: 58 s with her in view at ~0.8 m, 36 s looking away):

| | fps | app GPU per frame | GPU load |
|---|---|---|---|
| Her in view, 0.8 m | 72.0 | 2.7 ms (p90 3.0) | 35% |
| Her in view, 3.7 m | 72.0 | 2.4 ms | 35% |
| Her out of view | 72.0 | 0.85 ms | 24% |

She costs about 1.8 ms a frame up close. That leaves roughly 11 ms of GPU headroom, so better shading can spend
several times what she costs now. The few dropped frames all came while the headset was waking up.

**How she looks** ([the sheet](images/fidelity-baseline-faces.jpg)), worst first:
1. **Hair:** flat near-black cards with jagged cut-out edges. Her scalp shows through in pink lines along the
   parting and between the strands, and the bun reads as a shiny lump.
2. **Eyes:** glassy and staring. The eye-occlusion shell and the tear line were dropped from the build, so
   nothing shades her eyelids or wets the rim.
3. **Lighting:** the key light is fixed in the room, and the ambient comes from Unity's default (blue) sky. Lit
   from behind her (whenever she faces the light), her face goes muddy brown, her lips purple and her shirt blue.
   Nothing ties her to the room's real light, and she casts no shadow.
4. **Skin:** the textures hold up at 1 m, but there's no light through the skin, so it reads as matte paint. The
   lips look plastic.
5. **Clothes:** a flat white shirt with no texture or folds.
6. **Mouth:** it opens with her loudness only, and doesn't shape her words.

The expressions themselves (smile, jaw, blink) bake cleanly.

## Step 1: hair (2026-10-17)

- **More cards:** LOD1 instead of LOD3, 15,774 triangles instead of 3,940 (her total is now 44,951).
- **Strand data:** each card vertex carries a "Strand" colour from `build_avatar.py`: R runs root to tip, G is a
  random value per card. A card's root is the end nearer her scalp, or the higher end when both ends touch skin.
- **Shader:** `Shaders/HairCards.shader` (hair and brows). Alpha to coverage under the 4× MSAA, sharpened by its
  screen-space slope; Kajiya-Kay highlights along the strand, nudged per card; darker roots; dark brown.
- **Scalp:** her scalp is darkened toward her hair colour (`prepare_textures.py`), so skin seen between the cards
  reads as hair. The mask combines the cards' roots and the groom's root positions for the crown.

[After](images/fidelity-hair-faces.jpg): it reads as hair (a full bun and bangs, soft highlights, no pink scalp),
and the user agreed in the headset ("it looks much better"). Cost: a short run (28 s) held 72 fps, with GPU load
36–38% with her in view, against 35% before. The app GPU-time metric read lower than the baseline, which can't be
right; it seems to depend on the GPU's clock level, so compare load and fps across runs, not GPU time.

## Step 2: detail and height (2026-10-17)

- **Face at FBX LOD0** (rig LOD1): 34.5k triangles instead of 6.9k. Her expressions are baked at rig LOD1 to match
  (`bake_face.py`). Face sections are now matched to rig meshes both ways: one way only, the rig's cartilage mesh
  passed for her skin.
- **Body and clothes stay at LOD1**, mostly under her clothes, or the clothes themselves. **Hair and brows stayed at
  LOD1**, on the belief that the export's LOD0 cards carried only a lightmap UV channel. Wrong: that channel is named
  "LightMapUV" but holds the atlas mapping (step 3).
- **Face and body textures at ASTC 4×4** instead of 6×6.
- **Normals from Blender** for her face and its shapes. Unity's calculated normals welded her eyelids, nostrils and
  lips to the surfaces they fold back onto, giving blue blotches whenever an expression moved.
- **Height:** 1.65 m to the top of her head (1.75 m with her bun), scaled uniformly from the preset's 1.78 m
  (`SceneBuilder.HerHeight`). The user found her too tall.

She's now 70,893 triangles. [After](images/fidelity-detail-faces.jpg): her nose, lips and eyelids are clearly
better defined up close, and the expressions are clean. Headset (68 s with her in view at 1.1 m, 44 s looking
away): 72 fps throughout, GPU load 40% (35% at the baseline). Eye buffers are 1680×1760 per eye, about 20 px per
degree, which matches what `make quest-faces` assumes. There's still plenty of room for the eye, lighting and skin
steps.

## Step 3: denser hair, shaded per strand (2026-10-22)

The user still found her hair "very low quality".
- **LOD0 cards** for hair and brows (`build_avatar.py`). Their one UV channel is named "LightMapUV", but its UV area
  (~49) matches LOD1's atlas channel; a real lightmap's is under 1. She's 86,695 triangles now (70,893 before).
- **Per-strand shading** from the cards atlas, which the shader ignored: `prepare_textures.py` packs each strand's
  depth in the groom (R), across the strand (G) and coverage (A) into `Her_Hair_Cards` (ASTC 4x4, so 6x6 blocks don't
  smear strands together). `HairCards.shader` darkens strands that sit under others, varies colour and highlight per
  strand, and tilts the normal across each strand so it shades round, not flat.

`make quest-faces`: the bun and sides are fuller, the bangs denser, strands finer and more separate, and the scalp
by her parting no longer shows in the three-quarter view. Still very dark; lighting from the room (plan step 3) will
matter. Frame cost not yet measured in the headset (`make quest-perf`).

## Step 4: her shirt and shorts (2026-10-22)

The user found her clothes "very low quality": flat white geometry with no texture, because Epic's export has none
for the outfit and even its most detailed shirt is smooth. Done in Blender, no Unreal:
- **Folds:** `scripts/blender/bake_clothes.py` drapes the detailed garments (SkeletalMesh_LOD0) on her with Blender's
  cloth simulation and bakes the result as a normal map onto the ones she wears (LOD1). Hung freely from the shoulders
  and waistband, they exploded (the export's 24 panels are separate pieces until their seams are welded) and then
  fell off her like sacks: the export cut her torso away under the shirt, so there was nothing to rest on. Held
  softly to their fit instead (looser towards the hems) and 2.5% larger, the surplus buckles into soft folds; the
  fabric moves 1 mm (median), 11 mm at most.
- **Seams and hems** from the garments' own construction: the seams are where the panels' copies of a vertex coincide;
  the hems and bands are separate panels folded double (an opposite-facing layer within 6 mm), tucked under each main
  panel's edge.
- **Maps** (`prepare_textures.py`, `Her_Shirt_*`, `Her_Shorts_*`): normals are the drape's longer folds (its
  triangle-sized crinkle blurred out, softened over the stiff hem bands, dropped where the bake hit a hem's hidden
  layer), plus a groove at each seam with the slight ridge of the allowance beside it, slightly raised hems, and a fine
  grain along the fabric. Colour is her previous colours with that grain as marl (heather on the shorts), a little
  darker in seams and partly shaded by ambient occlusion. Occlusion map: in full (ambient only, in URP). Cotton
  smoothness 0.15. Normals at ASTC 4x4 (the seams are a few texels wide), colour and occlusion 6x6; about 17 MB
  of textures on the headset.

`make quest-clothes` renders them at headset resolution and close up ([before and after](images/fidelity-clothes.jpg)).
Her shirt now reads as soft cotton with folds that catch the light, seams and hem edges show, and the shorts read as
heather jersey. The first version's folds were too strong and fine, and read as crumpled paper. Not yet seen in the
headset.

## Hands (2026-10-22)

The user saw her hands "folded in on themselves". Two causes were candidates:
- **Her finger motion:** BEAT's finger capture splays and hyper-extends her fingers and cups her palms backwards
  (`make quest-strip PART=hands`). This was it: the Fingers layer now holds her hands 75% relaxed
  (docs/animations.md, commit 5ace6d7).
- **Her hand skinning:** the build folds Epic's finger crease and bulge helpers and forearm twist joints into the
  nearest kept joint (at body LOD1, about half the forearm and hand weight sat on folded joints). Tried: weights for
  the forearms and hands interpolated from body LOD2 (authored for a skeleton without the helpers), plus the four
  forearm twist joints kept and driven by the hand's turn. `make quest-hands` (relaxed, fist, palm down, palm up,
  with the skin's mean stretch against rest) measured 2.5 / 7.8 / 2.9 / 2.9 % against 2.6 / 7.9 / 3.1 / 3.1 % for
  the folded weights, and side-by-side renders in Blender looked the same in a fist; twisted, the twist joints spread
  the turn but thinned the forearm. No visible gain for four more bones and a script, so it was reverted. Unity's
  humanoid already splits a forearm turn between elbow and wrist.

After the next headset test her thumbs were still "pushed in". The relaxed pose was the cause: the Mixamo idle's
hands retarget onto her with each thumb's first joint far past its range, folding it into the palm. Her relaxed hand
is now her own set of finger muscles (`BodyAnimation.RelaxedHands`, docs/animations.md).

## Plan

In order of what the baseline shows. Each step gets a new `make quest-faces` and `make quest-perf` run, added
here:
1. ~~**Hair**~~: done (step 1 above).
2. **Eyes:** the occlusion shell and tear line back, as cheap blended layers; a wetter eye highlight.
3. **Lighting:** ambient and key light taken from the room (the passthrough camera's brightness and colour), and
   a soft contact shadow on the floor.
4. **Skin:** a mobile skin shader with pre-integrated subsurface scattering, a second specular lobe, and cavity
   and AO from the MetaHuman maps; lips with their own gloss.
5. **Detail:** ~~face LOD and ASTC 4×4~~ done (step 2); ~~textured clothes~~ done (step 4); still to do: body and
   clothes LOD0 if the headset allows.
6. ~~**Mouth**~~: done 2026-10-22, from the sounds in her own voice on the Mac rather than uLipSync on the headset
   (protocol/README.md "Mouth", decisions row 31). Before/after videos: `make quest-mouth`.
