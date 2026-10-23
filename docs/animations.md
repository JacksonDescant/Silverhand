# Her animations (Mixamo)

Body motion comes from Mixamo (free with an Adobe ID). The clips are retargeted through Unity's Humanoid rig, so
the same files drive the stand-in now and the MetaHuman later. Downloading needs your Adobe sign-in, so this step
is yours; Claude imports, sets up and wires everything after that.

## Download settings

1. Go to [mixamo.com](https://www.mixamo.com) and sign in with a free Adobe ID.
2. **The stand-in body first:** Characters tab → search **Y Bot** → select it → Download: Format **FBX for Unity
   (.fbx)**, Pose **T-pose**. Save it as `YBot.fbx`.
3. **Then each clip below:** Animations tab → search the term → pick the closest match (preview it on Y Bot) →
   Download with Format **FBX for Unity**, Skin **Without Skin**, Frames per second **30**, Keyframe Reduction
   **none**. For clips marked *in place*, tick **In Place** before downloading (if the clip has that box).
4. Put everything in `client-unity/Imports/Mixamo/` in the repo, and tell Claude when it's there. Mixamo's own
   names (`YBot@Breathing Idle.fbx`) are fine: the importer maps them to the names in the first column
   (`BodyAnimation.MixamoNames`).

That folder is git-ignored: `make quest-animations` copies the files into `client-unity/Assets/`, and those copies
are what get committed (Git LFS). It's outside `Assets/` so Unity doesn't import the raw files with its default
settings first. Mixamo's terms don't allow redistributing the files, so keep the repo private while they're in it.

If a search term finds nothing close, skip it and say which; nothing is blocked by one missing clip.

## The clips

| File name | Search term | Notes |
|---|---|---|
| `idle_breathing.fbx` | Breathing Idle | her default stance |
| `idle_weight_shift.fbx` | Idle (one that shifts weight) | variety, so she isn't frozen |
| `idle_look_around.fbx` | Looking Around | for lulls |
| `walk.fbx` | Walking | *in place*; a relaxed walk, not a stride |
| `walk_start.fbx` | Start Walking | *in place* if offered |
| `walk_stop.fbx` | Stop Walking | *in place* if offered |
| `turn_left.fbx` | Left Turn 90 | turning on the spot |
| `turn_right.fbx` | Right Turn 90 | |
| `stand_to_sit.fbx` | Stand To Sit | sitting down on a couch/chair |
| `sitting_idle.fbx` | Sitting Idle | |
| `sit_to_stand.fbx` | Sit To Stand | |
| `lean_wall.fbx` | Leaning (against a wall, idle) | for lean_on |
| `nod.fbx` | Head Nod Yes | not used: nods are BoneGestures (below) |
| `shake_head.fbx` | Shaking Head No | not used (BoneGestures) |
| `shrug.fbx` | Shrugging | not used (BoneGestures) |
| `wave.fbx` | Waving | a small, casual wave |
| `point.fbx` | Pointing | |
| `laugh.fbx` | Laughing | not used (BoneGestures) |
| `talking_1.fbx` | Talking | beat gestures while she speaks |
| `talking_2.fbx` | Sitting Talking | her upper body when she talks seated |

Pick relaxed, natural-looking takes over big theatrical ones: she's someone hanging out in your room, not a game
character. That's a taste call, so trust your eye.

## Her standing body: conversation mocap (BEAT)

Mixamo's idle and talking clips read as acted, so while she stands still her whole body plays **real conversation
motion capture** instead: Sophie, one of the speakers in BEAT ([huggingface.co/datasets/H-Liu1997/BEAT](https://huggingface.co/datasets/H-Liu1997/BEAT),
Apache-2.0 on its card), in two 10-minute conversations (`7_sophie_1_1_1`, `7_sophie_1_2_2`: BVH at 120 fps, a
word-level TextGrid and the audio). They live in `client-unity/Imports/Mocap/BEAT/` (git-ignored, ~330 MB).

`make quest-animations` cuts and converts them before importing:
1. `scripts/avatar/beat_segments.py` cuts 16 **talking** clips (8-15 s pieces of her speech runs, the ones with the
   most typical arm motion) and 16 **calm** clips (the 8 s stretches where her arms move least). BEAT records only
   the speaker, who talks ~85% of the time and never pauses longer than 1.6 s, so there's no true listening to cut;
   the calm clips stand in. Each clip is centred, faced forward, put on the floor and written as a 30 fps BVH to
   `Clips/`, with `segments.json` listing where each came from.
2. `scripts/blender/beat_clips.py` turns each into an armature-only FBX in `FBX/` (metres).
3. `BodyAnimation.ImportMocap` copies them to `Assets/Silverhand/Animations/BEAT/` as in-place Humanoid clips (bones
   mapped by name: Unity's guess swaps her thumbs and index fingers) on a full-body **Stance** layer.

At runtime `HumanoidBody` fades the Stance layer in whenever she stands still (out for walking, turning, sitting and
leaning) and crossfades over 1 s from clip to clip: a calm one while she's quiet, a talking one while her voice
plays, another of the same kind before each ends. Sophie holds her hands up in front of her nearly all the time,
even in the calm clips (`make quest-arms`: her wrists 20-25 cm above her hips in every clip), which read as "arms up
much too often, moving whether she's talking or not" (2026-10-22). So a **QuietArms** layer settles her arms toward
Mixamo's resting pose: 90% while she's quiet (`quietArms`) and 80% while she talks (`talkingArms`), except while she
gestures (`gesturingArms`, 35%). She gestures with half the phrases she starts (her voice after a pause of about half
a second, `gestureChance`), for 1.2-3 s: her hands come up in about a third of a second and settle over most of one,
and her wrists sit at her hips at rest, 12 cm above them gesturing. Gaze IK and the gesture clips play on top.

Her fingers hold a relaxed pose 75% over the mocap's (a **Fingers** layer; BEAT's finger capture splays and
hyper-extends them): `RelaxedHands.anim`, made by `BodyAnimation.RelaxedHands` from a table of finger muscles (fingers
gently curled, a little more toward the little finger, the thumb along the index finger). It used to be the Mixamo
idle's hands, which retarget onto her with the thumb's first joint at -1.8 and -2.6 (its range is -1 to 1): her thumbs
folded flat into her palms. `make quest-strip PART=hands WINDOW=0.2` with `SILVERHAND_STRIP_ARMS=0.9
SILVERHAND_STRIP_FINGERS=0.75` renders her hands as they play.

`make quest-poses` renders her in a few frames of any clips to `client-unity/Imports/Checks/poses.png`
(`SILVERHAND_POSE_CLIPS=talk_02,calm_07@0.4/2.4/4.2/7.3` picks clips and, optionally, the seconds), so a clip can be
checked without the headset.

Sitting still uses Mixamo (`sitting_idle`, `talking_2`); BEAT has no seated recordings.

## Gaze

Her head and eyes follow one point by humanoid IK (`HumanoidBody`: head 45%, eyes fully), on the user unless the
director or her brain sends her gaze elsewhere. Her head "kind of jerks around from time to time" (2026-10-23). The
look point glided through the room toward each new target, so on a glance from the user to something behind her it
passed half a metre from her head and her look swung round at over 1,000 degrees a second. Crossing 110 degrees off
her front, the look-at weight also switched between 1 and 0.3 in a frame, and every eye saccade (every 0.35-1.4 s)
moved the look point, so her head twitched with it. Now:
- her gaze is smoothed as a direction from her eyes, at most 240 degrees a second side to side, and reaches at most
  100 degrees either side of her front;
- the look-at weight eases from 1 to 0.6 between 70 and 100 degrees;
- saccades turn only her eyes, after the IK;
- in a lull the director glances only at things within 100 degrees of her front (`body.gaze.glance_reach_deg`).

## Gestures

Mixamo's nod, head-shake, shrug and laugh clips took over her whole upper body with one canned take, and the user
picked gestures as one of the most unnatural parts of her (2026-10-17). Now:
- **BoneGestures** (`Scripts/Body/BoneGestures.cs`): nod, shake_head, shrug, laugh, chuckle, sigh and gasp are a
  few degrees added to her neck, head, chest and shoulders after the Animator and gaze have run. Their size and pace
  vary every time, so the conversation mocap underneath keeps going. The director's listening nods are about half
  the size of the nods she chooses.
- **Wave and point** stay Mixamo clips, on a right-arm mask: the rest of her keeps the mocap and her gaze. Mixamo's
  point is a *left*-arm clip, so on the right-arm layer it never showed (found 2026-10-22); its state now plays
  mirrored. A point's hand is aimed along the line to its target by IK, and she looks where she points or waves.

Her BEAT clips' little fingers were mapped as "Pinky", which isn't a Unity humanoid bone, so they never moved
with the mocap; since 2026-10-22 they're mapped as "Little" (`BodyAnimation.MocapBones`).

All of them are listed, with their phases, in `protocol/motions.yaml` (her motion vocabulary; protocol/README.md
"Motions"): a preparation up to the stroke, an optional hold, a retraction. The server sends a gesture its
preparation early so the stroke lands on her word, and the headset stretches or squeezes the preparation to fit.
Cut off mid-sentence, she lets every gesture go in 0.2 s. A clip motion's `clip_start`, `stroke_at`, `stroke_end`
and `clip_end` were measured from the right hand's height and reach in the clip (Blender, headless); a bone motion's
`prep` and `retract` match the peaks of its curve in `BoneGestures.Apply`. `make quest-gestures` renders every bone
gesture at its stroke.

## Her mouth: the sounds she makes

Her lips follow the phonemes in her own voice, worked out on the Mac and played in time with her audio on the headset
(protocol/README.md "Mouth"). The viseme targets in `server/voice/mouth.py` (`TARGETS`) are tuned by eye with
`make quest-mouth`, which renders her face on her recorded replies next to the old loudness-only jaw.

On the headset, tracks are placed on the audio clock by the sounds her voice meter hears and the pauses between
chunks (protocol/README.md "Mouth"), and without one her jaw follows the meter's loudness: no meter, no mouth. The meter has to sit after LiveKit's audio
probe on her voice, and LiveKit re-adds that probe, at the end, whenever Unity's audio configuration changes. Her
face reused the first meter on her voice, which such a restart leaves in front of the probe, hearing silence; her
mouth didn't move at all on 2026-10-23 (the likely cause, found in the code: the headset log of that session had
rolled over). `SilverhandConnection` now keeps the one meter behind the probe, re-adding it when needed ("her voice meter re-added" in the headset log). Each time she stops talking the headset logs her voice's
peak and how much of the time her lips came from the Mac's tracks ("[Silverhand] mouth:", `make quest-logs`).

Even then, no track had ever played on the headset: its onset rule never fired on a real voice (2026-10-23). The
before/after videos (`make quest-mouth`) drive her face from the tracks directly, so they never tested how the
headset times them. `make quest-mouth-timing` does: it replays a session the fake headset captured through the
headset's onset detection and track timing, and scores the result against where each track really belongs (the
Mac's lip-sync run on the audio as received). On one 84 s capture: lips in time with her voice 65% of the time,
up to 83 ms early 24%, loudness only 10% (it was 0%, 0%, 100%). With each chunk's lips sent in sections while its
audio is made (55 s capture): 81% in time, 13% off, 6% loudness, the first ~0.3 s of each reply.

## Her face: recorded with her body (BEAT)

BEAT captured the speaker's face too: ARKit blendshape weights at 60 fps, in each recording's `.json` (34 MB
each, downloaded 2026-10-17). `beat_segments.py` cuts each clip's face along with its body into `face.json` (30 fps,
one byte per shape per frame), and `BodyAnimation.ImportMocap` copies it to `Assets/Silverhand/Animations/BEAT/`.
`FaceDriver` plays the face of whichever conversation clip her body is playing, crossfading with it. While she
walks, sits or leans, it keeps playing the last clip's face on its own clock. It takes her brows, blinks, squints,
cheeks, sneers, smiles, frowns and dimples, at 1.25× (phone-captured weights are small). Her jaw and lips stay
with her own voice, and the brain's emotions add on top. Her upper lids also follow her eyes (down when she
looks down, up when she looks up). `make quest-faces` shows the recorded face at three moments of talk_03.
