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
| `nod.fbx` | Head Nod Yes | |
| `shake_head.fbx` | Shaking Head No | |
| `shrug.fbx` | Shrugging | |
| `wave.fbx` | Waving | a small, casual wave |
| `point.fbx` | Pointing | |
| `laugh.fbx` | Laughing | |
| `talking_1.fbx` | Talking | beat gestures while she speaks |
| `talking_2.fbx` | Sitting Talking | her upper body when she talks seated |

Pick relaxed, natural-looking takes over big theatrical ones: she's someone hanging out in your room, not a game
character. That's a taste call, so trust your eye.
