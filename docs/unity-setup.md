# Unity and headset setup

Your steps for the M5 body (`docs/m5-body.md`). Do them in order and report back after each block, especially what
`adb devices` prints and which Unity version you installed. Claude builds the server side in the meantime, and
creates the Unity project itself once Unity is installed.

She runs as an app **on the Quest 3S** (standalone Android build); the AI stays on the Mac. Quest Link isn't an
option: it's Windows-only and would need both computers running at once.

## A. Headset (Quest 3S)

1. **Update it:** headset Settings → General → Software update.
2. **Developer account:** sign in at [developers.meta.com/horizon](https://developers.meta.com/horizon) with the
   same Meta account as the headset. Create a developer organization (team), then complete account verification
   (Developer Dashboard → Verification). Meta requires you to be 18 or older.
3. **Developer mode:** Meta Horizon phone app → headset icon → your Quest 3S → Headset settings → Developer mode → on.
   Restart the headset. (Some app versions label it Devices → your headset → Developer mode.)
4. **Cable:** use a **USB-C data cable**. The one in the box only charges. Plug the headset into the Mac, put it on,
   and accept "Allow USB debugging" → "Always allow from this computer". Then run:
   ```bash
   adb devices
   ```
   It should list one device ending in `device` (not `unauthorized`). adb is already installed.
5. **Space Setup in her room:** headset Settings → Physical space → Space setup. Scan the whole room. Check that the
   couch, table and chairs are marked as furniture, and add or relabel any it missed. She can only walk to, sit on
   or look at what's marked here.
6. **Meta Quest Developer Hub** for Mac (free, [downloads](https://developers.meta.com/horizon/downloads)). It casts
   the headset view to the Mac and installs the OVR Metrics Tool, the frame-rate overlay used for the performance check.
7. **Same Wi-Fi:** headset and Mac on the same network, 5 or 6 GHz if you have it. When macOS asks whether
   `livekit-server` may accept incoming connections, allow it.

If the developer-mode toggle fails even with a verified account, tell Claude: some users hit a
[known problem on Meta's side](https://developers.meta.com/horizon/feedback/vr/investigations/1140973032424639/).

## B. Unity

1. Install [Unity Hub](https://unity.com/download), sign in with a free Unity ID, and add a **Personal** licence
   (Hub → Settings → Licenses → Add).
2. Hub → Installs → Install Editor → **Unity 6.3 LTS** (the newest 6000.3.x). Tick **Android Build Support** with
   **OpenJDK** and **Android SDK & NDK Tools**. Nothing else is needed.
   - Not 6.5: Meta's URP doesn't support it yet. Not 6.0: its support ends this month. Meta XR SDK 207 needs at least
     6000.0.66f2.
3. Don't create a project. Claude creates `client-unity/` from the terminal, then asks you to open it once and click
   **Fix All** in Meta's Project Setup Tool.

After that, Claude builds and installs the app from the terminal (`make quest-build`, `make quest-install`). Close
the Unity Editor while a build runs (Unity locks an open project), then put the headset on.

## C. Unreal Engine and MetaHuman (once, to make her)

1. Install the [Epic Games Launcher](https://store.epicgames.com/download) for Mac and sign in with a free Epic account.
2. Unreal Engine → Library → install **5.8**. In the install **Options**, tick **MetaHuman Core Data**. You can
   untick the Android, iOS and Linux targets to save space. Expect roughly 60–100 GB.
3. Stop there. The steps inside Unreal are in `docs/avatar-pipeline.md`.

Unreal is only for making her. Once her files are exported, it can be uninstalled; nothing at runtime needs it.

## D. Later

- A free Adobe ID for [Mixamo](https://www.mixamo.com) animations. Claude lists the clips to download.
- Claude installs Blender (`brew install --cask blender`) and `livekit-server` (`brew install livekit`) itself.

Sources (checked 2026-10-16): [Meta device setup](https://developers.meta.com/horizon/documentation/unity/unity-env-device-setup),
[Meta XR Core SDK 203 (Unity minimum)](https://developers.meta.com/horizon/downloads/package/meta-xr-core-sdk/203.0/),
[Unity 6 support](https://unity.com/releases/unity-6/support),
[Getting started with MetaHuman Creator](https://dev.epicgames.com/documentation/metahuman/getting-started-with-metahuman-creator-in-unreal-engine).
