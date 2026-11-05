# Develop without a headset (Apple Silicon Mac)

Use Meta XR Simulator with the existing Unity scene. No Quest, USB debugging, Android build, or avatar re-export
is needed. This runs the real client against simulated tracking and room data. The local Python brain is optional
for a visual check; live conversation still needs its models and LiveKit.

## Install once

1. Clone with Git LFS installed, or run `git lfs install --local` and `git lfs pull` after cloning. The committed
   avatar, textures and animation FBXs use LFS; a plain clone without it leaves tiny pointer files.
2. Install [Unity Hub](https://unity.com/download), sign in and activate a free Personal license if eligible.
   Install **6000.3.28f1 for Apple Silicon**, matching `client-unity/ProjectSettings/ProjectVersion.txt`.
   Android Build Support is only needed later for a real Quest build.
3. Download and install the standalone [Meta XR Simulator (Mac ARM)](https://developers.meta.com/vr/downloads/package/meta-xr-simulator-mac-arm/).
   Use standalone **207.1** with SDK **207.0.1**; the old Homebrew guide describes an older distribution.
4. Run `make sim-check`. For custom installations, set `UNITY` to the Unity executable and
   `META_XR_SIMULATOR_APP` to the simulator app directory. These are also accepted by the preflight:

   ```bash
   export UNITY="/path/to/Unity.app/Contents/MacOS/Unity"
   export META_XR_SIMULATOR_APP="/path/to/MetaXRSimulator.app"
   make sim-check
   ```

## Configure and run

Close the Unity Editor, then run from the repository root:

```bash
make sim-setup
make sim-open
```

`sim-setup` enables the OpenXR loader, initialization and supported Meta/Touch features for the **Standalone**
target, and switches the active build target to macOS. The existing Android configuration is retained.
You can also run **Silverhand > Configure Project for Meta XR Simulator** inside the Editor.

In the standalone simulator, enable the top-left **XR Simulator runtime** toggle. In Unity, check
**Project Settings > XR Plug-in Management > Standalone**: OpenXR should be enabled. Resolve applicable
validation errors in the OpenXR settings. If Unity has a Play Mode runtime override, select the simulator there
too (or clear the override to use the active system runtime). Restart Unity after changing OpenXR packages.

Open `Assets/Silverhand/Scenes/Main.unity`. Use the simulator's synthetic environment controls to load a furnished
room before entering Play Mode, so MRUK has a floor and furniture to load. The scene already uses
`DeviceWithPrefabFallback`; verify room loading in the Console rather than assuming fallback supplies a room.
Press Play, use the simulator's head/controller controls, and allow Unity's microphone prompt when you want voice.

The Editor defaults to `127.0.0.1:7860`, so it can reach the brain on the same Mac. An existing
`silverhand.json` in Unity's persistent data directory still overrides this; check the Console if it connects
elsewhere. Quest builds keep their serialized server address. The client keeps running when focus moves to
the simulator window.

For live voice, install `uv` and `livekit-server`, then use the existing server commands in another terminal:

```bash
make setup
make models
make up
```

`make models` downloads large local models; allow roughly 35 GB for the documented stack. Use headphones to
avoid speaker feedback while testing on the Mac. Before the server is running, connection retry messages are
expected; they do not establish whether XR initialized successfully.

## First validation pass

### Version and GPU diagnostics (2026-11-05)

This branch uses Unity 6000.3.28f1 (latest 6.3 LTS patch checked on this date), OpenXR 1.19.0,
Meta XR Core/MRUK 207.0.1 and Meta XR Simulator 207.1. Unity 6000.6.8f1 is also installed on the
development Mac; the project stays on the updated LTS line. See the official
[Unity LTS release](https://unity.com/releases/editor/whats-new/6000.3.28f1) and
[OpenXR changelog](https://docs.unity3d.com/Packages/com.unity.xr.openxr@1.19/changelog/CHANGELOG.html).

The updated project imported and compiled successfully, but Play Mode still shut down XR after
Meta reported `Passthrough is not initialized` followed by `xrEndFrame: XR_ERROR_RUNTIME_FAILURE`.
No updated motor baseline completed. A running synthetic room process alone does not prove its passthrough
images are ready.

The same Mac (M5 Pro, macOS 27.0.1) independently failed Apple's native `makeSharedEvent()` call,
even with Command Line Tools updated to 27.2. With MLX/MLX Metal 0.32.4, 156 server tests passed and
six GPU tests failed with `Failed to create Metal shared event`. These are separate observations;
the connection between the Metal failure and XR passthrough has not been established.

Run `make metal-check` in a normal Terminal with Apple's Command Line Tools installed. It returns a
nonzero status if a Metal device, command queue or shared event cannot be created. A restricted sandbox
can also deny GPU access, so repeat outside it before concluding the OS has a problem. It deliberately
does not gate `sim-check`, since a passing Metal check cannot establish XR readiness.

Apple Software Update offers macOS 27.2 (26B123) on this machine. After saving work and installing/restarting,
repeat `make metal-check`, `make test` and a fresh `make sim-baseline` with a synthetic room loaded.
Do not consider the update a verified fix until those checks finish. If Metal passes but XR still fails,
investigate Meta's synthetic environment/passthrough initialization separately.

### Meta editor asks for an Android SDK on macOS

Meta XR Core's editor tools initialize an ADB helper even for the Standalone target. If you see **Android SDK
not Found**, provide an existing SDK root in Unity's External Tools preferences, or install Google's
[SDK Platform-Tools for Mac](https://developer.android.com/tools/releases/platform-tools) into an SDK directory
and launch Unity with `ANDROID_SDK_ROOT` pointing to its parent (the directory containing `platform-tools/adb`):

```bash
ANDROID_SDK_ROOT="/path/to/android-sdk" make sim-open
```

This supplies the tools used by Meta's editor check. Building an Android APK still requires the complete Android
Build Support module, SDK, NDK and JDK. For simulator testing, keep the active build target on macOS.

### Scene and conversation checks

- Camera pose changes with the simulator controls and the avatar is visible at room scale.
- MRUK reports room anchors, navigation builds, and the avatar stands on the floor.
- With `make up` running, the client joins LiveKit, publishes the microphone and receives her voice.
- Moving focus between Unity and the simulator does not prevent a connection or stop microphone recovery.
- Ask her to approach a labeled couch, sit, stand and look at a table; inspect placement, feet and gaze.
- Speak, interrupt, then speak again; check that voice, gestures and mouth all stop and recover together.

Simulator rendering and timing are development observations. Quest frame rate, real passthrough, physical room
alignment and the headset's audio behavior still require device testing.

Sources: [Meta simulator setup](https://developers.meta.com/horizon/documentation/unity/unity-simulate-xrsim/),
[standalone Mac download](https://developers.meta.com/vr/downloads/package/meta-xr-simulator-mac-arm/),
[Meta's older macOS OpenXR guide](https://github.com/Oculus-VR/homebrew-repo/blob/main/meta-xr-simulator.md).

For repeatable action tests and Play Mode value comparisons without loading AI models, see
[Simulator motor tuning](simulator-tuning.md). Stop Play Mode before editing C# scripts; a native Meta OpenXR
crash was observed during script assembly reload while the simulator was active.
