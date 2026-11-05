.PHONY: setup models up voice omni-ab voice-smoke gesture-spike livekit headset body-smoke csharp quest-setup quest-scene quest-animations quest-poses quest-faces quest-clothes quest-arms quest-hands quest-mouth quest-mouth-timing quest-strip quest-gestures quest-perf quest-her quest-build quest-install quest-run quest-logs bench persona-check test check

# Keep every download inside the repo: model weights, Hugging Face caches, and uv's managed Python.
# (uv's package cache is set in pyproject.toml.)
export HF_HOME := $(CURDIR)/models/.hf-home
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.uv/python
# This Mac's address on the LAN (the default route's interface): what the headset dials. Same as server/voice/bot.py.
# The Unity editor the client project was made with (client-unity/ProjectSettings/ProjectVersion.txt).
UNITY_VERSION = $(shell sed -n 's/^m_EditorVersion: //p' client-unity/ProjectSettings/ProjectVersion.txt 2>/dev/null)
UNITY ?= /Applications/Unity/Hub/Editor/$(UNITY_VERSION)/Unity.app/Contents/MacOS/Unity
UNITY_BATCH = $(UNITY) -batchmode -nographics -projectPath client-unity -quit -logFile -
QUEST_APP = com.silverhand.companion
LAN_IP = $(shell python3 -c 'import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("10.255.255.255", 1)); print(s.getsockname()[0])')

setup:  ## install Python 3.12 + all server dependencies into .venv
	@command -v uv >/dev/null || { echo "uv not found: brew install uv"; exit 1; }
	uv sync
	@mkdir -p data/metrics models

models:  ## download every configured model (Qwen3-Omni, MiniCPM-o, Parakeet, lips) into models/
	uv run python -m scripts.download_models

check:  ## print machine + environment facts
	uv run python -m scripts.check_env

# MODEL=qwen|minicpm on up, voice, headset, voice-smoke and persona-check: which model hears, writes and speaks
# (default omni.model in server/config.yaml: qwen).
MODEL_ENV = $(if $(MODEL),SILVERHAND_MODEL=$(MODEL))

up:  ## (re)start everything she needs on this Mac in one terminal: LiveKit, then her voice bot; Ctrl-C stops both. MODEL=qwen|minicpm
	@$(MODEL_ENV) scripts/up.sh

voice:  ## voice loop: talk to her in Chrome at http://localhost:7860. MODEL=qwen|minicpm
	$(MODEL_ENV) uv run python -m server.voice.bot

omni-ab:  ## scripted A/B of the two models on recorded turns -> data/omni-ab/ (blind.html to rate them); MODEL= runs one
	uv run python -m scripts.omni_ab $(MODEL)

livekit:  ## the LiveKit server for the headset (dev keys, LAN only); leave it running in its own terminal
	@command -v livekit-server >/dev/null || { echo "livekit-server not found: brew install livekit"; exit 1; }
	livekit-server --dev --bind 0.0.0.0 --node-ip $(LAN_IP)

headset:  ## voice loop reachable from the Quest over LiveKit (needs `make livekit`); Chrome still works. MODEL=qwen|minicpm
	$(MODEL_ENV) uv run python -m server.voice.bot --headset

body-smoke:  ## fake headset over LiveKit: room + poses + recorded speech in; checks her audio, intents and timing
	uv run python -m scripts.body_smoke

csharp:  ## regenerate the Unity client's protocol classes (server/protocol/messages.py) and motion table (protocol/motions.yaml)
	uv run python -m scripts.gen_csharp

quest-setup:  ## apply the Quest project settings to client-unity/ (close the Unity Editor first)
	$(UNITY_BATCH) -executeMethod Silverhand.Editor.ProjectSetup.Configure

.PHONY: sim-check sim-config sim-setup sim-open sim-baseline sim-seat-sweep sim-voice-probe
SIM_CONFIG ?= $(CURDIR)/data/simulator-config/sim_core_configuration.json

sim-config:  ## copy simulator configuration locally and select JPG passthrough for macOS
	python3 scripts/prepare_simulator.py --output "$(SIM_CONFIG)"

.PHONY: metal-check
metal-check:  ## native Apple Metal queue/event diagnostic; run outside a restrictive sandbox
	swift scripts/check_metal.swift

sim-check:  ## check simulator prerequisites without loading AI models
	UNITY="$(UNITY)" python3 scripts/check_simulator.py

sim-setup:  ## enable desktop OpenXR for Meta XR Simulator (close the Editor first)
	"$(UNITY)" -batchmode -nographics -buildTarget StandaloneOSX -projectPath client-unity -quit -logFile - -executeMethod Silverhand.Editor.ProjectSetup.ConfigureSimulator

sim-open: sim-config  ## open the existing scene in the macOS Editor; see docs/simulator-setup.md
	META_XRSIM_CONFIG_JSON="$(SIM_CONFIG)" "$(UNITY)" -buildTarget StandaloneOSX -projectPath client-unity -executeMethod Silverhand.Editor.ProjectSetup.OpenSimulatorScene

sim-baseline: sim-config  ## open Main, enter Play Mode and export model-free motor checks (close the Editor first)
	META_XRSIM_CONFIG_JSON="$(SIM_CONFIG)" "$(UNITY)" -buildTarget StandaloneOSX -projectPath client-unity -executeMethod Silverhand.Editor.SimulatorTuning.StartBaseline

sim-seat-sweep: sim-config  ## test temporary seat heights/yaws and mid-sit recovery (close the Editor first)
	META_XRSIM_CONFIG_JSON="$(SIM_CONFIG)" "$(UNITY)" -buildTarget StandaloneOSX -projectPath client-unity -executeMethod Silverhand.Editor.SimulatorTuning.StartSeatSweep

sim-voice-probe:  ## recorded speech with real Unity motors; launch Unity with SILVERHAND_EDITOR_NO_MIC=1 first
	uv run python -m scripts.simulator_voice_probe

quest-scene:  ## (re)build the main scene and run Meta's setup fixes, with this Mac's LAN IP baked in (close the Editor first)
	SILVERHAND_SERVER=$(LAN_IP) $(UNITY_BATCH) -executeMethod Silverhand.Editor.SceneBuilder.Create

BEAT = client-unity/Imports/Mocap/BEAT

# The BEAT clips are cut and converted only when a recording or the scripts change: regenerated FBXs differ byte for
# byte even when nothing in them did, and Git LFS would store every copy.
$(BEAT)/FBX/.built: $(wildcard $(BEAT)/*.bvh) scripts/avatar/beat_segments.py scripts/blender/beat_clips.py
	uv run python -m scripts.avatar.beat_segments
	blender -b --factory-startup -P scripts/blender/beat_clips.py
	touch $@

quest-animations: $(if $(wildcard $(BEAT)/*.bvh),$(BEAT)/FBX/.built)  ## import the Mixamo downloads and the BEAT conversation mocap (docs/animations.md) and build her animator; then make quest-scene
	$(UNITY_BATCH) -executeMethod Silverhand.Editor.BodyAnimation.ImportAndBuild

quest-poses:  ## render her in a few frames of some clips (SILVERHAND_POSE_CLIPS=calm_00,talk_00) to client-unity/Imports/Checks/poses.png
	$(UNITY) -batchmode -projectPath client-unity -quit -logFile - -executeMethod Silverhand.Editor.PoseCheck.Render

quest-faces:  ## render her face as the headset resolves it (SILVERHAND_PPD=20) to client-unity/Imports/Checks/faces.png (docs/avatar-fidelity.md)
	$(UNITY) -batchmode -projectPath client-unity -quit -logFile - -executeMethod Silverhand.Editor.PoseCheck.Faces

quest-clothes:  ## her shirt and shorts at the headset's resolution and close up (NAME=clothes-before) -> client-unity/Imports/Checks/clothes.png
	SILVERHAND_CHECK_NAME=$(or $(NAME),clothes) $(UNITY) -batchmode -projectPath client-unity -quit -logFile - -executeMethod Silverhand.Editor.PoseCheck.Clothes

quest-arms:  ## how much her arms are up and moving in each conversation clip, at a few QuietArms weights (ARMS=0,0.4,0.6,0.85)
	SILVERHAND_ARMS=$(ARMS) $(UNITY_BATCH) -executeMethod Silverhand.Editor.PoseCheck.Arms

quest-hands:  ## her hands relaxed, in a fist, and turned palm down and up -> client-unity/Imports/Checks/hands.png
	$(UNITY) -batchmode -projectPath client-unity -quit -logFile - -executeMethod Silverhand.Editor.PoseCheck.Hands

quest-mouth:  ## her lips on her recorded replies, before and after lip-sync (server/voice/mouth.py) -> data/mouth-check/reply-N.mp4
	uv run python -m scripts.mouth_check
	$(UNITY) -batchmode -projectPath client-unity -quit -logFile - -executeMethod Silverhand.Editor.PoseCheck.Mouth
	uv run python -m scripts.mouth_check --video

quest-mouth-timing:  ## replay a captured session (body_smoke.py --recorded --capture) through the headset's mouth timing, and score it
	$(UNITY_BATCH) -executeMethod Silverhand.Editor.MouthTiming.Run
	uv run python -m scripts.mouth_timing

quest-strip:  ## frames of one clip on her, close up: CLIP=talk_00 FROM=2 STEP=0.1 FRAMES=8 PART=chest|hands WINDOW=0.32 (m, hands) -> client-unity/Imports/Checks/strip.png
	SILVERHAND_STRIP_CLIP=$(CLIP) SILVERHAND_STRIP_FROM=$(FROM) SILVERHAND_STRIP_STEP=$(STEP) SILVERHAND_STRIP_FRAMES=$(FRAMES) SILVERHAND_STRIP_PART=$(PART) SILVERHAND_STRIP_WINDOW=$(WINDOW) \
	$(UNITY) -batchmode -projectPath client-unity -quit -logFile - -executeMethod Silverhand.Editor.PoseCheck.Strip

quest-gestures:  ## render her bone-level gestures at their peaks to client-unity/Imports/Checks/gestures.png (docs/animations.md)
	$(UNITY) -batchmode -projectPath client-unity -quit -logFile - -executeMethod Silverhand.Editor.PoseCheck.Gestures

quest-perf:  ## measure her frame cost on the headset for SECS seconds (default 90) while you look at her and talk (docs/avatar-fidelity.md)
	uv run python -m scripts.quest_perf --secs $(or $(SECS),90) $(if $(LABEL),--label $(LABEL))

CLOTHES = client-unity/Imports/MetaHuman/Baked/clothes
$(CLOTHES)/clothes.json: client-unity/Imports/MetaHuman/Meshes/SilverhandAvatar.fbx scripts/blender/bake_clothes.py
	blender -b --factory-startup -P scripts/blender/bake_clothes.py

quest-her: $(CLOTHES)/clothes.json  ## bake + assemble her MetaHuman (docs/avatar-pipeline.md) and import it into Unity; then make quest-scene
	uv run python -m scripts.avatar.bake_face
	blender -b --factory-startup -P scripts/blender/build_avatar.py
	uv run python -m scripts.avatar.prepare_textures
	$(UNITY_BATCH) -executeMethod Silverhand.Editor.HerAvatar.Import

quest-build:  ## build client-unity/Builds/silverhand.apk (close the Unity Editor first; SILVERHAND_DEV=1 for a dev build)
	$(UNITY_BATCH) -executeMethod Silverhand.Editor.Build.Quest

quest-install:  ## install the APK on the headset over USB
	adb install -r client-unity/Builds/silverhand.apk

quest-run:  ## start the app on the headset
	adb shell am start -n $(QUEST_APP)/com.unity3d.player.UnityPlayerGameActivity

quest-logs:  ## the app's Unity logs from the headset
	adb logcat -s Unity:V LiveKit:V AndroidRuntime:E

voice-smoke:  ## scripted voice test: recorded user speech in; her replies timed, checked for stalls, transcribed back. MODEL=
	$(MODEL_ENV) uv run python -m scripts.voice_smoke

persona-check:  ## scripted prompts that test for assistant habits and willingness to disagree (text only). MODEL=
	$(MODEL_ENV) uv run python -m scripts.persona_check

gesture-spike:  ## generated-gesture experiment (PLAN.md M8b): StreamTalk on her replies -> side-by-side videos in data/gesture-spike
	models/gesture/.venv/bin/python scripts/gesture_spike.py --device cpu mps
	blender -b --factory-startup -P scripts/blender/smplx_clips.py -- client-unity/Imports/Mocap/StreamTalk/FBX data/gesture-spike/mps/reply-*.npz
	$(UNITY) -batchmode -projectPath client-unity -quit -logFile - -executeMethod Silverhand.Editor.GestureSpike.ImportAndRender
	models/gesture/.venv/bin/python scripts/gesture_spike.py --video

bench:  ## p50/p90 latency per pipeline stage
	uv run python -m server.metrics.bench

test:
	uv run pytest -q

.PHONY: memory-list memory-smoke
memory-list:  ## inspect the active profile's locally saved facts
	uv run python -m server.memory.cli list

memory-smoke:  ## synthetic cross-session persistence/correction/forgetting checks and retrieval timings; no models
	uv run python -m scripts.memory_smoke
