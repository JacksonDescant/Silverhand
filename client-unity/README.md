# client-unity

Placeholder for the Unity (Quest 3S, later Android XR glasses) thin client.

- **M4.5:** the transport spike test client goes here. See `docs/transport-spike.md`, and the learning track in `docs/unity-learning.md`.
- **M5:** the body client. It includes the connection manager, `IntentExecutor`, idle and listening behaviors, lip-sync, and the realistic/holographic material toggle.

The client stays thin. It sends mic audio, camera frames, pose and scene anchors, and it renders what the server tells it to. It contains no AI logic.
