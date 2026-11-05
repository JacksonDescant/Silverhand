"""Check the headset-free client prerequisites using only the Python standard library."""

import os
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    errors = []

    def check(label: str, ok: bool, fix: str) -> None:
        print(f"{'OK' if ok else 'MISSING'}  {label}")
        if not ok:
            errors.append(fix)

    check("Apple Silicon macOS", platform.system() == "Darwin" and platform.machine() == "arm64",
          "Use an Apple Silicon Mac for Meta XR Simulator.")
    version = next(line.split(": ", 1)[1] for line in
                   (ROOT / "client-unity/ProjectSettings/ProjectVersion.txt").read_text().splitlines()
                   if line.startswith("m_EditorVersion: "))
    editor = Path(os.environ.get("UNITY", f"/Applications/Unity/Hub/Editor/{version}/Unity.app/Contents/MacOS/Unity"))
    check(f"Unity {version}: {editor}", editor.is_file(),
          f"Install Unity {version} (Apple Silicon) through Unity Hub, or set UNITY to its executable path.")
    candidates = [Path("/Applications/MetaXRSimulator.app"),
                  Path.home() / "Applications/MetaXRSimulator.app"]
    if os.environ.get("META_XR_SIMULATOR_APP"):
        candidates.insert(0, Path(os.environ["META_XR_SIMULATOR_APP"]))
    check("Meta XR Simulator app", any(p.is_dir() for p in candidates),
          "Install Meta XR Simulator (Mac ARM); see docs/simulator-setup.md. "
          "For a custom location set META_XR_SIMULATOR_APP.")
    # A successful Git clone can leave valid-looking filenames containing only LFS pointers.
    pointers = []
    for path in (ROOT / "client-unity/Assets").rglob("*"):
        if path.is_file() and path.stat().st_size < 1024:
            if path.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1"):
                pointers.append(path)
    check(f"Avatar/animation assets ({len(pointers)} LFS pointers remaining)", not pointers,
          "Install Git LFS, then run git lfs install --local && git lfs pull.")
    for command in ("uv", "livekit-server"):
        print(f"{'OK' if shutil.which(command) else 'OPTIONAL'}  {command} (needed for live conversation)")
    print("\n" + "\n".join(errors) if errors else "\nClient prerequisites found. Configure OpenXR with make sim-setup.")
    print("Runtime selection, Unity license, microphone access and synthetic room loading must still be checked in Play Mode.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
