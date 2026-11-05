"""Copy the vendor's simulator config and select its documented JPG passthrough fallback."""

import argparse
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, help="MetaXRSimulator.app location")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/simulator-config/sim_core_configuration.json")
    args = parser.parse_args()
    candidates = [Path("/Applications/MetaXRSimulator.app"),
                  Path.home() / "Applications/MetaXRSimulator.app"]
    if os.environ.get("META_XR_SIMULATOR_APP"):
        candidates.insert(0, Path(os.environ["META_XR_SIMULATOR_APP"]))
    if args.app:
        candidates = [args.app]
    relative = Path("Contents/Resources/MetaXRSimulator/config")
    source = next((app / relative for app in candidates
                   if (app / relative / "sim_core_configuration.json").is_file()), None)
    if source is None:
        parser.error("Simulator config not found. Set META_XR_SIMULATOR_APP or pass --app.")
    output = args.output.expanduser().resolve()
    source = source.resolve()
    if output == source or source in output.parents:
        parser.error("Output must be outside the installed simulator's config directory.")
    if output.parent == source or output.parent in source.parents:
        parser.error("Output directory cannot contain the simulator's source config.")
    # Relative tracking and hand data paths must continue to resolve beside the generated config.
    shutil.copytree(source, output.parent, dirs_exist_ok=True)
    config = json.loads((source / "sim_core_configuration.json").read_text())
    config["ses_texture_format"] = "jpg"
    output.write_text(json.dumps(config, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
