# Imports

Drop folders for raw assets, outside `Assets/` so Unity doesn't import them with default settings. Everything here
except this file is git-ignored; the import scripts copy what they need into `Assets/`, and those copies are
committed.

- `Mixamo/`: her animations and the Y Bot stand-in (`docs/animations.md`), imported by `make quest-animations`.
- `MetaHuman/`: her MetaHuman export from Unreal (`docs/avatar-pipeline.md`), baked and optimized by Claude's scripts.
