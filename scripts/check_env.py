"""Print the machine and environment facts that matter for Silverhand, and fail on hard problems.

Usage: make check   (uv run python -m scripts.check_env)
"""

import importlib
import importlib.metadata as md
import platform
import subprocess
import sys

PACKAGES = [
    "mlx", "mlx-vlm", "mlx-audio", "pipecat-ai", "onnxruntime", "pydantic", "pyyaml", "psutil",
]
# Modules the voice pipeline imports; reported as warnings.
IMPORT_CHECKS = [
    ("pipecat.audio.vad.silero", "SileroVADAnalyzer"),
    ("pipecat.audio.turn.smart_turn.local_smart_turn_v3", "LocalSmartTurnAnalyzerV3"),
    ("pipecat.transports.smallwebrtc.transport", "SmallWebRTCTransport"),
    ("mlx_vlm.models.minicpmo", "Model"),
    ("mlx_audio.codec.models.stepaudio2", "StepAudio2Token2Wav"),
]
MIN_MEMORY_GB = 48


def sysctl(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "?"


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    print("== System")
    chip = sysctl("machdep.cpu.brand_string")
    print(f"macOS            {platform.mac_ver()[0] or '?'}")
    print(f"chip             {chip}")
    if platform.machine() != "arm64" or "Apple" not in chip:
        errors.append("not running natively on Apple Silicon (arm64)")

    total_gb = int(sysctl("hw.memsize") or 0) / 2**30
    print(f"memory total     {total_gb:.0f} GB")
    try:
        import psutil
        print(f"memory available {psutil.virtual_memory().available / 2**30:.1f} GB")
    except ImportError:
        warnings.append("psutil not installed; can't report available memory")
    if total_gb < MIN_MEMORY_GB:
        errors.append(f"only {total_gb:.0f} GB RAM; the stack budget assumes 64 GB")

    wired = sysctl("iogpu.wired_limit_mb")
    print(f"GPU wired limit  {wired} MB" + ("  (0 = macOS default, ~75% of RAM)" if wired == "0" else ""))

    print("\n== Python")
    print(f"python           {platform.python_version()}  ({sys.executable})")
    if sys.version_info[:2] != (3, 12):
        errors.append(f"expected Python 3.12, got {platform.python_version()} (run via `uv run`)")

    print("\n== Packages")
    for pkg in PACKAGES:
        try:
            print(f"{pkg:16} {md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"{pkg:16} MISSING")
            errors.append(f"package {pkg} not installed")

    print("\n== MLX / Metal")
    try:
        import mlx.core as mx
        print(f"metal available  {mx.metal.is_available()}")
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        for key in ("device_name", "architecture", "memory_size", "max_recommended_working_set_size"):
            if key in info:
                value = info[key]
                if isinstance(value, int) and value > 2**20:
                    value = f"{value / 2**30:.1f} GB"
                print(f"{key:32} {value}")
        if not mx.metal.is_available():
            errors.append("MLX cannot see the Metal GPU")
    except Exception as e:  # noqa: BLE001 — report anything that breaks MLX init
        errors.append(f"MLX import/init failed: {e}")

    print("\n== Pipeline imports")
    for module, attr in IMPORT_CHECKS:
        try:
            getattr(importlib.import_module(module), attr)
            print(f"ok    {module}.{attr}")
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {module}.{attr}: {e}")
            warnings.append(f"{module}.{attr} not importable (needed from M2)")

    print()
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}")
    print("environment OK" if not errors else "environment has errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
