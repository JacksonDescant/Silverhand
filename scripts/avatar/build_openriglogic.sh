#!/usr/bin/env bash
# Build Epic's OpenRigLogic (MIT; the MetaHuman DNA reader and RigLogic face-rig evaluator) with Python bindings
# for the project's Python, into models/vendor/OpenRigLogic (git-ignored). The avatar pipeline uses it to bake her
# face expressions into shapes the Quest can play (docs/avatar-pipeline.md).
#
#   scripts/avatar/build_openriglogic.sh      (needs cmake and swig: brew install cmake swig)
#
# Two local fixes, both for this machine's toolchain rather than bugs in Epic's code:
# - link the bindings as Python *modules* (undefined Python symbols resolved by the running interpreter). uv's
#   Python is statically linked, and also loading libpython3.12.dylib gave two interpreters and a segfault;
# - SWIG 4.5 renamed SWIG_EXPAND_AND_QUOTE_STRING to SWIG_STRINGIFY; a one-line force-included header maps it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/models/vendor/OpenRigLogic"
[ -d "$SRC" ] || git clone --depth 1 --branch 5.8 https://github.com/EpicGames/OpenRigLogic.git "$SRC"
sed -i '' 's/        Python3::Python)/        Python3::Module)/' "$SRC/python/dna/CMakeLists.txt" "$SRC/python/riglogic/CMakeLists.txt"
mkdir -p "$SRC/build"
printf '#define SWIG_EXPAND_AND_QUOTE_STRING(x) SWIG_STRINGIFY(x)\n' > "$SRC/build/swig_compat.h"
BASE="$(cd "$ROOT" && uv run python -c 'import sys; print(sys.base_prefix)')"
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DRL_BUILD_PYTHON_WRAPPER=3.12 -DREAD_ONLY_SOURCE_TREE=ON \
  -DPython3_EXECUTABLE="$BASE/bin/python3.12" -DPython3_ROOT_DIR="$BASE" \
  -DCMAKE_CXX_FLAGS="-include $SRC/build/swig_compat.h"
cmake --build "$SRC/build" --config Release -j 10 --target py3dna py3riglogic
# Python only imports extension modules named .so on macOS
ln -sf _py3dna13_2_9.dylib "$SRC/build/python/dna/_py3dna13_2_9.so"
ln -sf _py3riglogic13_2_9.dylib "$SRC/build/python/riglogic/_py3riglogic13_2_9.so"
echo "built: $SRC/build/python/{dna,riglogic}"
