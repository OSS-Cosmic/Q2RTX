#!/usr/bin/env bash
# macOS build wrapper for Quake II RTX (Metal renderer; no Vulkan SDK needed).
#
# Works with the bash 3.2 that ships with macOS, where expanding an empty array
# under `set -u` is an error: hence the ${ARRAY[@]+"${ARRAY[@]}"} spelling.
set -euo pipefail

BUILD_TYPE="Release"
CLEAN=0
NO_DEPLOY=0
GAME_DIR=""
ASSET_MODE=()
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./build-macos.sh [Release|Debug] [options] [-- <extra cmake args>]

Options:
    --clean             Remove build/ before configuring
    --game-dir <path>   Quake II RTX folder to stage assets from
                        (default: $Q2RTX_GAME_DIRECTORY or the Steam install)
    --copy              Copy staged assets instead of symlinking (~1 GB)
    --no-deploy         Skip staging game assets into baseq2/ after the build
    -h, --help          Show this help

After building, game assets are staged into baseq2/ via deploy-assets.sh (see BUILD.md).

Examples:
    ./build-macos.sh                     # Release + stage assets
    ./build-macos.sh Debug               # Debug
    ./build-macos.sh Release --clean     # wipe build/ and rebuild
    ./build-macos.sh --no-deploy         # build only, don't touch the assets in baseq2/
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        Release|release) BUILD_TYPE="Release"; shift ;;
        Debug|debug)     BUILD_TYPE="Debug"; shift ;;
        --clean)         CLEAN=1; shift ;;
        --game-dir)      [[ $# -ge 2 ]] || { echo "error: --game-dir needs a path" >&2; exit 1; }
                         GAME_DIR="$2"; shift 2 ;;
        --copy)          ASSET_MODE=(--copy); shift ;;
        --no-deploy)     NO_DEPLOY=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        --)              shift; EXTRA_ARGS=("$@"); break ;;
        *)               echo "error: unknown argument '$1'" >&2; usage; exit 1 ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: build-macos.sh runs on macOS hosts" >&2
    exit 1
fi
command -v cmake >/dev/null || { echo "error: cmake not found in PATH (brew install cmake)" >&2; exit 1; }
xcrun --show-sdk-path >/dev/null 2>&1 || { echo "error: no macOS SDK found (xcode-select --install)" >&2; exit 1; }

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Stage game assets from an installed copy into baseq2/ (see deploy-assets.sh).
# Never fails the build: a missing game dir just leaves baseq2/ as-is.
run_deploy() {
    [[ "$NO_DEPLOY" == "1" ]] && return 0
    local gd_args=(); [[ -n "$GAME_DIR" ]] && gd_args=(--game-dir "$GAME_DIR")
    "$ROOT/deploy-assets.sh" ${gd_args[@]+"${gd_args[@]}"} ${ASSET_MODE[@]+"${ASSET_MODE[@]}"} || \
        echo "warning: asset staging failed (build still succeeded); see deploy-assets.sh" >&2
}

# The game starts without these, but not usefully.
check_assets() {
    [[ -e baseq2/pak0.pak ]] || \
        echo "warning: baseq2/pak0.pak is missing: the game has no maps" >&2
    [[ -e baseq2/q2rtx_media.pkz || -d baseq2/textures ]] || \
        echo "warning: baseq2/q2rtx_media.pkz is missing: maps will be almost black" >&2
    [[ -e baseq2/blue_noise.pkz || -d baseq2/blue_noise ]] || \
        echo "warning: baseq2/blue_noise.pkz is missing: the image will be noisier" >&2
}

# Q2RTX needs its submodules; CMake also shells out to git at configure time.
if [[ ! -f extern/zlib/CMakeLists.txt ]]; then
    echo "==> Initialising git submodules"
    git submodule update --init --recursive
fi

if [[ "$CLEAN" == "1" && -d build ]]; then
    echo "==> Cleaning build/"
    rm -rf build
fi

JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
# Prefer Ninja, but only pick a generator when configuring a fresh build dir: forcing
# one onto an existing cache with a different generator makes CMake error out.
GEN_ARGS=()
if [[ ! -f build/CMakeCache.txt ]] && command -v ninja >/dev/null 2>&1; then
    GEN_ARGS=(-GNinja)
fi

echo "==> Configuring ($BUILD_TYPE)"
cmake -S . -B ./build ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} -DCMAKE_BUILD_TYPE="$BUILD_TYPE" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
cmake --build ./build -j"$JOBS"
echo "==> Build complete: ./q2rtx and ./q2rtxded"
run_deploy
check_assets
