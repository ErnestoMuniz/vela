#!/usr/bin/env bash
set -euo pipefail

VELA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDCPP_DIR="${SDCPP_DIR:-$VELA_DIR/stable-diffusion.cpp}"
SDCPP_REPO="${SDCPP_REPO:-https://github.com/leejet/stable-diffusion.cpp.git}"
SDCPP_REF="${SDCPP_REF:-400a53052b71177602590abfb33f8a39829d7d0a}"
BUILD_DIR="${BUILD_DIR:-$SDCPP_DIR/build}"
GENERATOR="${GENERATOR:-}"

if [ -z "$GENERATOR" ] && command -v ninja >/dev/null 2>&1; then
    GENERATOR="Ninja"
fi

echo "[vela] Vela dir : $VELA_DIR"
echo "[vela] sd.cpp   : $SDCPP_DIR"

if [ ! -d "$SDCPP_DIR/.git" ]; then
    echo "[vela] Cloning stable-diffusion.cpp..."
    git clone "$SDCPP_REPO" "$SDCPP_DIR"
    if [ -n "$SDCPP_REF" ]; then
        git -C "$SDCPP_DIR" checkout "$SDCPP_REF"
    fi
    git -C "$SDCPP_DIR" submodule update --init --recursive
fi

if git -C "$SDCPP_DIR" apply --reverse --check "$VELA_DIR/sdcpp-vela.patch" >/dev/null 2>&1; then
    echo "[vela] sdcpp-vela.patch already applied."
else
    echo "[vela] Applying sdcpp-vela.patch..."
    git -C "$SDCPP_DIR" apply "$VELA_DIR/sdcpp-vela.patch"
fi

CMAKE_ARGS=(
    -S "$SDCPP_DIR"
    -B "$BUILD_DIR"
    -DCMAKE_BUILD_TYPE=Release
    -DSD_VULKAN=ON
    -DSD_SERVER_BUILD_FRONTEND=OFF
    -DSD_VELA_DIR="$VELA_DIR"
)
if [ -n "$GENERATOR" ]; then
    CMAKE_ARGS+=(-G "$GENERATOR")
fi
if [ "$#" -gt 0 ]; then
    CMAKE_ARGS+=("$@")
fi

echo "[vela] Configuring stable-diffusion.cpp + Vela..."
cmake "${CMAKE_ARGS[@]}"

echo "[vela] Building sd-cli and sd-server..."
cmake --build "$BUILD_DIR" --target sd-cli sd-server -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

echo "[vela] Building standalone Vela packer tools..."
TOOLS_CMAKE_ARGS=(-S "$VELA_DIR" -B "$VELA_DIR/build-tools" -DCMAKE_BUILD_TYPE=Release)
if [ -n "$GENERATOR" ]; then
    TOOLS_CMAKE_ARGS+=(-G "$GENERATOR")
fi
if [ "$#" -gt 0 ]; then
    TOOLS_CMAKE_ARGS+=("$@")
fi
cmake "${TOOLS_CMAKE_ARGS[@]}"
cmake --build "$VELA_DIR/build-tools" --target vela-pack vela-pack-gguf -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

echo ""
echo "[vela] Build complete!"
echo "  sd-cli         : $BUILD_DIR/bin/sd-cli"
echo "  sd-server      : $BUILD_DIR/bin/sd-server"
echo "  vela-pack      : $VELA_DIR/build-tools/vela-pack"
echo "  vela-pack-gguf : $VELA_DIR/build-tools/vela-pack-gguf"
