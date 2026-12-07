#!/usr/bin/env bash
# Build Renderer_offline's Python module (vibot_renderer) for this checkout.
#
#   scripts/build-renderer.sh [--clean]
#
# Every build dependency (Vulkan headers and loader, glslang, shaderc, oneTBB,
# DLSS, Slang, pybind11) comes from the archived toolchain, so the build needs
# no root access. CUDA tools are pinned separately and cached on first build.
# nvpro_core2 is copied into the build tree
# and patched there (third_party/patches/nvpro_core2), which CMake prefers over
# the submodule; the submodules stay clean. The module and the shared
# libraries it loads end up in <renderer>/_bin/Release with an $ORIGIN
# runpath, so no LD_LIBRARY_PATH is needed. See docs/environment.md.
#
# Environment: SIM_EXAM_RENDERER (renderer checkout), SIM_EXAM_TOOLCHAIN
# (dependency archive), PYTHON (interpreter the module is built for), JOBS.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RENDERER=${SIM_EXAM_RENDERER:-$REPO/third_party/solver/Renderer_offline}
TOOLCHAIN=${SIM_EXAM_TOOLCHAIN:-${SIM_EXAM_STORE:-$HOME/.local/share/roboshadow}/toolchain/renderer-deps-2026.09.27}
PYTHON=${PYTHON:-$REPO/.venv/bin/python}
[[ $PYTHON = /* ]] || PYTHON=$PWD/$PYTHON
JOBS=${JOBS:-$(nproc)}
BUILD=$RENDERER/build
OUT=$RENDERER/_bin/Release
SYSROOT=$TOOLCHAIN/sysroot/usr
LIBDIR=$SYSROOT/lib/x86_64-linux-gnu
SLANG=$TOOLCHAIN/Slang-linux-x86_64-2026.8

if [[ ! -e $RENDERER/nvpro_core2/cmake/Setup.cmake ]]; then
  echo "missing renderer sources in $RENDERER; run: git submodule update --init --recursive" >&2
  exit 1
fi
for path in "$TOOLCHAIN/README.md" "$PYTHON"; do
  [[ -e $path ]] || { echo "missing: $path" >&2; exit 1; }
done
if [[ ${1:-} == --clean ]]; then
  rm -rf "$BUILD" "$RENDERER/_bin"
fi

# nvpro_core2: a patched copy in the build tree (FindNvproCore2 looks in
# <build>/_deps first), refreshed on every run.
NVPRO=$BUILD/_deps/nvpro_core2
rm -rf "$NVPRO"
mkdir -p "$NVPRO"
tar -C "$RENDERER/nvpro_core2" --exclude=.git -cf - . | tar -C "$NVPRO" -xf -
for patch in "$REPO"/third_party/patches/nvpro_core2/*.patch; do
  echo "applying $(basename "$patch")"
  patch --directory="$NVPRO" --strip=1 --forward --quiet < "$patch"
done

CUDA_TOOLKIT=${SIM_EXAM_CUDA_TOOLKIT:-$BUILD/cuda-toolkit/nvidia/cu13}
if [[ ! -x $CUDA_TOOLKIT/bin/nvcc ]]; then
  uv pip install --python "$PYTHON" --target "$BUILD/cuda-toolkit" \
    -r "$REPO/scripts/renderer-build-requirements.txt"
fi

cmake -S "$RENDERER" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DBUILD_PYTHON_MODULE=ON \
  -DVKGS_CUDA_INTEROP=ON \
  -DCUDAToolkit_ROOT="$CUDA_TOOLKIT" \
  -DCMAKE_CUDA_COMPILER="$CUDA_TOOLKIT/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DCUDA_CUDART="$CUDA_TOOLKIT/lib/libcudart.so.13" \
  -DCUDA_cudart_LIBRARY="$CUDA_TOOLKIT/lib/libcudart.so.13" \
  -DDISABLE_DEFAULT_SCENE=ON \
  -DUSE_DLSS=ON \
  -DDLSS_ROOT_OVERRIDE="$TOOLCHAIN/DLSS" \
  -U '*Python*' \
  -DPython_EXECUTABLE="$PYTHON" \
  -DFETCHCONTENT_SOURCE_DIR_PYBIND11="$TOOLCHAIN/pybind11-2.13.6" \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DCMAKE_PREFIX_PATH="$SYSROOT" \
  -DCMAKE_C_FLAGS="-I$SYSROOT/include" \
  -DCMAKE_CXX_FLAGS="-I$SYSROOT/include" \
  -DVulkan_INCLUDE_DIR="$TOOLCHAIN/Vulkan-Headers/include" \
  -DVulkan_LIBRARY="$LIBDIR/libvulkan.so" \
  -DVulkan_GLSLANG_VALIDATOR_EXECUTABLE="$SYSROOT/bin/glslangValidator" \
  -DTBB_DIR="$LIBDIR/cmake/TBB" \
  -DSlang_ROOT="$SLANG" \
  -DCMAKE_SKIP_BUILD_RPATH=ON \
  -DCMAKE_MODULE_LINKER_FLAGS='-Wl,-rpath,$ORIGIN' \
  -DCMAKE_EXE_LINKER_FLAGS='-Wl,-rpath,$ORIGIN'
cmake --build "$BUILD" --target vibot_renderer vibot_renderer_app --parallel "$JOBS"

# Shared libraries vibot_renderer loads that the build does not copy itself.
for library in "$SLANG"/lib/libslang-compiler.so.* "$LIBDIR"/libtbb.so.12* "$CUDA_TOOLKIT"/lib/libcudart.so*; do
  cp -P --remove-destination "$library" "$OUT/"
done

MODULE=$(ls "$OUT"/vibot_renderer.cpython-*.so)
if readelf -d "$MODULE" | grep -q "$TOOLCHAIN"; then
  echo "unexpected absolute runpath in $MODULE" >&2
  exit 1
fi
env -u LD_LIBRARY_PATH "$PYTHON" -c "
import sys; sys.path.insert(0, '$OUT')
import vibot_renderer; print('vibot_renderer', getattr(vibot_renderer, '__version__', 'built'), 'from', vibot_renderer.__file__)"
