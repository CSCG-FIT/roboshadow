#!/usr/bin/env bash
# Build STARR's Python module (starr) for this checkout.
#
#   scripts/build-renderer.sh [--clean]
#
# By default this delegates to STARR's own scripts/build_linux.sh with DLSS
# and CUDA interop turned on (sim_exam needs both). That build takes its
# dependencies from the machine: a Vulkan SDK, Slang (SLANG_ROOT), the NVIDIA
# DLSS SDK (DLSS_SDK_DIR), a CUDA toolkit and pybind11; see docs/environment.md.
# When an offline dependency archive is present ($TOOLCHAIN/README.md exists),
# every dependency comes from that archive instead, so the build needs no root
# access or network downloads. The module and shared libraries end up in
# <renderer>/_bin/Release.
#
# Environment: SIM_EXAM_RENDERER (STARR checkout), SIM_EXAM_TOOLCHAIN
# (offline dependency archive), SIM_EXAM_CUDA_TOOLKIT, PYTHON, JOBS,
# ENABLE_DLSS, ENABLE_CUDA_INTEROP, and for the default build DLSS_SDK_DIR,
# SLANG_ROOT, VULKAN_SDK, CUDAToolkit_ROOT, STARR_PYBIND11_DIR.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n "${SIM_EXAM_RENDERER:-}" ]]; then
  RENDERER="$SIM_EXAM_RENDERER"
elif [[ -d "$REPO/third_party/solver/STARR" ]]; then
  RENDERER="$REPO/third_party/solver/STARR"
elif [[ -d "$REPO/third_party/STARR" ]]; then
  RENDERER="$REPO/third_party/STARR"
else
  RENDERER="$REPO/third_party/solver/STARR"
fi

TOOLCHAIN=${SIM_EXAM_TOOLCHAIN:-${SIM_EXAM_STORE:-$HOME/.local/share/roboshadow}/toolchain/renderer-deps-2026.09.27}
if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x "$REPO/.venv/bin/python" ]]; then
  PYTHON="$REPO/.venv/bin/python"
else
  PYTHON=$(command -v python3)
fi
case "$PYTHON" in
  /*) ;;
  */*) PYTHON=$PWD/$PYTHON ;;
  *) PYTHON=$(command -v "$PYTHON" || echo "$PYTHON") ;;
esac
JOBS=${JOBS:-$(nproc)}
OUT=$RENDERER/_bin/Release
BUILD_DIR=$RENDERER/build

if [[ ! -f "$RENDERER/CMakeLists.txt" ]]; then
  echo "missing STARR sources in $RENDERER (run git submodule update --init --recursive or set SIM_EXAM_RENDERER)" >&2
  exit 1
fi
[[ -e "$PYTHON" ]] || { echo "missing: $PYTHON" >&2; exit 1; }

CLEAN=0
for arg in "$@"; do
  case "$arg" in
    --clean) CLEAN=1 ;;
    *)
      echo "Usage: $0 [--clean]" >&2
      exit 2
      ;;
  esac
done

if [[ -f "$TOOLCHAIN/README.md" ]]; then
  if [[ "$CLEAN" -eq 1 ]]; then
    rm -rf "$BUILD_DIR" "$OUT"
  fi
  mkdir -p "$BUILD_DIR" "$OUT"

  SYSROOT=$TOOLCHAIN/sysroot/usr
  LIBDIR=$SYSROOT/lib/x86_64-linux-gnu
  SLANG=$TOOLCHAIN/Slang-linux-x86_64-2026.8
  ENABLE_DLSS=${ENABLE_DLSS:-ON}
  ENABLE_CUDA_INTEROP=${ENABLE_CUDA_INTEROP:-ON}

  EXTRA_ARGS=()
  if [[ "$ENABLE_DLSS" == "ON" ]]; then
    EXTRA_ARGS+=(-DDLSS_SDK_DIR="$TOOLCHAIN/DLSS")
  fi

  CUDA_LIBDIR=""
  if [[ "$ENABLE_CUDA_INTEROP" == "ON" ]]; then
    CUDA_TOOLKIT=${SIM_EXAM_CUDA_TOOLKIT:-${CUDA_TOOLKIT:-}}
    if [[ -z "$CUDA_TOOLKIT" ]]; then
      for cand in \
        /opt/cuda-toolkit/nvidia/cu13 \
        "$TOOLCHAIN/../cuda-toolkit/nvidia/cu13" \
        /usr/local/cuda; do
        if [[ -d "$cand/include" ]] && [[ -d "$cand/lib" || -d "$cand/lib64" ]]; then
          CUDA_TOOLKIT="$cand"
          break
        fi
      done
    fi
    if [[ -n "$CUDA_TOOLKIT" ]]; then
      for ld in "$CUDA_TOOLKIT/lib" "$CUDA_TOOLKIT/lib64"; do
        if ls "$ld"/libcudart.so* >/dev/null 2>&1; then
          CUDA_LIBDIR="$ld"
          break
        fi
      done
    fi
    if [[ -z "$CUDA_TOOLKIT" || -z "$CUDA_LIBDIR" || ! -d "$CUDA_TOOLKIT/include" ]]; then
      echo "ERROR: SIM_EXAM_CUDA_TOOLKIT with libcudart.so* not found for ENABLE_CUDA_INTEROP=ON" >&2
      exit 1
    fi
    CUDART_SO=""
    for cand in "$CUDA_LIBDIR"/libcudart.so.13 "$CUDA_LIBDIR"/libcudart.so.* "$CUDA_LIBDIR"/libcudart.so; do
      if [[ -e "$cand" ]]; then
        CUDART_SO="$cand"
        break
      fi
    done
    if [[ -z "$CUDART_SO" ]]; then
      echo "ERROR: libcudart.so not found under $CUDA_LIBDIR" >&2
      exit 1
    fi
    EXTRA_ARGS+=(
      -DCUDAToolkit_ROOT="$CUDA_TOOLKIT"
      -DCUDA_CUDART="$CUDART_SO"
      -DCUDA_cudart_LIBRARY="$CUDART_SO"
    )
  fi

  echo "=== STARR Offline Build: ENABLE_DLSS=$ENABLE_DLSS ENABLE_CUDA_INTEROP=$ENABLE_CUDA_INTEROP ==="
  cmake -S "$RENDERER" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_DLSS="$ENABLE_DLSS" \
    -DENABLE_CUDA_INTEROP="$ENABLE_CUDA_INTEROP" \
    -DBUILD_PYTHON_MODULE=ON \
    -DSTARR_OUTPUT_DIR="$OUT" \
    -DSTARR_PYBIND11_DIR="$TOOLCHAIN/pybind11-2.13.6" \
    -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
    -U '*Python*' \
    -DPython_EXECUTABLE="$PYTHON" \
    -DCMAKE_PREFIX_PATH="$SYSROOT" \
    -DCMAKE_C_FLAGS="-I$SYSROOT/include" \
    -DCMAKE_CXX_FLAGS="-I$SYSROOT/include" \
    -DVulkan_INCLUDE_DIR="$TOOLCHAIN/Vulkan-Headers/include" \
    -DVulkan_LIBRARY="$LIBDIR/libvulkan.so" \
    -DSLANG_ROOT="$SLANG" \
    "${EXTRA_ARGS[@]}"

  cmake --build "$BUILD_DIR" --target starr --parallel "$JOBS"

  for lib in "$SLANG"/lib/libslang-compiler.so* "$SLANG"/lib/libslang.so*; do
    [[ -e "$lib" ]] && cp -P --remove-destination "$lib" "$OUT/"
  done
  if [[ "$ENABLE_CUDA_INTEROP" == "ON" ]]; then
    for lib in "$CUDA_LIBDIR"/libcudart.so*; do
      [[ -e "$lib" ]] && cp -P --remove-destination "$lib" "$OUT/"
    done
  fi
elif [[ -f "$RENDERER/scripts/build_linux.sh" ]]; then
  # sim_exam renders every camera with DLSS Ray Reconstruction on the CUDA
  # device it simulates on (sim_exam/core/vulkan.py); a module built without
  # either is rejected when the renderer starts. STARR's own script leaves
  # both off, so turn them on here and ask for the SDK before configuring.
  export ENABLE_DLSS=${ENABLE_DLSS:-ON}
  export ENABLE_CUDA_INTEROP=${ENABLE_CUDA_INTEROP:-ON}
  if [[ "$ENABLE_DLSS" == "ON" && ! -f "${DLSS_SDK_DIR:-}/include/nvsdk_ngx_vk.h" ]]; then
    cat >&2 <<MSG
DLSS_SDK_DIR does not point at the NVIDIA DLSS SDK (no include/nvsdk_ngx_vk.h).
The cameras are rendered with DLSS Ray Reconstruction, so the renderer has to
be built with it. Get the SDK from https://github.com/NVIDIA/DLSS (it comes
under NVIDIA's own licence) and export DLSS_SDK_DIR=/path/to/DLSS, then run
this script again. docs/environment.md lists the other build dependencies.
MSG
    exit 1
  fi
  # The CUDA runtime the module links, searched where CMake looks for the
  # toolkit. STARR copies the Slang and DLSS libraries next to the module;
  # the CUDA runtime is copied here so that the module loads on its own.
  CUDA_LIBDIR=""
  if [[ "$ENABLE_CUDA_INTEROP" == "ON" ]]; then
    NVCC=$(command -v nvcc || true)
    for root in "${CUDAToolkit_ROOT:-}" "${CUDA_PATH:-}" "${NVCC%/bin/nvcc}" /usr/local/cuda; do
      for dir in "$root/lib64" "$root/lib"; do
        if [[ -n "$root" && -z "$CUDA_LIBDIR" ]] && ls "$dir"/libcudart.so* >/dev/null 2>&1; then
          CUDA_LIBDIR=$dir
        fi
      done
    done
  fi
  PYTHON="$PYTHON" JOBS="$JOBS" OUT_DIR="$OUT" \
    LD_LIBRARY_PATH="${CUDA_LIBDIR:+$CUDA_LIBDIR:}${LD_LIBRARY_PATH:-}" \
    bash "$RENDERER/scripts/build_linux.sh" "$@"
  if [[ -n "$CUDA_LIBDIR" ]]; then
    cp -P --remove-destination "$CUDA_LIBDIR"/libcudart.so* "$OUT/"
  fi
else
  echo "missing offline toolchain ($TOOLCHAIN/README.md) and $RENDERER/scripts/build_linux.sh" >&2
  exit 1
fi

MODULE=$(ls "$OUT"/starr.cpython-*.so)
if command -v readelf >/dev/null 2>&1 && readelf -d "$MODULE" | grep -q "$TOOLCHAIN"; then
  echo "unexpected absolute runpath in $MODULE" >&2
  exit 1
fi
env -u LD_LIBRARY_PATH "$PYTHON" -c "
import sys; sys.path.insert(0, '$OUT')
import starr; print('starr', getattr(starr, '__version__', 'built'), 'from', starr.__file__)"
