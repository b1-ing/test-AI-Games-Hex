#!/bin/bash
# Build KataHex (KataGomo, branch Hex2024Maxmove) for Linux. Run on CSF3 in a GPU session, after loading modules:
#   module avail cuda cudnn cmake gcc     # then module load the CUDA, cuDNN, CMake (>= 3.18) and GCC you find
#   bash tools/katahex/build.sh            # tries CUDA first, falls back to OpenCL
# Optional: BACKEND=OPENCL bash tools/katahex/build.sh   to skip CUDA;  CUDNN_ROOT=/path  if cuDNN is not found.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BRANCH=Hex2024Maxmove
SRC="$HERE/src/KataGomo-$BRANCH"
mkdir -p "$HERE/src" "$HERE/bin" "$HERE/models"

if [ ! -d "$SRC" ]; then
  echo "== downloading KataGomo $BRANCH source"
  curl -fsSL "https://codeload.github.com/hzyhhzy/KataGomo/tar.gz/refs/heads/$BRANCH" | tar -xz -C "$HERE/src"
fi

build() {   # $1 = backend
  local dir="$HERE/src/build-$1"
  rm -rf "$dir"; mkdir -p "$dir"; cd "$dir"
  local extra=()
  [ -n "${CUDNN_ROOT:-}" ] && extra+=("-DCUDNN_ROOT_DIR=$CUDNN_ROOT")
  echo "== configuring with backend $1"
  cmake "$SRC/cpp" -DUSE_BACKEND="$1" -DNO_GIT_REVISION=1 -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS="-DCOMPILE_MAX_BOARD_LEN=13" "${extra[@]}" > cmake.log 2>&1 || { tail -30 cmake.log; return 1; }
  echo "== compiling ($1) - a few minutes"
  make -j"${SLURM_CPUS_PER_TASK:-8}" > make.log 2>&1 || { grep -m 20 -B2 -A3 "error" make.log; return 1; }
  cp katago "$HERE/bin/katahex"
  echo "== built $HERE/bin/katahex with backend $1"
}

if [ "${BACKEND:-}" = "OPENCL" ]; then
  build OPENCL
else
  build CUDA || { echo "== CUDA build failed, trying OpenCL"; build OPENCL; }
fi

if [ ! -f "$HERE/models/hex3_27x_b28.bin.gz" ]; then
  echo "== downloading network (270 MB)"
  curl -fL -o "$HERE/models/hex3_27x_b28.bin.gz" \
    "https://github.com/hzyhhzy/KataGomo/releases/download/Hex_20250131/hex3_27x_b28.bin.gz" \
    || echo "!! download failed: scp hex3_27x_b28.bin.gz into $HERE/models/ yourself"
fi
echo "== next: python $HERE/selfcheck.py   (on a GPU node)"
