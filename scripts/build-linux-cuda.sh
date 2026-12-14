#!/usr/bin/env bash
# Build sd-server + sd-cli (CUDA, Linux) from work/stable-diffusion.cpp
# natively on the host's architecture (x86_64 or aarch64), and package the two
# tarballs LumaBrowser's runtime installer expects (names follow the Windows
# pairs; <arch> is x64 or arm64, <n> the toolkit's major version):
#   sd-<tag>-bin-linux-cuda<n>-<arch>.tar.gz   sd-server, sd-cli, ggml + sd shared libs
#   cudart-sd-bin-linux-cu<n>-<arch>.tar.gz    CUDA runtime libs (redistributed per
#                                              the CUDA EULA redist list)
# Requires: cmake + ninja, a C/C++ toolchain nvcc accepts, and a CUDA toolkit
# (12.8 or newer for RTX 50-series cards). The workflow runs it inside NVIDIA's
# devel images, which are all of that but cmake, ninja and (arm64) gcc-14:
# nvidia/cuda:12.8.1-devel-ubuntu24.04 on x64, as the Windows x64 build is
# CUDA 12, and nvidia/cuda:13.5.0-devel-ubuntu24.04 on arm64. On a distro whose
# default GCC is newer than nvcc supports, export CC and CXX (for example
# gcc-15 and g++-15) first.
#
#   scripts/build-linux-cuda.sh [-t tag] [-c cuda-root] [-a archs] [-j jobs]
set -euo pipefail

tag='local'
cuda="${CUDA_PATH:-/usr/local/cuda}"
# Empty: ggml's own release set for the toolkit (75/80/90 virtual, 86/89 real,
# 120a real, plus 50/61/70 virtual on CUDA 12 and 121a real on CUDA 13), which
# covers GTX 900-series and newer cards on CUDA 12, RTX 20-series and newer on
# CUDA 13, the DGX Spark, Jetson and Arm servers with a datacenter card. Naming
# the archs is a much faster build for one machine: '121a-real' for a DGX
# Spark, '86-real;120a-real' for an RTX 3090 beside an RTX 5090.
archs=''
jobs="$(nproc)"
while getopts 't:c:a:j:' opt; do
  case "$opt" in
    t) tag="$OPTARG" ;;
    c) cuda="$OPTARG" ;;
    a) archs="$OPTARG" ;;
    j) jobs="$OPTARG" ;;
    *) echo "usage: $0 [-t tag] [-c cuda-root] [-a archs] [-j jobs]" >&2; exit 2 ;;
  esac
done

die() { echo "build-linux-cuda: $*" >&2; exit 1; }

case "$(uname -m)" in
  x86_64) arch='x64'; loader='ld-linux-x86-64' ;;
  aarch64) arch='arm64'; loader='ld-linux-aarch64' ;;
  *) die "no build for $(uname -m): x86_64 and aarch64 only" ;;
esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$root/work/stable-diffusion.cpp"
dist="$root/dist"
[ -d "$work" ] || die 'work/stable-diffusion.cpp missing - run scripts/checkout.sh first.'
[ -x "$cuda/bin/nvcc" ] || die "no nvcc under $cuda (pass -c <cuda-root>)"
major="$("$cuda/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p' | head -n 1)"
[ -n "$major" ] || die 'could not read the CUDA major version from nvcc'

# arm64: GGML_CPU_ALL_VARIANTS builds an armv9.2 CPU backend with the 'sme'
# march feature, which GCC 13 (Ubuntu 24.04's default) does not know. ggml-org's
# own arm64 CUDA release build switches to gcc-14 for the same reason.
if [ "$arch" = 'arm64' ] && [ -z "${CC:-}" ] && command -v gcc-14 >/dev/null 2>&1 && command -v g++-14 >/dev/null 2>&1; then
  export CC=gcc-14 CXX=g++-14
fi

# Upstream's Linux release defines (shared libs, per-microarch CPU backends
# picked at load time, $ORIGIN rpath so the libs resolve beside the binary),
# plus CUDA and no server web frontend (needs pnpm; LumaBrowser talks to the
# HTTP API only). GGML_CUDA_NCCL=OFF: NVIDIA's devel image ships NCCL, ggml
# links it when found, and a libnccl.so.2 dependency would stop the CUDA
# backend loading on every machine without NCCL installed.
defines=(
  -DCMAKE_BUILD_TYPE=Release
  -DSD_CUDA=ON
  -DGGML_CUDA_NCCL=OFF
  -DSD_BUILD_SHARED_LIBS=ON
  -DSD_BUILD_SHARED_GGML_LIB=ON
  -DGGML_BACKEND_DL=ON
  -DGGML_NATIVE=OFF
  -DGGML_CPU_ALL_VARIANTS=ON
  -DSD_SERVER_BUILD_FRONTEND=OFF
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
  '-DCMAKE_INSTALL_RPATH=$ORIGIN'
  "-DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc"
  "-DCUDAToolkit_ROOT=$cuda"
)
# x64 gets CUDA Graph replay, as the Windows x64 build does: the desktop cards
# it was measured on (GGML_CUDA_DISABLE_GRAPHS=1 turns replay off at run time).
if [ "$arch" = 'x64' ]; then defines+=(-DGGML_CUDA_GRAPHS=ON); fi
# nvcc compiles its host code with the same compiler as the rest of the build.
if [ -n "${CXX:-}" ]; then defines+=("-DCMAKE_CUDA_HOST_COMPILER=$(command -v "$CXX")"); fi
if [ -n "$archs" ]; then defines+=("-DCMAKE_CUDA_ARCHITECTURES=$archs"); fi

cmake -S "$work" -B "$work/build" -G Ninja "${defines[@]}"
cmake --build "$work/build" -- -j "$jobs"

bin="$work/build/bin"
[ -x "$bin/sd-server" ] || die 'build finished without build/bin/sd-server'
ls "$bin"/libggml-cuda.so >/dev/null 2>&1 || die 'build finished without the ggml CUDA backend (libggml-cuda.so)'

# The backend may only need what the cudart tarball, the driver (libcuda) and
# a stock distro provide.
if command -v readelf >/dev/null 2>&1; then
  needed="$(readelf -d "$bin/libggml-cuda.so" | grep NEEDED | grep -o '\[.*\]' | tr -d '[]')"
  allowed="^(libggml(-base)?|libcudart|libcublas(Lt)?|libcuda|libstdc\+\+|libm|libgcc_s|libc|libgomp|libdl|libpthread|librt|$loader)\.so"
  extra="$(printf '%s\n' "$needed" | grep -Ev "$allowed" || true)"
  [ -z "$extra" ] || die "libggml-cuda.so needs libraries the release does not ship: $(echo $extra)"
fi

mkdir -p "$dist"
bin_tar="$dist/sd-$tag-bin-linux-cuda$major-$arch.tar.gz"
cudart_tar="$dist/cudart-sd-bin-linux-cu$major-$arch.tar.gz"
rm -f "$bin_tar" "$cudart_tar"

cp "$work/LICENSE" "$bin/stable-diffusion.cpp.txt"
cp "$work/ggml/LICENSE" "$bin/ggml.txt"
tar -czf "$bin_tar" -C "$bin" .

# cp -L turns the SONAME symlinks into plain files, so the tarball holds
# exactly the three libraries the CUDA backend loads, under the names it asks for.
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
libdir="$cuda/lib64"
for lib in libcudart libcublas libcublasLt; do
  [ -e "$libdir/$lib.so.$major" ] || die "no $lib.so.$major under $libdir"
  cp -L "$libdir/$lib.so.$major" "$stage/"
done
tar -czf "$cudart_tar" -C "$stage" .

ls -lh "$bin_tar" "$cudart_tar"
