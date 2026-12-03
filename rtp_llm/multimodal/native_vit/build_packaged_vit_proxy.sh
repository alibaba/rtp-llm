#!/usr/bin/env bash
set -euo pipefail

binary=$1
notices=$2
cmake_file=$3
source=$4
header=$5
proto=$6
shift 6

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

declare -A archives
for archive in "$@"; do
    archives["${archive##*/}"]=$archive
done

unpack() {
    local name=$1 destination="$scratch/$2"
    mkdir -p "$destination"
    tar -xzf "${archives[$name.tar.gz]}" -C "$destination" --strip-components=1
}

unpack grpc grpc
unpack abseil grpc/third_party/abseil-cpp
unpack boringssl grpc/third_party/boringssl-with-bazel
unpack cares grpc/third_party/cares/cares
unpack protobuf grpc/third_party/protobuf
unpack re2 grpc/third_party/re2
unpack zlib grpc/third_party/zlib
cp "$cmake_file" "$scratch/CMakeLists.txt"
cp "$source" "$header" "$proto" "$scratch/"

# Bazel's ROCm action PATH can omit the CPU toolchain and CMake from the image.
if [[ -x /opt/rh/gcc-toolset-12/root/usr/bin/g++ ]]; then
    export PATH="/opt/rh/gcc-toolset-12/root/usr/bin:$PATH"
fi
if ! command -v cmake >/dev/null; then
    for cmake_bin in /opt/cmake/*/bin/cmake; do
        if [[ -x "$cmake_bin" ]]; then export PATH="${cmake_bin%/*}:$PATH"; break; fi
    done
fi
cmake -G Ninja -S "$scratch" -B "$scratch/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$(command -v gcc)" -DCMAKE_CXX_COMPILER="$(command -v g++)"
cmake --build "$scratch/build" --target vit_rpc_proxy --parallel 16
install -m 0755 "$scratch/build/vit_rpc_proxy" "$binary"
strip --strip-debug "$binary"

(
    cd "$scratch/grpc"
    for license_file in LICENSE NOTICE.txt third_party/address_sorting/LICENSE \
        third_party/abseil-cpp/LICENSE third_party/boringssl-with-bazel/LICENSE \
        third_party/cares/cares/LICENSE.md third_party/protobuf/LICENSE \
        third_party/protobuf/third_party/utf8_range/LICENSE third_party/re2/LICENSE \
        third_party/zlib/LICENSE; do
        printf '\n--- %s ---\n' "$license_file"
        cat "$license_file"
    done
) > "$notices"
