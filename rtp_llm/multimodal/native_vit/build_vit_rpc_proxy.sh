#!/usr/bin/env bash
set -euo pipefail

prefix=$1
output=$2
here=$(cd -- "$(dirname -- "$0")" && pwd)
"${CXX:-c++}" -std=c++17 -O3 -DNDEBUG -pthread -I"$prefix/include" "$here/vit_rpc_proxy.cpp" \
    -o "$output" -L"$prefix/lib" -Wl,--disable-new-dtags,-rpath,"$prefix/lib" -Wl,-rpath-link,"$prefix/lib" \
    -Wl,--as-needed -lgrpc++ -lgrpc -lgpr "$prefix/lib"/libabsl_*.so
