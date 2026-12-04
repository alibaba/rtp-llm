#!/usr/bin/env bash
set -euo pipefail

prefix=$1
output=$2
here=$(cd -- "$(dirname -- "$0")" && pwd)
proto_dir="$here/../../cpp/model_rpc/proto"
generated=$(mktemp -d)
trap 'rm -rf -- "$generated"' EXIT
"$prefix/bin/protoc" -I"$proto_dir" -I"$prefix/include" --cpp_out="$generated" "$proto_dir/model_rpc_service.proto"
"${CXX:-c++}" -std=c++17 -O3 -DNDEBUG -pthread -I"$prefix/include" -I"$generated" "$here/vit_rpc_proxy.cpp" "$generated/model_rpc_service.pb.cc" \
    -o "$output" -L"$prefix/lib" -Wl,--disable-new-dtags,-rpath,"$prefix/lib" -Wl,-rpath-link,"$prefix/lib" \
    -Wl,--as-needed -lgrpc++ -lgrpc -lgpr -lprotobuf "$prefix/lib"/libabsl_*.so
