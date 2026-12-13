#!/usr/bin/env bash
# Build the production CLI with local transport and reference matrix products.
# The static tokenizer archive must be for the Linux host, not Android.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "usage: $0 /path/to/libqx_tokenizer.a /path/to/qx-loopback" >&2
    exit 2
fi
tokenizer=$(realpath "$1")
binary=$(realpath -m "$2")
cd "$(dirname "$0")/../../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags=(-O3 -DQG_WIDE_PREFILL=1 -Iinclude -Ihx -Imodel -Iweights -march=native -ffp-contract=off -pthread)
git rev-parse HEAD
sha256sum "$tokenizer"
set -x
for src in model/graph_host model/graph_dsp weights/q5_head; do
    clang -std=gnu11 "${flags[@]}" -c "$src.c" -o "$work/${src##*/}.o"
done
g++ -std=c++17 -D__fp16=_Float16 -fopenmp "${flags[@]}" \
    -c tests/model/loopback/transport.cpp -o "$work/transport.o"
clang++ -std=c++17 "${flags[@]}" "$work"/*.o model/main.cpp weights/qx_{weights,pack,dflash}.cpp \
    "$tokenizer" -ldl -lgomp -o "$binary"
sha256sum "$binary"
