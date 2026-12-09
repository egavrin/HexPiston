#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
clang++ -O2 -std=c++14 -ffp-contract=off tests/hx/q8-half.cpp -o "$work/golden"
"$work/golden" "$work/golden.bin"
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
    ubuntu:24.04 bash -eu -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        sdk=/job/Hexagon_SDK/6.4.0.2
        flags=(-std=c++14 -O2 -mv81 -mhvx -mhvx-length=128B -mhmx -ffp-contract=off -fno-exceptions -fno-rtti
               -I/src/include -I/src/hx -I"$sdk/incs" -I"$sdk/incs/stddef")
        /job/Tools/bin/hexagon-clang++ "${flags[@]}" -DQX_DENSE_Q8_HF_FAST=1 -ffunction-sections -fPIC \
            -c /src/hx/compact.cpp -o compact.o
        /job/Tools/bin/hexagon-clang++ "${flags[@]}" -Wl,--gc-sections /src/tests/hx/q8-half.cpp compact.o -o check
        /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check -- golden.bin'
