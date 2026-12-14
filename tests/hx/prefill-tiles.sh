#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"${CXX:-c++}" -std=c++17 -Iinclude -O2 -ffp-contract=off tests/hx/prefill-tiles.cpp -o "$work/golden"
"$work/golden" "$work/golden.bin"
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
    ubuntu:24.04 bash -eu -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        /job/Tools/bin/hexagon-clang++ -std=c++14 -O2 -mv81 -mhvx -mhvx-length=128B -mhmx -ffp-contract=off \
            -I/src/include -I/src/hx /src/tests/hx/prefill-tiles.cpp -lhexagon -o check
        /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check -- golden.bin'
