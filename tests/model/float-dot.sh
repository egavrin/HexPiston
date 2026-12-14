#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for k in 256 512 2048 8192; do
    clang -DQX_FLOAT_K="$k" -std=gnu11 -O2 -ffp-contract=off -Iinclude -Ihx tests/model/float-dot.c -lm -o "$work/golden"
    "$work/golden" "$work/golden.bin"
    docker run --rm -e K="$k" --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
        ubuntu:24.04 bash -eu -c '
            ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
            export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
            # Use the flags of hx/build-dsp.sh.
            flags=(-DQX_FLOAT_K="$K" -std=gnu11 -mv81 -mhvx -mhvx-length=128B -mhmx -O2)
            /job/Tools/bin/hexagon-clang "${flags[@]}" -fPIC -I/src/include -I/src/hx \
                -c /src/tests/model/float-dot.c -o check.o
            /job/Tools/bin/hexagon-clang "${flags[@]}" check.o -lhexagon -lm -o check
            /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check -- golden.bin'
done
