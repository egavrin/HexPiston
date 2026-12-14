#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
depth=${QX_DENSE_INT_K:-512}
case "$depth" in 256|512|2048|6144|8192) ;; *) echo 'unsupported depth' >&2; exit 2 ;; esac
echo "K=$depth"
# The host half is C++ because the vendor decoder is C++.
clang++ -DQX_DENSE_INT_K="$depth" -x c++ -std=gnu++17 -O2 -ffp-contract=off -Iinclude -Ihx tests/model/dense-int.c -lm -o "$work/golden"
"$work/golden" "$work/golden.bin"
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
    -e DEPTH="$depth" ubuntu:24.04 bash -eu -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        # Use the flags of hx/build-dsp.sh.
        flags=(-DQX_DENSE_INT_K="$DEPTH" -std=gnu11 -mv81 -mhvx -mhvx-length=128B -mhmx -O2)
        /job/Tools/bin/hexagon-clang "${flags[@]}" -fPIC -I/src/include -I/src/hx \
            -c /src/tests/model/dense-int.c -o check.o
        /job/Tools/bin/hexagon-clang "${flags[@]}" check.o -lhexagon -lm -o check
        /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check -- golden.bin'
