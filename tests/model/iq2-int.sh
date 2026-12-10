#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# The host half is C++ because the vendor decoder is C++.
clang++ -x c++ -std=gnu++17 -O2 -ffp-contract=off -Iinclude -Ihx tests/model/iq2-int.c -lm -o "$work/golden"
"$work/golden" "$work/golden.bin"
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
    ubuntu:24.04 bash -eu -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        sdk=/job/Hexagon_SDK/6.4.0.2
        # Use the flags of hx/build-dsp.sh. compact.o supplies the current FP16 decode for the cycle comparison.
        flags=(-mv81 -mhvx -mhvx-length=128B -mhmx -O2)
        /job/Tools/bin/hexagon-clang -std=gnu11 "${flags[@]}" -fPIC -I/src/include -I/src/hx \
            -c /src/tests/model/iq2-int.c -o check.o
        /job/Tools/bin/hexagon-clang++ -std=c++14 "${flags[@]}" -ffp-contract=off -fno-exceptions -fno-rtti \
            -I/src/include -I/src/hx -I"$sdk/incs" -I"$sdk/incs/stddef" -ffunction-sections -fPIC \
            -c /src/hx/compact.cpp -o compact.o
        /job/Tools/bin/hexagon-clang++ "${flags[@]}" -Wl,--gc-sections check.o compact.o -lhexagon -lm -o check
        /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check -- golden.bin'
