#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
    ubuntu:24.04 bash -eu -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        sdk=/job/Hexagon_SDK/6.4.0.2
        # Use the flags of hx/build-dsp.sh.
        flags=(-std=gnu11 -mv81 -mhvx -mhvx-length=128B -mhmx -O2)
        /job/Tools/bin/hexagon-clang "${flags[@]}" -I/src/include -I/src/hx -I"$sdk/incs" -I"$sdk/incs/stddef" \
            /src/tests/hx/int-stream.c -lhexagon -lm -o check
        /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check'
