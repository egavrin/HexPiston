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
        # Use the flags of hx/build-dsp.sh for kernel.c.
        flags=(-std=gnu11 -mv81 -mhvx -mhvx-length=128B -mhmx -O2)
        /job/Tools/bin/hexagon-clang "${flags[@]}" -I/src/include -I/src/hx /src/tests/hx/activation-hvx.c -lhexagon -lm -o check
        /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check'
