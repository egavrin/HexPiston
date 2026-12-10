#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
src=tests/model/q5-head-argmax.c
case "$(uname -s)" in
    Darwin) discard=-Wl,-dead_strip ;;
    Linux) discard=-Wl,--gc-sections ;;
esac
clang -std=gnu11 -O2 -ffunction-sections "$discard" -Iinclude -Ihx "$src" -lm -o "$work/native"
"$work/native"

: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
    ubuntu:24.04 bash -eu -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        /job/Tools/bin/hexagon-clang -std=gnu11 -O2 -mv81 -I/src/include -I/src/hx \
            /src/tests/model/q5-head-argmax.c -o check
        /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check'
